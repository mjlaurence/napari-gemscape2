"""A batch from a template: which movies it runs, within which regions, and what it leaves alone."""

import importlib.util
import json
import threading

import numpy as np
import polars as pl
import pytest
import tifffile

from napari_gemscape2.batch import (
    detect_track_bundle,
    detect_track_is_current,
    movie_mask,
    region_folders,
    region_results,
    region_results_root,
    template_region_classes,
    write_batch_config,
)
from napari_gemscape2.diffusion_batch import (
    DiffusionSettings,
    analysis_is_current,
    analyze_bundle,
    settings_from_summary,
)
from napari_gemscape2.pipeline import DetectTrackParams, detect_track_params_from_manifest
from napari_gemscape2.regions import Region, Regions, keep_classes
from napari_gemscape2.results import (
    build_manifest,
    load_diffusion_summary,
    load_manifest,
    load_mask,
    load_regions,
    load_result,
    mask_is_stale,
    save_mask,
    write_result,
)

needs_qt = pytest.mark.skipif(importlib.util.find_spec("pytestqt") is None, reason="needs pytest-qt")

PX, DT, EXPOSURE = 0.1, 0.03, 0.01
H, W, T = 48, 96, 30
PARAMS = DetectTrackParams(sigma=1.3, search_radius=4.0, min_track_length=3, camera_kwargs=dict(offset=100.0, gain=1.0))


def _two_halves(left: str = "cell body", right: str = "axon") -> tuple[np.ndarray, Regions]:
    labels = np.zeros((H, W), dtype=np.uint16)
    labels[:, : W // 2] = 1
    labels[:, W // 2 :] = 2
    return labels, Regions(table={1: Region(left), 2: Region(right)})


def _movie(path, seed: int) -> None:
    """Spots diffusing on both halves of the field, saved with its pixel size, frame interval and exposure."""
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[:H, :W]
    pos = np.column_stack([rng.uniform(8, H - 8, 12), np.tile([12.0, 24.0, 36.0, 60.0, 72.0, 84.0], 2)])
    img = np.full((T, H, W), 100.0)
    for t in range(T):
        pos = pos + rng.normal(0, 0.5, pos.shape)
        pos[:, 0] = np.clip(pos[:, 0], 5, H - 5)
        for y, x in pos:
            img[t] += 400 * np.exp(-((yy - y) ** 2 + (xx - x) ** 2) / (2 * 1.3**2))
    tifffile.imwrite(path, rng.poisson(img).astype(np.uint16), ome=True, metadata={
        "axes": "TYX", "PhysicalSizeX": PX, "PhysicalSizeXUnit": "µm", "PhysicalSizeY": PX,
        "PhysicalSizeYUnit": "µm", "TimeIncrement": DT, "TimeIncrementUnit": "s",
        "Plane": {"ExposureTime": [EXPOSURE] * T, "ExposureTimeUnit": ["s"] * T},
    })


def test_keep_classes_leaves_only_the_named_regions():
    labels, regions = _two_halves()
    kept, kept_regions = keep_classes(labels, regions, ["cell body"])
    assert set(np.unique(kept)) == {0, 1} and np.array_equal(kept == 1, labels == 1)
    assert kept_regions.class_names() == ["cell body"]
    # The movie's own mask is untouched.
    assert set(np.unique(labels)) == {1, 2} and regions.class_names() == ["cell body", "axon"]


def test_a_movie_needs_a_region_of_each_name(tmp_path):
    with pytest.raises(ValueError, match="no regions mask"):
        movie_mask(tmp_path, ["cell body"])
    save_mask(tmp_path, *_two_halves(left="soma"))
    with pytest.raises(ValueError, match='no region named "cell body"'):
        movie_mask(tmp_path, ["cell body"])
    labels, regions = movie_mask(tmp_path, ["axon"])
    assert regions.class_names() == ["axon"] and set(np.unique(labels)) == {0, 2}
    # Without names: the movie's own mask, whole.
    assert movie_mask(tmp_path)[1].class_names() == ["soma", "axon"]


def test_results_made_within_named_regions_stay_current_beside_other_regions(tmp_path):
    labels, regions = _two_halves()
    save_mask(tmp_path, labels, regions)
    table = pl.DataFrame({"x": [1.0], "y": [1.0]})
    manifest = build_manifest(result_id="m", source_image_path="m.tif", params={"region_classes": ["cell body"]})
    write_result(tmp_path, table, table, manifest, *keep_classes(labels, regions, ["cell body"]))
    assert not mask_is_stale(tmp_path)

    labels[:4, :4] = 2  # the axon repainted over a corner of the cell body
    save_mask(tmp_path, labels, regions)
    assert mask_is_stale(tmp_path)


def test_a_regions_results_folder_is_named_after_it(tmp_path):
    assert region_results_root(tmp_path, "cell body") == tmp_path / "cell body"
    # What no folder name can hold is replaced.
    assert region_results_root(tmp_path, "soma/proximal: 1") == tmp_path / "soma_proximal_ 1"
    assert region_folders(["cell body", "axon"]) == {"cell body": "cell body", "axon": "axon"}
    with pytest.raises(ValueError, match="share the results folder"):
        region_folders(["Cell Body", "cell body"])


@pytest.fixture(scope="module")
def folder(tmp_path_factory):
    """A template analyzed within its "cell body" and its "axon", and three more movies: one with both painted,
    one with an axon and a "soma", one with no mask."""
    root = tmp_path_factory.mktemp("batch")
    results = root / "results"
    for seed, name in enumerate(NAMES):
        _movie(root / f"{name}.ome.tif", seed)
    save_mask(results / "template", *_two_halves())
    save_mask(results / "both", *_two_halves())
    save_mask(results / "other", *_two_halves(left="soma"))
    detect_track_bundle(root / "template.ome.tif", results / "template", PARAMS, packages={})
    analyze_bundle(results / "template", DiffusionSettings())
    return root


NAMES = ("template", "both", "other", "bare")


def _run(plan):
    """`run_batch_worker`'s body, on this thread; returns each job's `(ok, message)`."""
    from napari_gemscape2.widgets.batch_dialog import BatchEmitter, run_batch_worker

    emitter, finished = BatchEmitter(), {}
    emitter.job_finished.connect(lambda index, ok, message: finished.__setitem__(index, (ok, message)))
    run_batch_worker.__wrapped__(plan, threading.Event(), emitter)
    return finished


def _dialog(qtbot, folder):
    """The dialog as the experiment list opens it for a template with regions: every movie, the template too."""
    from napari_gemscape2.widgets.batch_dialog import BatchDialog

    results = folder / "results"
    entries = [(folder / f"{name}.ome.tif", results / name, False) for name in NAMES]
    dialog = BatchDialog(results / "template", results, entries)
    qtbot.addWidget(dialog)
    return dialog


def _rows(dialog):
    from qtpy.QtCore import Qt

    return {item.data(Qt.ItemDataRole.UserRole).image_path.name.split(".")[0]: item for item in dialog._items()}


def _enabled(item) -> bool:
    from qtpy.QtCore import Qt

    return bool(item.flags() & Qt.ItemFlag.ItemIsEnabled)


@needs_qt
def test_a_batch_runs_each_region_into_its_own_results_folder(qtbot, folder):
    from qtpy.QtCore import Qt

    results = folder / "results"
    assert template_region_classes(results / "template") == ["cell body", "axon"]

    dialog = _dialog(qtbot, folder)
    rows = _rows(dialog)
    assert {name: _enabled(item) for name, item in rows.items()} == dict(template=True, both=True, other=True, bare=False)
    assert "cell body: not painted" in rows["other"].text() and "axon: to run" in rows["other"].text()
    assert "cell body: not painted" in rows["bare"].text() and "axon: not painted" in rows["bare"].text()
    # Nothing is in the region folders yet, so every movie that can be run is ticked -- the template too.
    assert all(item.checkState() == Qt.CheckState.Checked for name, item in rows.items() if name != "bare")
    plan = dialog.plan()
    jobs = {(job.image_path.name.split(".")[0], job.region): job for job in plan.jobs}
    assert set(jobs) == {
        ("template", "cell body"), ("template", "axon"), ("both", "cell body"), ("both", "axon"), ("other", "axon"),
    }
    for (name, region), job in jobs.items():
        assert job.result_dir == results / region / name and job.mask_dir == results / name

    finished = _run(plan)
    assert all(ok for ok, _message in finished.values()), finished
    for region, side in (("cell body", lambda x: x < W / 2), ("axon", lambda x: x >= W / 2)):
        points, tracks, manifest, _labels, regions = load_result(results / region / "both")
        # Detected, tracked and analyzed within that region alone.
        assert points.height and points["region_class"].unique().to_list() == [region]
        assert tracks.height and side(tracks["x"]).all()
        assert regions.class_names() == [region] and manifest["params"]["region_classes"] == [region]
        assert load_diffusion_summary(results / region / "both")["region_classes"] == [region]
    assert (results / "axon" / "other" / "manifest.json").exists()
    assert (results / "cell body" / "template" / "diffusion_summary.json").exists()
    # Not where the movie has no such region, and nothing in the rows' own folders.
    assert not (results / "cell body" / "other").exists() and not (results / "axon" / "bare").exists()
    assert not (results / "both" / "manifest.json").exists()
    assert load_mask(results / "both")[1].class_names() == ["cell body", "axon"]

    # A movie without the region fails rather than being run over the whole field.
    from napari_gemscape2.widgets.batch_dialog import BatchJob, BatchPlan

    forced = BatchPlan(
        results / "template", results,
        [BatchJob(folder / "bare.ome.tif", results / "axon" / "bare", "axon", results / "bare")],
        detect_track=True, diffusion=True, write_config=False,
    )
    ok, message = _run(forced)[0]
    assert not ok and "no regions mask" in message
    assert not (results / "axon" / "bare").exists()


@needs_qt
def test_a_second_batch_leaves_up_to_date_movies_alone(qtbot, folder):
    from napari_gemscape2.widgets.batch_dialog import BatchJob, BatchPlan

    results = folder / "results"
    mask_dir, out = results / "both", results / "axon" / "both"
    if not (out / "manifest.json").exists():
        pytest.skip("needs the batch of the test above")
    template_params = DetectTrackParams(**detect_track_params_from_manifest(load_manifest(results / "template")))
    settings = DiffusionSettings(
        **{**settings_from_summary(load_diffusion_summary(results / "template")), "region_classes": ["axon"]}
    )
    assert detect_track_is_current(out, template_params, ["axon"], mask_dir)
    assert analysis_is_current(out, settings)
    # Not what a run within another region, or with other settings, would write.
    assert not detect_track_is_current(out, template_params, ["cell body"], mask_dir)
    assert not detect_track_is_current(out, DetectTrackParams(**{**template_params.__dict__, "sigma": 1.5}), ["axon"], mask_dir)
    assert not analysis_is_current(out, DiffusionSettings(**{**settings.__dict__, "min_frames": 5}))

    dialog = _dialog(qtbot, folder)
    rows = _rows(dialog)
    assert rows["both"].text().count("up to date") == 2 and not _enabled(rows["both"])
    dialog._check_all(True)
    assert dialog.jobs() == []
    # Unticking the skip makes them runnable again.
    dialog.skip_check.setChecked(False)
    assert _enabled(rows["both"])

    def written():
        return {p.name: p.stat().st_mtime_ns for p in out.iterdir()}

    before = written()
    plan = BatchPlan(
        results / "template", results, [BatchJob(folder / "both.ome.tif", out, "axon", mask_dir)],
        detect_track=True, diffusion=True, write_config=False,
    )
    ok, message = _run(plan)[0]
    assert ok and "detect+track up to date" in message and "diffusion analysis up to date" in message
    assert written() == before

    # Repainting its axon makes that region's tracks, and so their analysis, out of date -- not the cell body's.
    labels, regions = load_mask(mask_dir)
    labels[:, -W // 4 :] = 0
    save_mask(mask_dir, labels, regions)
    assert not detect_track_is_current(out, template_params, ["axon"], mask_dir)
    assert detect_track_is_current(results / "cell body" / "both", template_params, ["cell body"], mask_dir)
    rows = _rows(_dialog(qtbot, folder))
    assert "axon: mask changed since results" in rows["both"].text() and "cell body: up to date" in rows["both"].text()
    ok, message = _run(plan)[0]
    assert ok and "up to date" not in message
    assert np.array_equal(load_regions(out)[0] == 2, labels == 2)
    assert json.loads((out / "diffusion_summary.json").read_text(encoding="utf-8"))["region_classes"] == ["axon"]


def test_a_regions_config_reruns_it_headless(folder, tmp_path):
    """The config written into a region's results folder: masks from the usual one, bundles into the region's."""
    import tomllib

    from typer.testing import CliRunner

    from napari_gemscape2.cli import app

    results = folder / "results"
    out_root = region_results_root(results, "axon again")
    out_root.mkdir()
    config = out_root / "batch_template.toml"
    write_batch_config(
        config, results_root=out_root, template=results / "template",
        inputs=[(folder / "other.ome.tif", "other"), (folder / "bare.ome.tif", "bare")],
        diffusion=True, region_classes=["axon"], mask_root=results,
    )
    cfg = tomllib.loads(config.read_text(encoding="utf-8"))
    # Relative to the config, so the data folder can move.
    assert cfg["results_root"] == "." and cfg["mask_root"] == ".." and cfg["template"] == "../template"
    assert cfg["region_classes"] == ["axon"] and cfg["inputs"][0]["path"] == "../../other.ome.tif"

    result = CliRunner().invoke(app, ["detect-track", str(config)])
    # "bare" has no mask: skipped, and reported by the exit code.
    assert result.exit_code == 1 and "skipped: no regions mask" in result.output
    points, _tracks, manifest, _labels, regions = load_result(out_root / "other")
    assert points["region_class"].unique().to_list() == ["axon"] and regions.class_names() == ["axon"]
    assert manifest["params"]["region_classes"] == ["axon"]
    assert not (out_root / "bare").exists()


def test_diffusion_alone_keeps_to_the_named_regions(folder, tmp_path):
    """A bundle tracked over its whole mask, analyzed within one of its regions."""
    result_dir = tmp_path / "whole"
    save_mask(result_dir, *_two_halves())
    detect_track_bundle(folder / "both.ome.tif", result_dir, PARAMS, packages={})
    report = analyze_bundle(result_dir, DiffusionSettings(region_classes=["axon"]))
    _points, tracks, _manifest, _labels, _regions = load_result(result_dir)
    n_axon = tracks.filter(pl.col("region") == 2)["track_id"].n_unique()
    assert 0 < report.n_tracks == n_axon < tracks["track_id"].n_unique()
    table = pl.read_csv(result_dir / "tracks_summary.csv", infer_schema_length=None)
    assert table["region_class"].unique().to_list() == ["axon"]
    with pytest.raises(ValueError, match='"dendrite"'):
        analyze_bundle(result_dir, DiffusionSettings(region_classes=["dendrite"]))


def _region_bundle(results, name: str, region: str, n_tracks: int = 5) -> None:
    """A bundle as a batch within `region` leaves it for the movie `name`, made with its mask as painted now."""
    table = pl.DataFrame({"x": [1.0], "y": [1.0]})
    manifest = build_manifest(
        result_id=name, source_image_path=f"{name}.tif", params={"n_tracks": n_tracks, "region_classes": [region]}
    )
    write_result(
        region_results_root(results, region) / name, table, table, manifest,
        *keep_classes(*load_mask(results / name), [region]),
    )


def test_region_results_follow_the_regions_painted(tmp_path):
    results = tmp_path / "results"
    assert region_results(results / "m") == []
    save_mask(results / "m", *_two_halves())
    assert [(r.region, r.analyzed) for r in region_results(results / "m")] == [("cell body", False), ("axon", False)]

    _region_bundle(results, "m", "axon", n_tracks=7)
    cell, axon = region_results(results / "m")
    assert not cell.analyzed and axon.analyzed and axon.n_tracks == 7 and not axon.stale
    assert axon.result_dir == results / "axon" / "m"

    # Repainting the axon makes its results out of date; the cell body's are none of its business.
    labels, regions = load_mask(results / "m")
    labels[:, -4:] = 0
    save_mask(results / "m", labels, regions)
    assert region_results(results / "m")[1].stale


@needs_qt
def test_a_row_is_green_once_every_painted_region_is_analyzed_and_orange_until_then(qtbot, tmp_path):
    from napari.components import ViewerModel

    from napari_gemscape2.widgets.experiment_list import (
        PARTIAL_COLOR, STATUS_COLORS, ExperimentListWidget, Status,
    )

    results = tmp_path / "results"
    for name in ("all", "some", "none", "own", "bare"):
        tifffile.imwrite(tmp_path / f"{name}.tif", np.zeros((3, H, W), np.uint16), photometric="minisblack")
    for name in ("all", "some", "none", "own"):
        save_mask(results / name, *_two_halves())
    for name, region in (("all", "cell body"), ("all", "axon"), ("some", "cell body")):
        _region_bundle(results, name, region, n_tracks=4)
    # A bundle of its own, over its whole mask: complete whatever the region folders hold.
    table = pl.DataFrame({"x": [1.0], "y": [1.0]})
    write_result(
        results / "own", table, table,
        build_manifest(result_id="own", source_image_path="own.tif", params={"n_tracks": 9}),
        *load_mask(results / "own"),
    )

    widget = ExperimentListWidget(ViewerModel())
    qtbot.addWidget(widget)
    widget.list_view.load_folder(tmp_path)
    rows = {item.entry.image_path.stem: item for item in widget.list_view.items()}
    green, gray = STATUS_COLORS[Status.COMPLETE], STATUS_COLORS[Status.UNTOUCHED]
    colors = {name: item.entry.dot_color() for name, item in rows.items()}
    assert colors == dict(all=green, some=PARTIAL_COLOR, none=gray, own=green, bare=gray)
    assert rows["all"].entry.count_text() == "8 tracks in 2 regions"
    assert rows["some"].entry.count_text() == "1 of 2 regions analyzed"
    assert rows["own"].entry.count_text() == "9 tracks" and rows["none"].entry.count_text() == ""
    from qtpy.QtCore import Qt

    tooltip = rows["some"].data(Qt.ItemDataRole.ToolTipRole)
    assert "cell body: 4 tracks" in tooltip and "axon: not analyzed" in tooltip

    # The batch finishing the other region turns the row green, with no bundle of its own to mark.
    from napari_gemscape2.widgets.batch_dialog import BatchJob, BatchPlan

    _region_bundle(results, "some", "axon", n_tracks=6)
    job = BatchJob(tmp_path / "some.tif", results / "axon" / "some", "axon", results / "some")
    widget._batch_plan = BatchPlan(results / "own", results, [job], True, True, False)
    widget._on_batch_bundle_written(0, 6)
    assert rows["some"].entry.dot_color() == green and rows["some"].entry.status is Status.UNTOUCHED
    assert rows["some"].entry.count_text() == "10 tracks in 2 regions"
    # Painting a third region leaves it partial again.
    labels, regions = load_mask(results / "all")
    labels[:4, :4] = 3
    regions.table[3] = Region("nucleus")
    save_mask(results / "all", labels, regions)
    rows["all"].entry.refresh_mask_state()
    assert rows["all"].entry.dot_color() == PARTIAL_COLOR
