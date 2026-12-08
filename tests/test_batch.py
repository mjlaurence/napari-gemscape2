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
    region_params,
    region_results,
    region_results_root,
    split_by_region,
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
from napari_gemscape2.regions import Region, Regions, keep_classes, label_points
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
    # What each row can show: a bundle per region analyzed, and one of its own from before those.
    assert rows["all"].entry.bundles() == [("cell body", results / "cell body" / "all"), ("axon", results / "axon" / "all")]
    assert rows["own"].entry.bundles() == [("all regions together", results / "own")]
    assert rows["none"].entry.bundles() == []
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


def test_results_within_regions_come_apart_by_region_name():
    labels, regions = _two_halves()
    points = label_points(
        pl.DataFrame({"frame": [0, 0, 1], "y": [5.0, 5.0, 5.0], "x": [10.0, 80.0, 12.0]}), labels, regions
    )
    tracks = points.with_columns(pl.Series("track_id", [0, 1, 0]))
    parts = {name: rest for name, *rest in split_by_region(points, tracks, labels, regions)}
    assert list(parts) == ["cell body", "axon"]
    cell_points, cell_tracks, cell_labels, cell_regions = parts["cell body"]
    assert cell_points["x"].to_list() == [10.0, 12.0] and cell_tracks["track_id"].unique().to_list() == [0]
    assert set(np.unique(cell_labels)) == {0, 1} and cell_regions.class_names() == ["cell body"]
    assert parts["axon"][0]["x"].to_list() == [80.0] and parts["axon"][1]["track_id"].to_list() == [1]
    # A save of the detections alone has no tracks to take apart; rows not stamped yet are placed by position.
    assert split_by_region(points, None, labels, regions)[1][2] is None
    unstamped = split_by_region(points.drop("region", "region_class"), None, labels, regions)
    assert [part[1]["x"].to_list() for part in unstamped] == [[10.0, 12.0], [80.0]]
    # Two regions of one name are one part; a name with nothing painted is none.
    regions.table[2] = Region("cell body")
    regions.table[3] = Region("nucleus")
    (name, both, *_rest), = split_by_region(points, tracks, labels, regions)
    assert name == "cell body" and both.height == 3

    params = {
        "sigma_px": 1.3, "n_points": 3, "n_tracks": 2, "n_tracks_linked": 2, "D_est_um2_s": 1.0,
        "track_summary_by_class": {
            "cell body": {"n_regions": 1, "D_est_um2_s": 0.4, "n_tracks": 1},
            "axon": {"n_regions": 1, "D_est_um2_s": 2.0, "n_tracks": 1},
        },
    }
    own = region_params(params, "cell body", n_points=2, n_tracks=1, alone=False)
    assert own["region_classes"] == ["cell body"] and (own["n_points"], own["n_tracks"]) == (2, 1)
    # Its own linking numbers; a count over the whole run is no region's.
    assert own["D_est_um2_s"] == 0.4 and own["n_tracks_linked"] is None and own["sigma_px"] == 1.3
    assert list(own["track_summary_by_class"]) == ["cell body"]
    assert params["n_tracks_linked"] == 2 and "region_classes" not in params
    # The only region of its run keeps the run's numbers.
    alone = region_params({"n_tracks_linked": 5, "D_est_um2_s": 1.0}, "axon", n_points=4, n_tracks=None, alone=True)
    assert alone["n_tracks_linked"] == 5 and alone["D_est_um2_s"] == 1.0 and alone["n_tracks"] is None


def _session(widget, item, qtbot, mask=None):
    """Detect and link the movie of `item` as its row's Detect and Track buttons do, on this thread --
    within `mask` (`(labels, regions)`, painted on its regions layer) or over the whole field."""
    from napari_gemscape2.pipeline import run_detect_step, run_track_step
    from napari_gemscape2.viewer import add_regions_layer

    widget.list_view.setCurrentItem(item)
    qtbot.waitUntil(lambda: widget._loaded is not None and widget._loaded[0] is item, timeout=20000)
    session = widget._ensure_session(item)
    roi = None
    if mask is not None:
        add_regions_layer(widget.viewer, *mask)
        widget._pick_regions_layer("regions")
        roi, session.labels, session.regions = widget._build_regions(session.image.shape[1:])
    run_detect_step(session, sigma=PARAMS.sigma, camera_kwargs=PARAMS.camera_kwargs, mask=roi)
    widget._on_detect_finished(item, session)
    run_track_step(session, PARAMS.search_radius, min_track_length=PARAMS.min_track_length)
    widget._on_track_finished(item, session)
    return session


@needs_qt
def test_a_movie_run_within_regions_is_saved_to_each_regions_folder(qtbot, tmp_path):
    from napari.components import ViewerModel

    from napari_gemscape2.widgets.batch_dialog import BatchDialog
    from napari_gemscape2.widgets.experiment_list import STATUS_COLORS, ExperimentListWidget, Status

    results = tmp_path / "results"
    for seed, name in enumerate(("first", "second", "single", "whole")):
        _movie(tmp_path / f"{name}.ome.tif", seed)
    widget = ExperimentListWidget(ViewerModel())
    qtbot.addWidget(widget)
    widget.list_view.load_folder(tmp_path)
    rows = {item.entry.image_path.name.split(".")[0]: item for item in widget.list_view.items()}
    item, own = rows["first"], rows["first"].entry.result_dir
    save_mask(rows["second"].entry.result_dir, *_two_halves())

    session = _session(widget, item, qtbot, _two_halves())
    assert set(session.points_df["region_class"].unique()) == {"cell body", "axon"}
    # Two regions: the session's layers belong to no one bundle until it is saved.
    assert widget._session_bundle_dir() is None
    assert widget._save_result()

    cell, axon = results / "cell body" / own.name, results / "axon" / own.name
    assert not (own / "manifest.json").exists()
    assert load_mask(own)[1].class_names() == ["cell body", "axon"]
    n_tracks = 0
    for region_dir, region, side in ((cell, "cell body", lambda x: x < W / 2), (axon, "axon", lambda x: x >= W / 2)):
        points, tracks, manifest, _labels, regions = load_result(region_dir)
        assert points.height and points["region_class"].unique().to_list() == [region]
        assert tracks.height and side(tracks["x"]).all()
        assert regions.class_names() == [region] and manifest["params"]["region_classes"] == [region]
        assert manifest["params"]["n_points"] == points.height
        assert manifest["params"]["n_tracks"] == tracks["track_id"].n_unique()
        n_tracks += tracks["track_id"].n_unique()
        # What a batch within that region would write for this movie: it leaves it alone.
        params = DetectTrackParams(**detect_track_params_from_manifest(manifest))
        assert detect_track_is_current(region_dir, params, [region], own)
    assert session.tracks_df["track_id"].n_unique() == n_tracks

    # The row follows its regions' folders, having no bundle of its own.
    assert item.entry.status is Status.UNTOUCHED and item.entry.dot_color() == STATUS_COLORS[Status.COMPLETE]
    assert item.entry.count_text() == f"{n_tracks} tracks in 2 regions"

    # One region's bundle is on screen at a time, the first to start with; the picker has the other.
    qtbot.waitUntil(lambda: widget._shown_bundle == cell and widget._session is not None, timeout=20000)
    picker = widget.bundle_picker
    assert not widget.bundle_row.isHidden()
    assert [picker.itemText(i) for i in range(picker.count())] == ["cell body", "axon"] and picker.currentIndex() == 0
    assert widget._session.points_df["region_class"].unique().to_list() == ["cell body"]
    assert widget.viewer.layers["tracks"].metadata["result_dir"] == str(cell.resolve())
    assert widget._session_bundle_dir() == cell and widget._current_bundle(item) == cell
    # Opening a saved bundle puts the settings it was made with back on the Detect and Track tabs.
    panel = widget.params_panel
    panel._detect.sigma.setValue(2.9)
    panel._tracking.min_track_length.setValue(9)
    panel._tracking.search_radius.setValue(33.0)
    widget._on_bundle_picked(1)
    qtbot.waitUntil(lambda: widget._shown_bundle == axon and widget._session is not None, timeout=20000)
    assert widget.viewer.layers["tracks"].metadata["result_dir"] == str(axon.resolve())
    assert picker.currentIndex() == 1
    assert panel.get_sigma() == pytest.approx(PARAMS.sigma)
    assert panel.get_min_track_length() == PARAMS.min_track_length
    assert panel.get_search_radius() == pytest.approx(PARAMS.search_radius)

    # Saving that bundle again writes it alone.
    untouched = (cell / "manifest.json").stat().st_mtime_ns
    assert widget._save_result()
    assert (cell / "manifest.json").stat().st_mtime_ns == untouched
    assert widget._shown_bundle == axon and not (own / "manifest.json").exists()
    assert load_result(axon)[2]["params"]["region_classes"] == ["axon"]

    # It is the template of a batch from this movie, within its region. Its own movie is listed, up to date.
    entries = [(other.entry.image_path, other.entry.result_dir, False) for other in widget.list_view.items()]
    dialog = BatchDialog(widget._current_bundle(item), results, entries)
    qtbot.addWidget(dialog)
    assert set(_rows(dialog)) == {"first", "second", "single", "whole"}
    assert "template" in _rows(dialog)["first"].text() and "up to date" in _rows(dialog)["first"].text()
    dialog._check_all(True)
    (job,) = dialog.jobs()
    assert (job.image_path, job.region) == (rows["second"].entry.image_path, "axon")
    assert job.result_dir == results / "axon" / rows["second"].entry.result_dir.name
    assert job.mask_dir == rows["second"].entry.result_dir
    # "Redo all": both steps, up to date or not, the template's own bundle too.
    dialog.redo_all()
    plan = dialog.plan()
    assert plan.detect_track and plan.diffusion is dialog.diffusion_check.isEnabled() and not plan.skip_current
    assert {(j.image_path.name.split(".")[0], j.region) for j in plan.jobs} == {("first", "axon"), ("second", "axon")}

    # One region painted: the session is that region's bundle from the start, and stays up when saved.
    one = rows["single"]
    labels, regions = _two_halves()
    session = _session(widget, one, qtbot, keep_classes(labels, regions, ["cell body"]))
    only = results / "cell body" / one.entry.result_dir.name
    assert widget._session_bundle_dir() == only
    assert widget._save_result()
    assert widget._session is session and widget._shown_bundle == only
    assert widget.viewer.layers["tracks"].metadata["result_dir"] == str(only.resolve())
    assert [picker.itemText(i) for i in range(picker.count())] == ["cell body"] and not widget.bundle_row.isHidden()
    manifest = load_manifest(only)
    assert manifest["params"]["region_classes"] == ["cell body"]
    assert manifest["params"]["n_tracks"] == session.tracks_df["track_id"].n_unique()
    assert not (one.entry.result_dir / "manifest.json").exists()
    assert one.entry.dot_color() == STATUS_COLORS[Status.COMPLETE]

    # A movie run over the whole field keeps its bundle where it was.
    bare = rows["whole"]
    _session(widget, bare, qtbot)
    assert widget._session_bundle_dir() == bare.entry.result_dir
    assert widget._save_result()
    assert (bare.entry.result_dir / "manifest.json").exists() and bare.entry.status is Status.COMPLETE
    assert load_manifest(bare.entry.result_dir)["params"].get("region_classes") is None
    assert widget._shown_bundle == bare.entry.result_dir and widget.bundle_row.isHidden()
    assert sorted(path.name for path in results.iterdir() if (path / own.name).is_dir()) == ["axon", "cell body"]


@needs_qt
def test_saving_detections_over_several_regions_leaves_the_tracks_of_the_others_alone(qtbot, tmp_path):
    """Saving detections while setting up one region of a movie painted with several does not take the
    saved tracks of the others away: their bundles are left as they are, and "Save results" rewrites them."""
    from napari.components import ViewerModel

    from napari_gemscape2.widgets.experiment_list import ExperimentListWidget

    results = tmp_path / "results"
    _movie(tmp_path / "first.ome.tif", 0)
    widget = ExperimentListWidget(ViewerModel())
    qtbot.addWidget(widget)
    widget.list_view.load_folder(tmp_path)
    (item,) = widget.list_view.items()
    own = item.entry.result_dir
    _session(widget, item, qtbot, _two_halves())
    assert widget._save_result()
    cell, axon = results / "cell body" / own.name, results / "axon" / own.name
    (axon / "tracks.parquet").unlink()  # the region being set up: detections alone so far
    kept = {name: (cell / name).stat().st_mtime_ns for name in ("points.parquet", "tracks.parquet", "manifest.json")}

    session = _session(widget, item, qtbot, _two_halves())
    assert set(session.points_df["region_class"].unique()) == {"cell body", "axon"}
    assert widget._save_detection_result()
    assert {name: (cell / name).stat().st_mtime_ns for name in kept} == kept
    assert "'cell body' as saved" in widget.params_panel._detect.save_status.text()
    points, tracks, manifest, *_ = load_result(axon)
    assert tracks.height == 0 and points["region_class"].unique().to_list() == ["axon"]
    assert manifest["params"]["n_tracks"] is None

    # Every region with saved tracks: nothing is written.
    assert widget._save_result()
    session = _session(widget, item, qtbot, _two_halves())
    assert not widget._save_detection_result()
    assert (cell / "tracks.parquet").exists() and (axon / "tracks.parquet").exists()

    # One region on its own: its saved tracks stay too, until "Save results" replaces them.
    labels, regions = _two_halves()
    for layer in [layer for layer in widget.viewer.layers if layer.name.startswith("regions")]:
        widget.viewer.layers.remove(layer)
    _session(widget, item, qtbot, keep_classes(labels, regions, ["axon"]))
    assert not widget._save_detection_result()
    assert (axon / "tracks.parquet").exists() and (cell / "tracks.parquet").exists()
    assert "replaces them" in widget.params_panel._detect.save_status.text()


@needs_qt
def test_saving_results_again_rewrites_only_the_regions_that_changed(qtbot, tmp_path):
    """"Save results" of a movie re-tracked unchanged leaves its region bundles -- and the analyses made from
    their tracks -- as they are; a region whose tracks changed is rewritten."""
    from napari.components import ViewerModel

    from napari_gemscape2.widgets.experiment_list import ExperimentListWidget

    results = tmp_path / "results"
    _movie(tmp_path / "first.ome.tif", 0)
    widget = ExperimentListWidget(ViewerModel())
    qtbot.addWidget(widget)
    widget.list_view.load_folder(tmp_path)
    (item,) = widget.list_view.items()
    own = item.entry.result_dir
    _session(widget, item, qtbot, _two_halves())
    assert widget._save_result()
    cell, axon = results / "cell body" / own.name, results / "axon" / own.name
    analyze_bundle(cell, DiffusionSettings())
    saved = {d: {f.name: f.stat().st_mtime_ns for f in d.iterdir()} for d in (cell, axon)}

    _session(widget, item, qtbot, _two_halves())
    assert widget._save_result()
    assert {d: {f.name: f.stat().st_mtime_ns for f in d.iterdir()} for d in (cell, axon)} == saved
    # Said once the first region's bundle is on screen.
    qtbot.waitUntil(lambda: "unchanged" in widget.params_panel._tracking.save_status.text(), timeout=20000)
    assert analysis_is_current(cell, DiffusionSettings())

    # The axon's tracks cut short: only its bundle is written again.
    session = _session(widget, item, qtbot, _two_halves())
    session.tracks_df = session.tracks_df.filter(~((pl.col("region") == 2) & (pl.col("track_id") % 2 == 0)))
    assert widget._save_result()
    assert {f.name: f.stat().st_mtime_ns for f in cell.iterdir()} == saved[cell]
    assert (axon / "manifest.json").stat().st_mtime_ns != saved[axon]["manifest.json"]


@needs_qt
@pytest.mark.parametrize("how", ["table", "layer"])
def test_a_region_renamed_reaches_the_saved_mask_even_when_work_started_before_the_load(qtbot, tmp_path, how):
    """Naming the region "cell body" -- in the regions table, or by renaming its layer in napari's layer list --
    is saved as the movie's mask, also when Detect was pressed before the movie had finished loading."""
    from napari.components import ViewerModel
    from qtpy.QtCore import Qt

    from napari_gemscape2.widgets.experiment_list import ExperimentListWidget

    _movie(tmp_path / "a.ome.tif", 0)
    widget = ExperimentListWidget(ViewerModel())
    qtbot.addWidget(widget)
    widget.list_view.load_folder(tmp_path)
    (item,) = widget.list_view.items()
    widget.list_view.setCurrentItem(item)
    widget._ensure_session(item)  # what Detect does first, before the row's load has landed
    widget._on_new_regions_layer_requested()
    layer = widget._regions_layer
    rows, cols = np.nonzero(np.ones((H, W // 2), bool))
    layer.data_setitem((rows, cols), 1)
    panel = widget.params_panel.regions_panel
    qtbot.waitUntil(lambda: panel.table.rowCount() == 1, timeout=2000)
    if how == "table":
        edit = panel.table.cellWidget(0, 2).lineEdit()
        edit.selectAll()
        qtbot.keyClicks(edit, "cell body")
        qtbot.keyClick(edit, Qt.Key.Key_Return)
    else:
        layer.name = "cell body"
        assert panel.table.cellWidget(0, 2).currentText() == "cell body"
        # A region painted on it afterwards takes the layer's name too; one named in the table keeps its own.
        layer.data_setitem((np.array([0]), np.array([W - 1])), 2)
        qtbot.waitUntil(lambda: panel.table.rowCount() == 2, timeout=2000)
    qtbot.waitUntil(lambda: (item.entry.result_dir / "mask.json").exists(), timeout=3000)
    widget._autosave_regions(item)
    assert set(load_mask(item.entry.result_dir)[1].class_names()) == {"cell body"}
    # An unnamed layer ("regions", napari's "Labels") names nothing.
    layer.name = "Labels [2]"
    assert set(panel.regions().class_names()) == {"cell body"}


@needs_qt
def test_a_region_named_before_it_is_painted_keeps_its_name(qtbot, tmp_path):
    """Pressing "+", naming the new row "cell body", then painting it saves "cell body" -- even when the mask's
    autosave runs in between, while nothing is painted with the label yet."""
    from napari.components import ViewerModel
    from qtpy.QtCore import Qt

    from napari_gemscape2.widgets.experiment_list import ExperimentListWidget

    _movie(tmp_path / "a.ome.tif", 0)
    widget = ExperimentListWidget(ViewerModel())
    qtbot.addWidget(widget)
    widget.list_view.load_folder(tmp_path)
    (item,) = widget.list_view.items()
    widget.list_view.setCurrentItem(item)
    qtbot.waitUntil(lambda: widget._loaded is not None and widget._loaded[0] is item, timeout=20000)
    widget._on_new_regions_layer_requested()
    layer = widget._regions_layer
    panel = widget.params_panel.regions_panel
    panel.add_button.click()
    assert panel.table.rowCount() == 1
    edit = panel.table.cellWidget(0, 2).lineEdit()
    edit.selectAll()
    qtbot.keyClicks(edit, "cell body")
    qtbot.keyClick(edit, Qt.Key.Key_Return)
    widget._autosave_regions(item)  # what the 1 s autosave does, before anything is painted
    assert panel.regions().class_names() == []  # nothing painted: nothing to save yet...
    rows, cols = np.nonzero(np.ones((H, W // 2), bool))
    layer.data_setitem((rows, cols), int(layer.selected_label))
    qtbot.wait(400)  # the table's refresh
    widget._autosave_regions(item)
    # ...but the name given to the row is the one saved, and the one the row shows.
    assert load_mask(item.entry.result_dir)[1].class_names() == ["cell body"]
    assert panel.table.cellWidget(0, 2).currentText() == "cell body"


@needs_qt
def test_the_diffusion_widget_analyzes_one_region_at_a_time_and_says_which(qtbot, tmp_path, monkeypatch):
    from napari.components import ViewerModel
    from qtpy.QtWidgets import QMessageBox

    from napari_gemscape2.widgets.diffusion_panel import DiffusionAnalysisWidget
    from napari_gemscape2.widgets.experiment_list import ExperimentListWidget

    results = tmp_path / "results"
    _movie(tmp_path / "first.ome.tif", 0)
    viewer = ViewerModel()
    widget = ExperimentListWidget(viewer)
    qtbot.addWidget(widget)
    widget.list_view.load_folder(tmp_path)
    (item,) = widget.list_view.items()
    session = _session(widget, item, qtbot, _two_halves())
    diffusion = DiffusionAnalysisWidget(viewer)
    qtbot.addWidget(diffusion)
    qtbot.waitUntil(lambda: diffusion.has_tracks, timeout=10000)
    row = diffusion._region_row

    def entries():
        return [row.combo.itemText(i) for i in range(row.combo.count())]

    # A session not saved yet holds both regions: compared, or one at a time.
    assert not row.isHidden()
    assert entries() == ["all 2 regions, compared", "axon", "cell body"]
    assert "not saved yet" in row.note.text()
    every = diffusion.diffkit_tracks_for_fit()["track_id"].n_unique()
    assert set(diffusion.plot_groups(None)) == {"axon", "cell body"}
    row.combo.setCurrentIndex(1)
    row.combo.activated.emit(1)
    assert diffusion.selected_region_class() == "axon"
    axon_ids = set(session.tracks_df.filter(pl.col("region_class") == "axon")["track_id"].to_list())
    # Fits run on that region alone, with "restrict to filtered" off.
    assert not diffusion._restrict_checkbox.isChecked()
    assert set(diffusion.diffkit_tracks_for_fit()["track_id"].unique().to_list()) == axon_ids
    assert len(axon_ids) < every
    assert set(diffusion.plot_groups(diffusion.combined_filtered_track_ids())) == {"axon"}
    assert diffusion.analyzed_region_names() == ["axon"]
    assert f"{len(axon_ids)} of {every} tracks" in row.note.text()

    # Saved: one bundle per region, the first on screen, named in full; the other region is a pick away.
    assert widget._save_result()
    cell, axon = results / "cell body" / item.entry.result_dir.name, results / "axon" / item.entry.result_dir.name
    qtbot.waitUntil(lambda: diffusion.result_dir is not None and diffusion.result_dir.parent.name == "cell body",
                    timeout=20000)
    assert entries() == ["cell body", "axon — its saved results"] and row.combo.currentIndex() == 0
    assert diffusion.selected_region_class() is None
    assert "cell body/" in diffusion._source_label.text() and "saved in cell body/" in row.note.text()
    assert list(diffusion.plot_groups(None)) == ["cell body"]

    # An analysis not saved is not dropped without asking.
    diffusion._analysis_unsaved = True
    monkeypatch.setattr(QMessageBox, "question", lambda *a, **k: QMessageBox.StandardButton.No)
    row.combo.activated.emit(1)
    assert widget._shown_bundle == cell and row.combo.currentIndex() == 0
    monkeypatch.setattr(QMessageBox, "question", lambda *a, **k: QMessageBox.StandardButton.Yes)
    row.combo.activated.emit(1)
    qtbot.waitUntil(lambda: diffusion.result_dir is not None and diffusion.result_dir.parent.name == "axon",
                    timeout=20000)
    assert widget._shown_bundle == axon and widget.bundle_picker.currentIndex() == 1
    assert entries() == ["axon", "cell body — its saved results"]
    assert set(diffusion._diffkit_tracks["track_id"].unique().to_list()) and not diffusion.analysis_unsaved


@needs_qt
def test_a_batch_needs_a_template_with_a_saved_analysis_and_asks_before_leaving_analyses_out_of_date(
    qtbot, tmp_path, monkeypatch
):
    from qtpy.QtCore import Qt

    from napari_gemscape2.widgets.batch_dialog import BatchDialog

    results = tmp_path / "results"
    for seed, name in enumerate(("template", "analyzed")):
        _movie(tmp_path / f"{name}.ome.tif", seed)
        detect_track_bundle(tmp_path / f"{name}.ome.tif", results / name, PARAMS, packages={})
    analyze_bundle(results / "analyzed", DiffusionSettings())
    entries = [(tmp_path / f"{name}.ome.tif", results / name, False) for name in ("template", "analyzed")]

    def dialog_from(template):
        dialog = BatchDialog(results / template, results, entries)
        qtbot.addWidget(dialog)
        return dialog

    # Tracked but never analyzed: it lists the movies but won't run, not even "Redo all".
    dialog = dialog_from("template")
    assert not dialog.has_analysis() and not dialog.diffusion_check.isEnabled()
    dialog.skip_check.setChecked(False)
    dialog._check_all(True)
    assert dialog.jobs() and not dialog.run_button.isEnabled() and not dialog.redo_button.isEnabled()
    assert "no saved diffusion analysis" in dialog.warning.text()
    dialog.accept()
    assert dialog.result() != BatchDialog.DialogCode.Accepted

    # A template with one runs; re-tracking an analyzed movie without the analysis step asks first.
    dialog = dialog_from("analyzed")
    assert dialog.has_analysis() and dialog.run_button.isEnabled() is False  # nothing ticked: both up to date
    dialog.skip_check.setChecked(False)
    rows = _rows(dialog)
    rows["analyzed"].setCheckState(Qt.CheckState.Checked)
    assert dialog.run_button.isEnabled() and dialog.analyses_left_outdated() == 0
    assert "no saved diffusion analysis" not in dialog.warning.text()
    dialog.diffusion_check.setChecked(False)
    assert dialog.analyses_left_outdated() == 1 and "leaves out of date" in dialog.warning.text()
    # The template, without an analysis of its own, isn't counted.
    rows["template"].setCheckState(Qt.CheckState.Checked)
    assert dialog.analyses_left_outdated() == 1
    asked = []
    monkeypatch.setattr(dialog, "_confirm_outdated", lambda n: asked.append(n) or False)
    dialog.accept()
    assert asked == [1] and dialog.result() != BatchDialog.DialogCode.Accepted
    monkeypatch.setattr(dialog, "_confirm_outdated", lambda n: True)
    dialog.accept()
    assert dialog.result() == BatchDialog.DialogCode.Accepted
    # Ticked, the analysis step redoes it: nothing to ask.
    dialog.diffusion_check.setChecked(True)
    assert dialog.analyses_left_outdated() == 0 and "leaves out of date" not in dialog.warning.text()
