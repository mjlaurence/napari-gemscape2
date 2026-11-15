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


def test_the_config_records_the_region_names(tmp_path):
    config = tmp_path / "results" / "batch.toml"
    config.parent.mkdir()
    write_batch_config(
        config, results_root=config.parent, template=config.parent / "a", inputs=[(tmp_path / "b.tif", "b")],
        diffusion=True, region_classes=["cell body"],
    )
    import tomllib

    assert tomllib.loads(config.read_text(encoding="utf-8"))["region_classes"] == ["cell body"]


@pytest.fixture(scope="module")
def folder(tmp_path_factory):
    """A template analyzed within its "cell body", and three more movies: one with a cell body and an axon
    painted, one with other regions, one with no mask."""
    root = tmp_path_factory.mktemp("batch")
    results = root / "results"
    for seed, name in enumerate(("template", "both", "other", "bare")):
        _movie(root / f"{name}.ome.tif", seed)
    labels, regions = _two_halves()
    save_mask(results / "template", *keep_classes(labels, regions, ["cell body"]))
    save_mask(results / "both", labels, regions)
    save_mask(results / "other", *_two_halves(left="soma"))
    detect_track_bundle(root / "template.ome.tif", results / "template", PARAMS, packages={})
    analyze_bundle(results / "template", DiffusionSettings())
    return root


def _run(plan):
    """`run_batch_worker`'s body, on this thread; returns each job's `(ok, message)`."""
    from napari_gemscape2.widgets.batch_dialog import BatchEmitter, run_batch_worker

    emitter, finished = BatchEmitter(), {}
    emitter.job_finished.connect(lambda index, ok, message: finished.__setitem__(index, (ok, message)))
    run_batch_worker.__wrapped__(plan, threading.Event(), emitter)
    return finished


def _dialog(qtbot, folder):
    from napari_gemscape2.widgets.batch_dialog import BatchDialog

    results = folder / "results"
    entries = [(folder / f"{name}.ome.tif", results / name, False) for name in ("both", "other", "bare")]
    dialog = BatchDialog(results / "template", results, entries)
    qtbot.addWidget(dialog)
    return dialog


@needs_qt
def test_a_batch_runs_only_movies_with_the_templates_region_and_only_within_it(qtbot, folder):
    from qtpy.QtCore import Qt

    results = folder / "results"
    assert template_region_classes(results / "template") == ["cell body"]

    dialog = _dialog(qtbot, folder)
    rows = {item.data(Qt.ItemDataRole.UserRole).image_path.name: item for item in dialog._items()}
    enabled = {name: bool(item.flags() & Qt.ItemFlag.ItemIsEnabled) for name, item in rows.items()}
    assert enabled == {"both.ome.tif": True, "other.ome.tif": False, "bare.ome.tif": False}
    assert 'no "cell body" region painted' in rows["other.ome.tif"].text()
    assert 'no "cell body" region painted' in rows["bare.ome.tif"].text()
    dialog._check_all(True)
    plan = dialog.plan()
    assert [job.result_dir.name for job in plan.jobs] == ["both"] and plan.region_classes == ["cell body"]

    finished = _run(plan)
    assert finished[0][0], finished
    points, tracks, manifest, labels, regions = load_result(results / "both")
    # Detected, tracked and analyzed within the cell body alone, though the axon is painted too.
    assert points.height and points["region_class"].unique().to_list() == ["cell body"]
    assert tracks.height and (tracks["x"] < W / 2).all()
    assert regions.class_names() == ["cell body"] and manifest["params"]["region_classes"] == ["cell body"]
    assert load_mask(results / "both")[1].class_names() == ["cell body", "axon"]
    assert not mask_is_stale(results / "both")
    summary = load_diffusion_summary(results / "both")
    assert summary["region_classes"] == ["cell body"]

    # A movie without the region fails rather than being run over the whole field.
    from napari_gemscape2.widgets.batch_dialog import BatchJob, BatchPlan

    forced = BatchPlan(
        results / "template", results, [BatchJob(folder / "bare.ome.tif", results / "bare")],
        detect_track=True, diffusion=True, write_config=False, region_classes=["cell body"],
    )
    ok, message = _run(forced)[0]
    assert not ok and "no regions mask" in message
    assert not (results / "bare" / "manifest.json").exists()


@needs_qt
def test_a_second_batch_leaves_up_to_date_movies_alone(qtbot, folder):
    from qtpy.QtCore import Qt

    from napari_gemscape2.widgets.batch_dialog import BatchJob, BatchPlan

    results = folder / "results"
    both = results / "both"
    if not (both / "manifest.json").exists():
        pytest.skip("needs the batch of the test above")
    template_params = DetectTrackParams(**detect_track_params_from_manifest(load_manifest(results / "template")))
    settings = DiffusionSettings(
        **{**settings_from_summary(load_diffusion_summary(results / "template")), "region_classes": ["cell body"]}
    )
    assert detect_track_is_current(both, template_params, ["cell body"])
    assert analysis_is_current(both, settings)
    # Not what a run over its whole mask, or with other settings, would write.
    assert not detect_track_is_current(both, template_params)
    assert not detect_track_is_current(both, DetectTrackParams(**{**template_params.__dict__, "sigma": 1.5}), ["cell body"])
    assert not analysis_is_current(both, DiffusionSettings(**{**settings.__dict__, "min_frames": 5}))

    dialog = _dialog(qtbot, folder)
    row = next(i for i in dialog._items() if i.data(Qt.ItemDataRole.UserRole).result_dir == both)
    assert "up to date" in row.text() and not row.flags() & Qt.ItemFlag.ItemIsEnabled
    dialog._check_all(True)
    assert dialog.jobs() == []
    # Unticking the skip makes it runnable again.
    dialog.skip_check.setChecked(False)
    assert row.flags() & Qt.ItemFlag.ItemIsEnabled

    def written():
        return {p.name: p.stat().st_mtime_ns for p in both.iterdir()}

    before = written()
    plan = BatchPlan(
        results / "template", results, [BatchJob(folder / "both.ome.tif", both)],
        detect_track=True, diffusion=True, write_config=False, region_classes=["cell body"],
    )
    ok, message = _run(plan)[0]
    assert ok and "detect+track up to date" in message and "diffusion analysis up to date" in message
    assert written() == before

    # Repainting its cell body makes the tracks, and so the analysis, out of date.
    labels, regions = load_mask(both)
    labels[:, : W // 4] = 0
    save_mask(both, labels, regions)
    assert not detect_track_is_current(both, template_params, ["cell body"])
    ok, message = _run(plan)[0]
    assert ok and "up to date" not in message
    assert np.array_equal(load_regions(both)[0] == 1, labels == 1)
    assert json.loads((both / "diffusion_summary.json").read_text(encoding="utf-8"))["region_classes"] == ["cell body"]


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
