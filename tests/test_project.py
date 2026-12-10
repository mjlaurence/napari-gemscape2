"""A project's settings file, and "Update all" (`update`): every movie and painted region run with them, what is
current left alone."""

import math
import threading

import pytest

from napari_gemscape2.batch import analysis_current, detect_track_bundle
from napari_gemscape2.diffusion_batch import DiffusionSettings, analysis_is_current, analyze_bundle
from napari_gemscape2.project import PROJECT_FILENAME, find_project, load_project, project_from_bundle, write_project
from napari_gemscape2.results import result_dir_for, save_mask
from napari_gemscape2.update import ANALYZE, BLOCKED, CURRENT, TRACK, plan_update, run_update

from test_batch import PARAMS, _movie, _two_halves, needs_qt

DETECT = dict(sigma=PARAMS.sigma, search_radius=PARAMS.search_radius, min_track_length=PARAMS.min_track_length,
              camera_kwargs=dict(PARAMS.camera_kwargs))


def test_a_project_file_reads_back_as_it_was_written(tmp_path):
    detect = {**DETECT, "point_filters": {"se_pos": (None, 0.8), "flux": (95.0, None)},
              "detect_kwargs": {"p_real": 0.99, "width": (1.0, 1.5)}, "path_1d": {"tracer": "skeleton", "refine": True}}
    diffusion = {"min_frames": 3, "grid": {"D_min_um2_s": 1e-05, "D_max_um2_s": 10.0, "n_D": 601},
                 "filters": {"D": (0.001, None)}, "spatial_n_classes": None}
    path = write_project(tmp_path, detect, diffusion, two_d_regions=["cell body"], source="a bundle")
    assert path == tmp_path / PROJECT_FILENAME
    settings = load_project(path)
    params = settings.detect_params()
    assert params.point_filters == {"se_pos": (None, 0.8), "flux": (95.0, None)}
    assert params.detect_kwargs == {"p_real": 0.99, "width": (1.0, 1.5)}
    assert params.path_1d == {"tracer": "skeleton", "refine": True}
    # One region run in 2D in every movie; the rest along their paths.
    assert settings.detect_params("cell body").path_1d is None
    assert settings.detect_params("axon").path_1d == params.path_1d
    within = settings.diffusion_settings("axon")
    assert within.region_classes == ["axon"] and within.filters == {"D": (0.001, None)}
    assert within.grid["n_D"] == 601 and settings.unmasked == "skip" and settings.reanalyze_on_save
    # Found from a folder under it.
    (tmp_path / "WT" / "results").mkdir(parents=True)
    assert find_project(tmp_path / "WT" / "results") == path


@pytest.mark.parametrize("line, message", [
    ("colour = 1", "unknown settings colour"),
    ('unmasked = "maybe"', "`unmasked` must be one of"),
    ("[diffusion]\nmin_frame = 3", "unknown keys: min_frame"),
    ("[detect_track]\nsearch_radius = 3.0", "needs `sigma`"),
])
def test_a_project_file_says_what_is_wrong_with_it(tmp_path, line, message):
    path = tmp_path / PROJECT_FILENAME
    text = line if line.startswith("[detect_track]") else f"{line}\n[detect_track]\nsigma = 1.3"
    if line.startswith("[diffusion]"):
        text = f"[detect_track]\nsigma = 1.3\n{line}"
    path.write_text(text)
    with pytest.raises(ValueError, match=message):
        load_project(path)


@pytest.fixture
def project(tmp_path):
    """Two genotypes' folders under one project: movies with two regions painted, one with a "soma" and an
    axon, one with no mask."""
    for genotype, names in {"WT": ("a", "b"), "mut": ("c",)}.items():
        data = tmp_path / genotype
        data.mkdir()
        for seed, name in enumerate(names):
            _movie(data / f"{name}.ome.tif", seed)
            save_mask(result_dir_for(data / "results", data / f"{name}.ome.tif"),
                      *_two_halves(left="soma" if name == "b" else "cell body"))
        _movie(data / "bare.ome.tif", 7)
    write_project(tmp_path, DETECT, {"min_frames": 3})
    return tmp_path


def _states(plan):
    return {(item.job.image_path.stem.split(".")[0], item.job.region): (item.action, item.reason) for item in plan.items}


def test_update_runs_every_painted_region_once_and_then_leaves_them(project):
    settings = load_project(project / PROJECT_FILENAME)
    plan = plan_update(settings)
    assert {key: action for key, (action, _why) in _states(plan).items()} == {
        ("a", "cell body"): TRACK, ("a", "axon"): TRACK, ("b", "soma"): TRACK, ("b", "axon"): TRACK,
        ("c", "cell body"): TRACK, ("c", "axon"): TRACK,
    }
    assert {why for _action, why in _states(plan).values()} == {"never tracked"}
    assert sorted(path.name for path in plan.unmasked) == ["bare.ome.tif", "bare.ome.tif"]

    done = []
    assert run_update(plan, on_done=lambda item, ok, message: done.append(ok)) == (6, 0) and all(done)
    # Each region's bundle in the region's own results folder.
    assert (project / "WT" / "results" / "soma" / "b.ome" / "loglik_D.parquet").exists()
    assert (project / "mut" / "results" / "axon" / "c.ome" / "manifest.json").exists()
    assert {action for action, _why in _states(plan_update(settings)).values()} == {CURRENT}

    # A region repainted; a region's tracks lost to a detections-only save; the analysis settings changed.
    labels, regions = _two_halves(left="soma")
    labels[:6, :6] = 2
    save_mask(project / "WT" / "results" / "b.ome", labels, regions)
    (project / "mut" / "results" / "axon" / "c.ome" / "tracks.parquet").unlink()
    states = _states(plan_update(settings))
    assert states[("b", "soma")] == (TRACK, "mask repainted since its tracks were made")
    assert states[("b", "axon")][0] == TRACK
    assert states[("c", "axon")] == (TRACK, "tracks gone (detections saved alone)")
    assert states[("a", "cell body")] == (CURRENT, "")

    write_project(project, DETECT, {"min_frames": 4})
    settings = load_project(project / PROJECT_FILENAME)
    states = _states(plan_update(settings, project / "WT"))
    assert {key[0] for key in states} == {"a", "b"}  # just the folder asked about
    assert states[("a", "axon")][0] == ANALYZE and states[("b", "soma")][0] == TRACK


def test_update_says_what_it_would_do_and_runs_nothing_on_a_dry_run(project):
    from typer.testing import CliRunner

    from napari_gemscape2.cli import app

    result = CliRunner().invoke(app, ["update", str(project / "WT"), "--dry-run"])
    assert result.exit_code == 0, result.output
    assert "4 runs: 4 track, 0 analyze, 0 blocked, 0 up to date" in result.output
    assert "never tracked" in result.output and not (project / "WT" / "results" / "soma").exists()

    result = CliRunner().invoke(app, ["update", str(project / "mut")])
    assert result.exit_code == 0, result.output
    assert (project / "mut" / "results" / "cell body" / "c.ome" / "loglik_D.parquet").exists()


def test_a_project_is_made_from_an_analyzed_bundle(project):
    from typer.testing import CliRunner

    from napari_gemscape2.cli import app

    bundle = project / "WT" / "results" / "cell body" / "a.ome"
    detect_track_bundle(project / "WT" / "a.ome.tif", bundle, PARAMS, packages={}, region_classes=["cell body"],
                        mask_dir=project / "WT" / "results" / "a.ome")
    with pytest.raises(ValueError, match="no saved diffusion analysis"):
        project_from_bundle(bundle)
    analyze_bundle(bundle, DiffusionSettings(min_frames=4, region_classes=["cell body"]))
    (project / PROJECT_FILENAME).unlink()
    result = CliRunner().invoke(app, ["project-init", str(bundle), "--two-d", "cell body"])
    assert result.exit_code == 0, result.output
    # Into the data folder the results are in.
    settings = load_project(project / "WT" / PROJECT_FILENAME)
    assert settings.diffusion["min_frames"] == 4 and "region_classes" not in settings.diffusion
    assert settings.two_d_regions == ["cell body"] and math.isclose(settings.detect_track["sigma"], PARAMS.sigma)
    assert CliRunner().invoke(app, ["project-init", str(bundle)]).exit_code == 1  # not over one already there


def test_an_analysis_saved_without_its_region_counts_for_a_bundle_made_within_it(project):
    """An analysis saved from the widget names no region; of a bundle made within one region alone it is the
    analysis within that region."""
    data = project / "WT"
    bundle = data / "results" / "axon" / "a.ome"
    detect_track_bundle(data / "a.ome.tif", bundle, PARAMS, packages={}, region_classes=["axon"],
                        mask_dir=data / "results" / "a.ome")
    analyze_bundle(bundle, DiffusionSettings())
    within = DiffusionSettings(region_classes=["axon"])
    assert not analysis_is_current(bundle, within)
    assert analysis_current(bundle, within)
    assert not analysis_current(bundle, DiffusionSettings(region_classes=["cell body"]))


def test_a_one_d_project_blocks_a_movie_with_no_path(project):
    write_project(project, {**DETECT, "path_1d": {}}, {"min_frames": 3}, two_d_regions=["cell body"])
    settings = load_project(project / PROJECT_FILENAME)
    states = _states(plan_update(settings, project / "mut"))
    assert states[("c", "axon")] == (BLOCKED, "1D project: no path image found for it")
    # A region run in 2D needs no path.
    assert states[("c", "cell body")][0] == TRACK
    assert run_update(plan_update(settings, project / "mut"), cancel_event=threading.Event()) == (1, 0)


@needs_qt
def test_update_all_in_the_experiment_list_runs_what_is_not_current(qtbot, project, monkeypatch):
    from napari.components import ViewerModel
    from qtpy.QtWidgets import QDialog, QMessageBox

    from napari_gemscape2.widgets import update_dialog
    from napari_gemscape2.widgets.experiment_list import ExperimentListWidget

    shown = []
    monkeypatch.setattr(update_dialog.UpdateDialog, "exec", lambda self: shown.append(self) or QDialog.DialogCode.Accepted)
    monkeypatch.setattr(QMessageBox, "exec", lambda self: 0)
    widget = ExperimentListWidget(ViewerModel())
    qtbot.addWidget(widget)
    widget.list_view.load_folder(project / "mut")
    widget._open_update_dialog()
    (dialog,) = shown
    assert dialog.run_button.text() == "Run 2" and "never tracked" in dialog.text.toPlainText()
    assert not dialog.whole.isHidden()  # the project is the folder above
    qtbot.waitUntil(lambda: widget._worker is None, timeout=120000)
    assert "Update all finished: 2 of 2" in widget.progress_label.text()
    states = _states(plan_update(load_project(project / PROJECT_FILENAME), project / "mut"))
    assert {action for action, _why in states.values()} == {CURRENT}
