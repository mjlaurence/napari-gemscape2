"""`bundle_check`: a sound bundle has no problems; a damaged, half-saved or out-of-date one says which file
and why, in the library, `gemscape2 check` and the experiment list's "Check…" dialog. And a save that fails
halfway leaves the file it was replacing as it was."""

import shutil

import polars as pl
import pytest
from test_pooling import _bundle
from typer.testing import CliRunner

from napari_gemscape2.bundle_check import BROKEN, NOTE, ORPHAN, STALE, check_bundle, check_folder, counts
from napari_gemscape2.cli import app
from napari_gemscape2.diffusion_batch import DiffusionSettings, analyze_bundle
from napari_gemscape2.pooling import NO_TRACKS, STALE_ANALYSIS, analysis_problem, load_pooled_bundle
from napari_gemscape2.results import (
    TRACKS_SUMMARY_FILENAME,
    load_result,
    write_csv,
    write_detection_result,
)


@pytest.fixture(scope="module")
def analyzed(tmp_path_factory):
    root = tmp_path_factory.mktemp("check")
    bundle = _bundle(root, "wt_1", 0.05, 1)
    analyze_bundle(bundle, DiffusionSettings())
    return bundle


def _copy(bundle, tmp_path, name):
    """A copy of `bundle` at `results/<name>`, with an (empty) movie of its name beside `results/`."""
    out = tmp_path / "results" / name
    shutil.copytree(bundle, out)
    (tmp_path / f"{out.name}.nd2").touch()
    return out


def _levels(problems):
    return [(p.level, p.file) for p in problems]


def test_a_sound_bundle_has_no_problems(analyzed):
    assert check_bundle(analyzed) == []
    assert analysis_problem(analyzed) == ""


def test_saving_detections_over_an_analyzed_bundle_is_reported_not_a_column_error(analyzed, tmp_path):
    """What the "damaged" tracks_summary.csv was: the tracks removed under a saved analysis."""
    bundle = _copy(analyzed, tmp_path, "redetected")
    points, _tracks, manifest, _l, _r = load_result(bundle)
    write_detection_result(bundle, points, manifest)
    problems = check_bundle(bundle)
    assert _levels(problems) == [(BROKEN, "tracks.parquet")]
    assert "Save detections" in problems[0].message and "re-run Track" in problems[0].message
    assert analysis_problem(bundle) == NO_TRACKS
    with pytest.raises(ValueError, match="Save detections"):
        load_pooled_bundle(bundle)


def test_a_truncated_or_wrong_file_is_broken(analyzed, tmp_path):
    cut = _copy(analyzed, tmp_path, "cut")
    (cut / "tracks.parquet").write_bytes((cut / "tracks.parquet").read_bytes()[:300])
    problems = check_bundle(cut)
    assert _levels(problems) == [(BROKEN, "tracks.parquet")]
    assert "can't be read" in problems[0].message

    wrong = _copy(analyzed, tmp_path, "wrong")
    pl.read_csv(wrong / TRACKS_SUMMARY_FILENAME).drop("track_id").write_csv(wrong / TRACKS_SUMMARY_FILENAME)
    problems = check_bundle(wrong)
    assert _levels(problems) == [(BROKEN, TRACKS_SUMMARY_FILENAME)]
    assert "no track_id column" in problems[0].message

    gone = _copy(analyzed, tmp_path, "gone")
    (gone / "manifest.json").unlink()
    assert (BROKEN, "manifest.json") in _levels(check_bundle(gone))


def test_retracked_tracks_make_the_analysis_out_of_date_and_leftovers_a_note(analyzed, tmp_path):
    bundle = _copy(analyzed, tmp_path, "retracked")
    tracks = pl.read_parquet(bundle / "tracks.parquet")
    tracks.filter(pl.col("track_id") != 3).write_parquet(bundle / "tracks.parquet")
    (bundle / ".tracks_summary.partial.csv").write_text("half a tab")
    (bundle / "._tracks.parquet").write_bytes(b"\0")  # an exFAT drive's metadata file: not ours
    problems = check_bundle(bundle)
    assert _levels(problems) == [(STALE, "diffusion_summary.json"), (NOTE, ".tracks_summary.partial.csv")]
    assert analysis_problem(bundle) == STALE_ANALYSIS


def test_the_folder_report_and_the_cli(analyzed, tmp_path):
    _copy(analyzed, tmp_path, "sound")
    cut = _copy(analyzed, tmp_path, "cut")
    (cut / "loglik_D.parquet").write_bytes(b"PAR1")
    (tmp_path / "results" / "pooled" / "region").mkdir(parents=True)  # pooled outputs are not bundles
    (tmp_path / "results" / "pooled" / "region" / "pooled_summary.json").write_text("{")
    report = check_folder(tmp_path)
    assert sorted(b.name for b in report) == ["cut", "sound"]
    assert counts(report) == {BROKEN: 1, ORPHAN: 0, STALE: 0, NOTE: 0, "fine": 1}

    result = CliRunner().invoke(app, ["check", str(tmp_path)])  # the movies' folder: its results/
    assert result.exit_code == 1
    assert "cut\n  [broken] loglik_D.parquet: can't be read" in result.output
    assert "2 bundles checked, 1 sound, 1 broken" in result.output
    shutil.rmtree(cut)
    result = CliRunner().invoke(app, ["check", str(tmp_path / "results"), "--all"])
    assert result.exit_code == 0 and "sound  [sound]" in result.output


def test_one_region_at_a_time(analyzed, tmp_path):
    """Region folders (`results/<region>/<movie>/`) are checked apart, and so are the movies' own folders."""
    from napari_gemscape2.bundle_check import OWN_FOLDERS, regions, results_root

    results = tmp_path / "results"
    _copy(analyzed, tmp_path, "cell body/m1")
    cut = _copy(analyzed, tmp_path, "anterior proximal primary dendrite/m1")
    (cut / "tracks.parquet").write_bytes(b"PAR1")
    _copy(analyzed, tmp_path, "m2")
    assert results_root(tmp_path) == results and results_root(results) == results
    assert regions(results) == ["anterior proximal primary dendrite", "cell body", OWN_FOLDERS]
    assert [b.name for b in check_folder(results, region="cell body")] == ["m1"]
    assert counts(check_folder(results, region="anterior proximal primary dendrite"))[BROKEN] == 1
    assert [b.name for b in check_folder(results, region=OWN_FOLDERS)] == ["m2"]

    result = CliRunner().invoke(app, ["check", str(tmp_path), "--region", "cell body"])
    assert result.exit_code == 0 and "1 bundle checked, 1 sound" in result.output
    result = CliRunner().invoke(app, ["check", str(tmp_path), "--region", "anterior proximal primary dendrite"])
    assert result.exit_code == 1 and "m1\n  [broken] tracks.parquet" in result.output
    result = CliRunner().invoke(app, ["check", str(tmp_path), "--region", "axon"])
    assert result.exit_code != 0 and "'cell body'" in result.output


def test_a_save_that_fails_halfway_leaves_the_old_file(analyzed, tmp_path, monkeypatch):
    bundle = _copy(analyzed, tmp_path, "failing")
    path = bundle / TRACKS_SUMMARY_FILENAME
    before = path.read_bytes()

    def half_then_fail(self, file, *args, **kwargs):
        open(file, "w").write("result_id,tra")
        raise OSError("No space left on device")

    monkeypatch.setattr(pl.DataFrame, "write_csv", half_then_fail)
    with pytest.raises(OSError):
        write_csv(pl.DataFrame({"a": [1]}), path)
    assert path.read_bytes() == before
    assert sorted(p.name for p in bundle.iterdir() if "partial" in p.name) == []
    monkeypatch.undo()
    assert check_bundle(bundle) == []


def test_the_check_dialog_and_the_save_warning(analyzed, tmp_path, qtbot):
    from napari_gemscape2.widgets.check_dialog import CheckDialog
    from napari_gemscape2.widgets.experiment_list import _stale_analyses

    sound = _copy(analyzed, tmp_path, "sound")
    redone = _copy(analyzed, tmp_path, "redone")
    points, _tracks, manifest, _l, _r = load_result(redone)
    write_detection_result(redone, points, manifest)
    shutil.copytree(redone, tmp_path / "results" / "cell body" / "redone")
    dialog = CheckDialog(tmp_path / "results", region="cell body")
    qtbot.addWidget(dialog)

    def tops():
        return [dialog.tree.topLevelItem(i) for i in range(dialog.tree.topLevelItemCount())]

    # Opened on one region: its movies alone, by name.
    assert dialog.region_menu.currentText() == "cell body"
    assert [(t.text(0), t.text(1)) for t in tops()] == [("redone", BROKEN)]
    assert tops()[0].child(0).text(0) == "tracks.parquet"
    assert dialog.summary.text() == "1 bundle checked, 0 sound, 1 broken"
    assert dialog.report_text().startswith("region 'cell body'\ncell body/redone\n  [broken] tracks.parquet:")
    # All of them: each under its region's folder.
    dialog.region_menu.setCurrentText("All regions")
    assert [t.text(0) for t in tops()] == ["cell body/redone", "redone"]
    assert dialog.summary.text() == "3 bundles checked, 1 sound, 2 broken"
    dialog.region_menu.setCurrentIndex(dialog.region_menu.count() - 1)  # the movies' own folders
    assert [t.text(0) for t in tops()] == ["redone"] and "2 bundles checked" in dialog.summary.text()
    shutil.rmtree(tmp_path / "results" / "cell body")
    dialog.region_menu.setCurrentText("cell body")
    dialog._recheck()
    assert tops() == [] and "0 bundles checked" in dialog.summary.text()

    assert _stale_analyses([(None, sound, 10, 5)]) == ""
    assert "no longer matches" in _stale_analyses([(None, redone, 10, None)])
    # One save, several regions' bundles (results/<region>/<movie>/): the stale ones named by region.
    a, b = tmp_path / "results" / "region a" / "m", tmp_path / "results" / "region b" / "m"
    shutil.copytree(sound, a)
    shutil.copytree(redone, b)
    note = _stale_analyses([("region a", a, 1, 1), ("region b", b, 1, None)])
    assert "'region b'" in note and "'region a'" not in note


def test_a_bundle_whose_movie_was_renamed_is_found_and_named_a_copy(analyzed, tmp_path):
    """The worm4 "tpen" bundle: analyzed, then its movie renamed "tden" and analyzed again under that name."""
    from napari_gemscape2.bundle_check import movie_names, orphans

    region = "anterior proximal primary dendrite"
    new = _copy(analyzed, tmp_path, f"{region}/x_worm4_anteriorproximal_tden_vup_")
    old = tmp_path / "results" / region / "x_worm4_anteriorproximal_tpen_vup_"
    shutil.copytree(new, old)  # no movie of this name
    assert orphans(tmp_path / "results") == [old]
    problems = check_bundle(old, movie_names(tmp_path))
    assert [p.level for p in problems] == [ORPHAN]
    assert "looks like x_worm4_anteriorproximal_tden_vup_'s results" in problems[0].message
    assert "delete this folder" in problems[0].message
    assert check_bundle(new, movie_names(tmp_path)) == []
    report = check_folder(tmp_path / "results")
    assert counts(report)[ORPHAN] == 1 and counts(report)["fine"] == 1
    result = CliRunner().invoke(app, ["check", str(tmp_path), "--region", region])
    assert result.exit_code == 1 and "[no movie]" in result.output
