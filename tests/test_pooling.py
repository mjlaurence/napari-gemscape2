"""`gemscape2 pool`: saved analyses of several bundles pooled by sample, nothing refitted."""

import numpy as np
import polars as pl
import pytest
from typer.testing import CliRunner

from napari_gemscape2.cli import app
from napari_gemscape2.diffusion_batch import DiffusionSettings, analyze_bundle
from napari_gemscape2.results import build_manifest, write_result

PX, DT = 0.1, 0.03


def _bundle(root, name, D, seed, n_tracks=50, n=12):
    rng = np.random.default_rng(seed)
    rows = []
    for t in range(n_tracks):
        pos = np.cumsum(rng.normal(size=(n, 2)) * np.sqrt(2 * D * DT) / PX, axis=0) + rng.uniform(0, 100, 2)
        pos += rng.normal(size=(n, 2)) * 0.1
        rows += [
            dict(track_id=t, frame=f, x=pos[f, 0], y=pos[f, 1], se_x=0.1, se_y=0.1, flux=1000.0 + t, bg=10.0,
                 fit_sigma=1.3, loc_id=t * n + f)
            for f in range(n)
        ]
    tracks = pl.DataFrame(rows)
    manifest = build_manifest(
        result_id=name, source_image_path=root / "x.tif",
        params=dict(pixel_size_um=PX, dt_s=DT, exposure_s=0.01, n_points=tracks.height, n_tracks=n_tracks),
    )
    write_result(root / "results" / name, tracks, tracks, manifest)
    return root / "results" / name


@pytest.fixture(scope="module")
def project(tmp_path_factory):
    root = tmp_path_factory.mktemp("pool")
    for name, D, seed in (("wt_1", 0.05, 1), ("wt_2", 0.05, 2), ("mut_1", 0.5, 3)):
        analyze_bundle(_bundle(root, name, D, seed), DiffusionSettings())
    return root


def _config(root, pool=""):
    path = root / "cfg.toml"
    path.write_text(
        'results_root = "results"\n' + pool +
        '[[inputs]]\npath = "wt_1.tif"\nsample = "wt"\n'
        '[[inputs]]\npath = "wt_2.tif"\nsample = "wt"\n'
        '[[inputs]]\npath = "mut_1.tif"\nsample = "mut"\n',
        encoding="utf-8",
    )
    return path


def test_each_sample_is_one_population_of_all_its_movies(project):
    result = CliRunner().invoke(app, ["pool", str(_config(project))])
    assert result.exit_code == 0, result.output
    out = project / "results" / "pooled"
    pops = pl.read_csv(out / "pooled_populations_D.csv")
    samples = pops.filter(pl.col("by") == "sample")
    assert dict(zip(samples["group"], samples["n_tracks"])) == {"wt": 100, "mut": 50}
    # The bundles hold instantaneous positions but declare a 10 ms exposure, which the posterior models as
    # blur: it reads D * dt / (dt - exposure / 3).
    blur = DT / (DT - 0.01 / 3)
    for name, D in (("wt", 0.05 * blur), ("mut", 0.5 * blur)):
        row = samples.filter(pl.col("group") == name).row(0, named=True)
        assert row["lognormal_D_median_low_um2_s"] < D < row["lognormal_D_median_high_um2_s"]
        assert row["lognormal_sigma_ln_D_high"] < 0.5  # one D per sample: sigma near 0
    # A sample has several movies, so each movie is also read on its own, with its sample named.
    movies = pops.filter(pl.col("by") == "replicate")
    assert dict(zip(movies["group"], movies["sample"])) == {"wt_1": "wt", "wt_2": "wt", "mut_1": "mut"}
    draws = pl.read_csv(out / "pooled_lognormal_draws_D.csv")
    assert draws.columns == ["by", "group", "draw", "mu_ln_D", "sigma_ln_D"]
    assert set(draws["group"]) == {"wt", "mut", "wt_1", "wt_2", "mut_1"}
    assert not (out / "pooled_distances_D.csv").exists()  # comparing samples is left outside the GUI
    assert not (out / "pooled_ensemble_msd.csv").exists()


def test_ensemble_msd_needs_an_explicit_window(project):
    result = CliRunner().invoke(app, ["pool", str(_config(project, "[pool]\nensemble_msd = true\n"))])
    assert result.exit_code != 0
    assert "ensemble_n_points" in result.output


def test_ensemble_msd_recovers_D(project):
    pool = "[pool]\nensemble_msd = true\nensemble_max_lag = 6\nensemble_n_points = 4\nn_boot = 20\n"
    result = CliRunner().invoke(app, ["pool", str(_config(project, pool))])
    assert result.exit_code == 0, result.output
    fits = pl.read_csv(project / "results" / "pooled" / "pooled_ensemble_msd_fits.csv")
    D = dict(zip(*fits.filter(pl.col("model") == "brownian").select("group", "D_um2_s")))
    assert D["wt"] == pytest.approx(0.05, rel=0.2)
    assert D["mut"] == pytest.approx(0.5, rel=0.2)
    # alpha is fitted over the whole curve unless told otherwise.
    power = fits.filter(pl.col("model") == "power_law")
    assert set(power["n_points"]) == {6}
    assert power["alpha"].to_list() == pytest.approx([1.0, 1.0], abs=0.2)


def test_a_bundle_without_an_analysis_stops_the_pooling(project, tmp_path):
    _bundle(tmp_path, "wt_1", 0.05, 1)  # saved tracks, never analyzed
    path = tmp_path / "cfg.toml"
    path.write_text('results_root = "results"\n[[inputs]]\npath = "wt_1.tif"\n', encoding="utf-8")
    result = CliRunner().invoke(app, ["pool", str(path)])
    assert result.exit_code == 1
    assert "gemscape2 diffusion" in result.output


def test_the_distributions_are_the_log_normal_and_the_deconvolution_with_bands(project):
    result = CliRunner().invoke(app, ["pool", str(_config(project))])
    assert result.exit_code == 0, result.output
    pops = pl.read_csv(project / "results" / "pooled" / "pooled_distributions_D.csv")
    for (_by, _group), rows in pops.group_by("by", "group", maintain_order=True):
        for column in ("lognormal", "deconvolved"):
            assert rows[column].sum() == pytest.approx(1.0)
            assert np.all(rows[f"{column}_low"].to_numpy() <= rows[f"{column}_high"].to_numpy() + 1e-12)


def test_a_config_written_for_a_pooling_reruns_it(project):
    from napari_gemscape2.pooling import PoolSettings, guess_sample, write_pool_config

    names = ("wt_1", "wt_2", "mut_1")
    assert [guess_sample(n) for n in names] == ["wt", "wt", "mut"]
    assert guess_sample("2024") == "2024"
    settings = PoolSettings(
        ensemble_msd=True, ensemble_max_lag=6, ensemble_n_points=3, ensemble_alpha_points=5, n_boot=10
    )
    path = project / "pool.toml"
    write_pool_config(
        path,
        results_root=project / "results",
        inputs=[(project / f"{n}.tif", n, guess_sample(n)) for n in names],
        settings=settings,
        output=project / "results" / "written",
    )
    result = CliRunner().invoke(app, ["pool", str(path)])
    assert result.exit_code == 0, result.output
    out = project / "results" / "written"
    summary = __import__("json").loads((out / "pooled_summary.json").read_text(encoding="utf-8"))
    assert summary["samples"] == {"wt": ["wt_1", "wt_2"], "mut": ["mut_1"]}
    assert summary["ensemble_msd"]["ensemble_n_points"] == 3
    assert summary["ensemble_msd"]["ensemble_alpha_points"] == 5
    with pytest.raises(ValueError, match="ensemble_alpha_points"):
        PoolSettings(ensemble_msd=True, ensemble_max_lag=6, ensemble_n_points=3, ensemble_alpha_points=7)
    assert (out / "pooled_ensemble_msd_fits.csv").exists()


def test_a_batch_runs_the_msd_fits_alongside_and_they_reopen(project):
    from napari_gemscape2.diffusion import MSDWindow, restore_analysis, tracks_to_diffusionkit_df
    from napari_gemscape2.diffusion_batch import bundle_track_table
    from napari_gemscape2.results import load_diffusion_results, load_result

    bundle = project / "results" / "wt_1"
    tables = load_diffusion_results(bundle)
    assert MSDWindow.from_settings(tables["summary"]["msd"]) == MSDWindow()
    assert tables["tracks_summary"]["D_msd_um2_s"].drop_nulls().len() == 50
    _points, tracks_df, _manifest, _labels, regions = load_result(bundle)
    tracks = tracks_to_diffusionkit_df(bundle_track_table(tracks_df, PX, DT, regions), PX, DT)
    saved = restore_analysis(tracks, **tables)
    assert set(saved.msd.columns) == {"track_id", "D_msd_um2_s", "K_msd_um2_s_alpha", "alpha_msd"}


def test_a_replicate_guessed_from_the_name_joins_the_two_planes_of_a_field():
    from napari_gemscape2.pooling import guess_replicate

    field = "20260320_PVDGEMs_WT_day1_worm2_posteriorproximal"
    assert guess_replicate(f"{field}_pden_vup_") == field
    assert guess_replicate(f"{field}_tden_vup_") == field
    assert guess_replicate(f"{field}_pandtden_vup__0001") == field
    assert guess_replicate("20260320_PVDGEMs_WT_day1_worm3_posteriorproximal_pden_vup_") != field
    assert guess_replicate("wt_1__0002") == "wt_1"


def test_movies_of_one_replicate_are_merged_not_counted_twice(project):
    path = project / "replicates.toml"
    path.write_text(
        'results_root = "results"\n[pool]\noutput = "results/replicates"\n'
        '[[inputs]]\npath = "wt_1.tif"\nsample = "wt"\nreplicate = "worm1"\n'
        '[[inputs]]\npath = "wt_2.tif"\nsample = "wt"\nreplicate = "worm1"\n'
        '[[inputs]]\npath = "mut_1.tif"\nsample = "wt"\n',
        encoding="utf-8",
    )
    result = CliRunner().invoke(app, ["pool", str(path)])
    assert result.exit_code == 0, result.output
    assert "2 replicates, 3 bundles" in result.output
    out = project / "results" / "replicates"
    pops = pl.read_csv(out / "pooled_populations_D.csv")
    reps = pops.filter(pl.col("by") == "replicate")
    # The two movies of worm1 are one replicate of their 100 tracks; the sample is all 150.
    assert dict(zip(reps["group"], reps["n_tracks"])) == {"worm1": 100, "mut_1": 50}
    assert pops.filter(pl.col("by") == "sample")["n_tracks"].to_list() == [150]
    summary = __import__("json").loads((out / "pooled_summary.json").read_text(encoding="utf-8"))
    assert summary["replicates"] == {"worm1": ["wt_1", "wt_2"], "mut_1": ["mut_1"]}

    # A replicate is one sample's.
    path.write_text(path.read_text(encoding="utf-8").replace('path = "wt_2.tif"\nsample = "wt"',
                                                             'path = "wt_2.tif"\nsample = "mut"'), encoding="utf-8")
    result = CliRunner().invoke(app, ["pool", str(path)])
    assert result.exit_code == 1 and "spans samples" in result.output


def test_the_pool_dialog_pools_one_region_by_field(qtbot, tmp_path, monkeypatch):
    pytest.importorskip("pytestqt")
    import functools

    from napari_gemscape2 import pooling

    # Fewer posterior draws: the dialog's wiring is under test here, not the populations.
    monkeypatch.setattr(pooling, "population_tables", functools.partial(pooling.population_tables, n_samples=50))
    from qtpy.QtCore import Qt

    from napari_gemscape2.widgets.pool_dialog import (
        NO_MOVIE,
        POOL_CONFIG_FILENAME,
        WHOLE_FIELD,
        PoolDialog,
        pool_inputs,
        pool_rows,
        region_names,
    )

    field = "20260320_PVDGEMs_WT_day1_worm2_posteriorproximal"
    other = "20260320_PVDGEMs_WT_day1_worm3_posteriorproximal"
    region = "posterior proximal primary dendrite"
    results = tmp_path / "results"
    movies = []
    for seed, stem in enumerate((f"{field}_pden_vup_", f"{field}_tden_vup_", f"{other}_pden_vup_")):
        bundle = _bundle(tmp_path / "work", stem, 0.05, seed)
        target = results / region / stem
        target.parent.mkdir(parents=True, exist_ok=True)
        bundle.rename(target)
        analyze_bundle(target, DiffusionSettings())
        movies.append((tmp_path / f"{stem}.nd2", results / stem, [(region, target)]))
    unanalyzed = results / "lonely"  # a movie's own (whole-field) bundle, never analyzed
    _bundle(tmp_path / "work", "lonely", 0.05, 9).rename(unanalyzed)
    movies.append((tmp_path / "lonely.nd2", unanalyzed, [("whole field", unanalyzed)]))

    # A second region of one of the movies, analyzed, and a third movie of the first region, not yet.
    second = "posterior proximal secondary dendrite"
    target = results / second / f"{other}_pden_vup_"
    target.parent.mkdir(parents=True, exist_ok=True)
    _bundle(tmp_path / "work", f"{other}_pden_vup_", 0.05, 7).rename(target)
    analyze_bundle(target, DiffusionSettings())
    movies[2][2].append((second, target))
    waiting = results / region / "20260320_PVDGEMs_WT_day1_worm4_posteriorproximal_pden_vup_"
    _bundle(tmp_path / "work", waiting.name, 0.05, 8).rename(waiting)
    movies.append((tmp_path / f"{waiting.name}.nd2", results / waiting.name, [(region, waiting)]))

    # A bundle left behind by a movie renamed since ("tpen" -> "tden"): shown apart, never pooled.
    import shutil

    renamed = results / region / f"{field}_tpen_vup_"
    shutil.copytree(results / region / f"{field}_tden_vup_", renamed)

    rows = pool_rows(movies, results, [renamed])
    assert rows[0].orphan and rows[0].region == region and rows[0].analyzed
    rows = rows[1:] + rows[:1]
    assert [r.region for r in rows] == [region, region, region, second, WHOLE_FIELD, region, region]
    assert [r.replicate for r in rows[:3]] == [field, field, other]
    assert rows[0].name == f"{region}/{field}_pden_vup_" and not rows[4].analyzed
    assert region_names(rows) == [region, second, WHOLE_FIELD]

    # It opens on the region asked for, laid out by replicate, the unanalyzed movie apart.
    dialog = PoolDialog(rows, results, region=second)
    qtbot.addWidget(dialog)
    assert dialog.current_region() == second and len(dialog.inputs()) == 1
    dialog.region.setCurrentIndex(dialog.region.findData(region))
    assert "3 of 4 movies analyzed" in dialog.region.currentText()
    tops = [dialog.tree.topLevelItem(i) for i in range(dialog.tree.topLevelItemCount())]
    assert [t.text(0) for t in tops] == [field, other, "can't pool yet (2)"]
    assert [tops[2].child(j).text(1) for j in range(2)] == [NO_MOVIE, "no saved analysis"]
    assert [tops[0].child(j).text(0) for j in range(2)] == ["pden_vup", "tden_vup"]
    assert len(dialog.inputs()) == 3 and {s for _r, s, _p in dialog.inputs()} == {region}
    assert "2 replicates from 3 movies (1 of several movies)" in dialog.summary.text()
    assert "1 movie with no saved analysis" in dialog.summary.text()
    assert "1 whose movie is gone" in dialog.summary.text()
    assert dialog.out_dir == results / "pooled" / region

    # Unticking a replicate drops its movies; fixing a movie's replicate regroups the tree.
    tops[1].setCheckState(0, Qt.CheckState.Unchecked)
    assert len(dialog.inputs()) == 2 and "1 replicate from 2 movies" in dialog.summary.text()
    tops[1].setCheckState(0, Qt.CheckState.Checked)
    tops[0].child(1).setText(1, "typo")
    qtbot.waitUntil(lambda: dialog.tree.topLevelItemCount() == 4)
    assert "3 replicates" in dialog.summary.text()
    typo = next(dialog.tree.topLevelItem(i) for i in range(4) if dialog.tree.topLevelItem(i).text(0) == "typo")
    typo.child(0).setText(1, field)
    qtbot.waitUntil(lambda: dialog.tree.topLevelItemCount() == 3)

    dialog.pool_button.click()
    # A signal wait runs Qt's own loop; polling here starves the worker of the GIL several times over.
    with qtbot.waitSignal(dialog._worker.finished, timeout=300000):
        pass
    assert "pooled 3 movies as 2 replicates" in dialog.status.text(), dialog.status.text()
    out = results / "pooled" / region
    reps = pl.read_csv(out / "pooled_populations_D.csv").filter(pl.col("by") == "replicate")
    assert dict(zip(reps["group"], reps["n_tracks"])) == {field: 100, other: 50}
    assert field in dialog.result_text.text()
    # The config it wrote re-runs the same pooling.
    assert (out / POOL_CONFIG_FILENAME).exists()
    rerun = CliRunner().invoke(app, ["pool", str(out / POOL_CONFIG_FILENAME)])  # also with 50 draws
    assert rerun.exit_code == 0, rerun.output
    assert "2 replicates, 3 bundles" in rerun.output
    assert pool_inputs  # importable for scripted use


def test_a_replicates_two_planes_may_differ_by_timestamp_jitter_not_by_setting():
    """Each movie's frame interval is the median of its own timestamps: the two planes of one field differ in
    the 5th digit (0.0100071 vs 0.0100079 s on the PVD movies) and are still one replicate."""
    from types import SimpleNamespace

    from napari_gemscape2.pooling import PooledBundle, _replicates

    def bundle(name, dt_s, exposure_s=0.01):
        analysis = SimpleNamespace(acquisition=SimpleNamespace(dt_s=dt_s, exposure_s=exposure_s))
        return PooledBundle(name, "primary", analysis, None, None, "worm1_anteriorproximal")

    pair = [bundle("pden", 0.010007080078124897), bundle("tden", 0.010007934570312349)]
    assert [b.result_id for b in _replicates(pair)["worm1_anteriorproximal"]] == ["pden", "tden"]
    with pytest.raises(ValueError, match=r"different frame intervals \(pden: 10.01 ms, tden: 20 ms\)"):
        _replicates([bundle("pden", 0.010007), bundle("tden", 0.02)])
    with pytest.raises(ValueError, match="different exposures"):
        _replicates([bundle("pden", 0.01), bundle("tden", 0.01, None)])
