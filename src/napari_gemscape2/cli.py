"""`gemscape2` CLI: headless, config-driven, unattended batch runner.

For scripted/reproducible runs outside napari. Calls the exact same
`pipeline.run_detect_track` the interactive widget uses -- see
`pipeline.py`'s module docstring.
"""

from __future__ import annotations

import tomllib
from pathlib import Path
from typing import Optional

import typer

from napari_gemscape2 import units
from napari_gemscape2.batch import detect_track_bundle, movie_mask, quoted
from napari_gemscape2.results import (
    has_mask,
    has_result,
    load_diffusion_summary,
    load_manifest,
    package_provenance,
)
from napari_gemscape2.pipeline import (
    DetectTrackParams,
    detect_track_params_from_manifest,
    parse_flag_names,
)

app = typer.Typer(no_args_is_help=True)


def _load_config(config: Path) -> tuple[dict, Path]:
    """The parsed config and the folder its relative paths are read
    against -- its own, so a config works from wherever it is run."""
    return tomllib.loads(config.read_text(encoding="utf-8")), config.resolve().parent


def _resolve(base: Path, path: str | Path) -> Path:
    path = Path(path).expanduser()
    return path if path.is_absolute() else base / path


def _template_dir(cfg: dict, base: Path) -> Optional[Path]:
    """The bundle named by `template` (its folder, or its manifest.json):
    the movie whose saved settings a batch reuses."""
    if cfg.get("template") is None:
        return None
    path = _resolve(base, cfg["template"])
    if path.name == "manifest.json":
        path = path.parent
    if not has_result(path):
        raise typer.BadParameter(f"`template`: no results bundle at {path}", param_hint="CONFIG")
    return path


def _describe_template(template: Path, inherited: dict, overrides: dict) -> None:
    typer.echo(f"settings from template {template.name}: {', '.join(sorted(inherited)) or 'none'}")
    overridden = sorted(set(overrides) & set(inherited))
    if overridden:
        typer.echo(f"  overridden in this config: {', '.join(overridden)}")


def _region_classes(cfg: dict) -> Optional[list[str]]:
    """The config's `region_classes`: the region names every movie is run
    within (and must have painted), as "Batch from this movie…" writes
    them for a template analyzed within regions. None: each movie's own
    mask, or the whole field."""
    names = cfg.get("region_classes")
    if names is None:
        return None
    if not isinstance(names, list) or not all(isinstance(name, str) for name in names):
        raise typer.BadParameter("`region_classes` must be a list of region names", param_hint="CONFIG")
    return names or None


def _mask_root(cfg: dict, base: Path, results_root: Path) -> Path:
    """The results folder the movies' painted masks are read from
    (`<mask_root>/<result_id>/`): `results_root` unless the config names
    another -- a batch within one region writes to that region's own
    folder, and the masks stay where the widget saved them."""
    return _resolve(base, cfg["mask_root"]) if cfg.get("mask_root") is not None else results_root


def _result_dir(entry: dict, results_root: Path) -> Path:
    return results_root / entry.get("result_id", Path(entry["path"]).stem)


@app.command("detect-track")
def detect_track(
    config: Path = typer.Argument(..., help="TOML config listing input images + params"),
) -> None:
    """Run detect+track over every image listed in CONFIG.

    Config format (relative paths are read from CONFIG's own folder):
        results_root = "results"
        # Optional: reuse the settings a movie was saved with in the
        # napari widget (its manifest.json) -- sigma, detector, camera,
        # linking, point/track filters. Keys under [params] override it.
        template = "results/beads_dense"
        # Optional: run every movie within its regions of these names
        # only. A movie whose saved mask has none is skipped (and the
        # command exits with an error once the rest are done).
        region_classes = ["cell body"]
        # Optional: the results folder the movies' masks are read from,
        # when it is not results_root ("Batch from this movie…" writes a
        # region's bundles to results/<region>/, and sets this to results).
        mask_root = "results"

        [params]
        sigma = 1.3      # PSF width, px (required unless the template has it)
        # optional: linking. The search radius (px) is read from each
        # movie unless given; switch_cost (default 2.5) trades links for
        # identity swaps -- lower links more and swaps more.
        search_radius = 20.0
        switch_cost = 2.5
        # optional: the camera; without `gain` it is estimated per movie
        camera_kwargs = { offset = 100.0, gain = 2.7 }
        exclude_flags = ["STALLED"]   # optional: spotsolve FitFlag names

        [[inputs]]
        path = "data/beads_timelapse_dense.tif"
        result_id = "beads_dense"   # optional, defaults to the stem
    """
    cfg, base = _load_config(config)
    results_root = _resolve(base, cfg.get("results_root", "results"))
    param_cfg = dict(cfg.get("params", {}))
    if isinstance(param_cfg.get("exclude_flags"), list):
        # TOML names the flags (`exclude_flags = ["EDGE", "STALLED"]`);
        # the pipeline takes spotsolve's bitmask.
        param_cfg["exclude_flags"] = parse_flag_names("|".join(param_cfg["exclude_flags"]))
    template = _template_dir(cfg, base)
    inherited: dict = {}
    if template is not None:
        inherited = detect_track_params_from_manifest(load_manifest(template))
        _describe_template(template, inherited, param_cfg)
    param_cfg = {**inherited, **param_cfg}
    if param_cfg.get("sigma") is None:
        raise typer.BadParameter(
            "[params] needs `sigma` (PSF width, px). Detect a few frames in the napari "
            "widget and read it off the fit_sigma histogram.",
            param_hint="CONFIG",
        )
    params = DetectTrackParams(**param_cfg)

    import spotsolve
    import napari_gemscape2

    packages = package_provenance(spotsolve, napari_gemscape2)
    region_classes = _region_classes(cfg)
    mask_root = _mask_root(cfg, base, results_root)
    if region_classes:
        typer.echo(f"within the regions named {quoted(region_classes)} only")

    failed = 0
    for entry in cfg["inputs"]:
        image_path = _resolve(base, entry["path"])
        result_id = entry.get("result_id", image_path.stem)

        typer.echo(f"[{result_id}] {image_path}")
        result_dir = results_root / result_id
        mask_dir = mask_root / result_id
        if region_classes:
            try:
                movie_mask(mask_dir, region_classes)
            except ValueError as exc:
                typer.echo(f"  ! skipped: {exc}")
                failed += 1
                continue
        elif has_mask(mask_dir):
            typer.echo("  restricted to its saved regions mask")
        manifest_extra = detect_track_bundle(
            image_path,
            result_dir,
            params,
            packages=packages,
            pixel_size_um=entry.get("pixel_size_um"),
            dt_s=entry.get("dt_s"),
            exposure_s=entry.get("exposure_s"),
            region_classes=region_classes,
            mask_dir=mask_dir,
        )
        # The two numbers every physical column in this bundle was
        # computed with, and where they came from -- the headless
        # counterpart of the metadata line the napari widget shows (see
        # `widgets/params_panel.PipelineParamsWidget.set_image_metadata`).
        # An unattended run is exactly where a wrong pixel size goes
        # unnoticed, so it goes in the log next to the counts.
        typer.echo(
            f"  {units.fmt(manifest_extra['pixel_size_um'], 'pixel_size_um')} "
            f"({manifest_extra.get('pixel_size_um_source')}) · "
            f"{units.fmt(manifest_extra['dt_s'], 'dt_s')} "
            f"({manifest_extra.get('dt_s_source')}) · "
            f"exposure {units.fmt(manifest_extra.get('exposure_s'), 'exposure_s')} "
            f"({manifest_extra.get('exposure_s_source')})"
        )
        for note in manifest_extra.get("metadata_notes") or ():
            typer.echo(f"  ! {note}")
        typer.echo(
            f"  -> {result_dir}  "
            f"({manifest_extra['n_points']} points, {manifest_extra['n_tracks']} tracks)"
        )
    if failed:
        raise typer.Exit(code=1)


@app.command("diffusion")
def diffusion(
    config: Path = typer.Argument(..., help="The same TOML config detect-track ran"),
) -> None:
    """Diffusion analysis of every bundle CONFIG's detect-track wrote --
    the "Diffusion analysis" widget's Run + Save analysis, headless.

    Reads `<results_root>/<result_id>/` for each [[inputs]] entry and
    writes the widget's files there (tracks_summary.csv, populations.csv,
    distributions_D.csv, loglik_D.parquet, diffusion_summary.json; with
    alpha_D_tau_ref_s distributions_alpha.csv and the α · D likelihoods;
    with spatial classes their files), so the result reopens
    in the widget as if saved from it.

    Settings come from the template bundle's diffusion_summary.json when
    `template` is set and it has one, overridden by [diffusion]:
        [diffusion]
        min_frames = 3          # shortest track fitted
        # the posterior grid (diffusionkit's GridPostOptions); D's range is
        # the flat prior's support. Any key left out keeps the template's,
        # else diffusionkit's default (shown).
        grid = { D_min_um2_s = 1e-5, D_max_um2_s = 10.0, n_D = 601 }
        # The per-track MSD fits (always run, a comparison with the exposure
        # treated as 0): D over the first msd_max_lag lags, alpha (log-log)
        # over the first msd_alpha_max_lag (each >= 3).
        msd_max_lag = 3
        msd_alpha_max_lag = 10
        # or shares of each track's longest lag (replace both lag counts):
        # msd_lag_fraction = 0.3
        # msd_alpha_lag_fraction = 0.5
        # Also run the alpha-D (fBm) fits, D_ref at this lag (s); a
        # template saved with them sets it. D_ref is not a Brownian D.
        alpha_D_tau_ref_s = 0.1
        # their grids; any key left out keeps the default (shown): alpha
        # points per track, then the population's cells -- alpha rows per
        # cell, D cell width in decades, likelihood points per D cell.
        alpha_D_grid = { n_alpha = 99, alpha_group = 3, d_log10_D = 0.05, cell_points = 4 }
        # Also find spatial classes of D among the tracks that pass (a
        # template saved with them sets it): classes numbered by increasing
        # D, a test for a spatial pattern against shuffled positions, and
        # the spatial_* columns in tracks_summary.csv. The number of classes
        # is the template's when it was set there, else each movie's
        # suggested one; set it here (0: each movie's suggested one).
        spatial = true
        spatial_n_classes = 2
        spatial_shuffles = 99
        exposure_s = 0.01       # optional: overrides each bundle's recorded one
        min_track_length = 1    # which tracks pass (passes_filters, ensemble)
        filters = { D_info_bits = [1.0, inf], flux_mean = [800.0, inf] }
    A top-level `region_classes = ["cell body"]` (see detect-track) analyzes
    only the tracks within regions of those names, and skips a bundle
    whose tracks have none.
    The ensemble's deconvolution has no settings: its smoothness is chosen
    by the data (diffusionkit's `gridpost.deconvolve`).
    An [[inputs]] entry's own `exposure_s` wins over both.
    """
    from napari_gemscape2.diffusion_batch import DiffusionSettings, analyze_bundle, settings_from_summary

    cfg, base = _load_config(config)
    results_root = _resolve(base, cfg.get("results_root", "results"))
    diff_cfg = dict(cfg.get("diffusion", {}))
    unknown = set(diff_cfg) - DiffusionSettings.names()
    if unknown:
        raise typer.BadParameter(
            f"[diffusion] has unknown keys: {', '.join(sorted(unknown))}", param_hint="CONFIG"
        )
    template = _template_dir(cfg, base)
    inherited: dict = {}
    if template is not None:
        saved = load_diffusion_summary(template)
        if saved is None:
            typer.echo(f"template {template.name} has no saved diffusion analysis -- using [diffusion] and defaults")
        else:
            inherited = settings_from_summary(saved)
            _describe_template(template, inherited, diff_cfg)
    settings_cfg = {**inherited, **diff_cfg}
    # The config's own `region_classes` (above [diffusion]) is the one detect-track ran with.
    if "region_classes" not in diff_cfg:
        settings_cfg["region_classes"] = _region_classes(cfg)
    if {"msd_max_lag", "msd_alpha_max_lag"} & set(diff_cfg) and "msd_lag_fraction" not in diff_cfg:
        # Lags asked for here replace shares the template was saved with.
        settings_cfg.pop("msd_lag_fraction", None)
        settings_cfg.pop("msd_alpha_lag_fraction", None)
    for key in ("grid", "alpha_D_grid"):  # key by key over the template's
        if isinstance(diff_cfg.get(key), dict):
            settings_cfg[key] = {**inherited.get(key, {}), **diff_cfg[key]}
    try:
        DiffusionSettings(**{k: v for k, v in settings_cfg.items() if k != "filters"}).options()
    except (TypeError, ValueError) as exc:
        raise typer.BadParameter(f"[diffusion] {exc}", param_hint="CONFIG") from exc
    if settings_cfg.get("filters"):
        settings_cfg["filters"] = {col: tuple(bounds) for col, bounds in settings_cfg["filters"].items()}

    failed = 0
    for entry in cfg["inputs"]:
        result_dir = _result_dir(entry, results_root)
        typer.echo(f"[{result_dir.name}] {result_dir}")
        if not has_result(result_dir):
            typer.echo("  ! no results bundle here -- run detect-track first")
            failed += 1
            continue
        entry_cfg = dict(settings_cfg)
        if entry.get("exposure_s") is not None:
            entry_cfg["exposure_s"] = entry["exposure_s"]
        settings = DiffusionSettings(**entry_cfg)
        try:
            report = analyze_bundle(result_dir, settings)
        except ValueError as exc:
            typer.echo(f"  ! skipped: {exc}")
            failed += 1
            continue
        if not report.units_known:
            typer.echo("  ! the bundle records no pixel size / frame interval: every µm and s is px and frames")
        typer.echo(
            f"  {units.fmt(report.pixel_size_um, 'pixel_size_um')} · {units.fmt(report.dt_s, 'dt_s')} · "
            f"exposure {units.fmt(report.exposure_s, 'exposure_s')}"
        )
        typer.echo(
            f"  -> {report.n_fitted} of {report.n_tracks} tracks fitted, "
            f"{report.n_passing} pass the filters"
        )
    if failed:
        raise typer.Exit(code=1)


@app.command("pool")
def pool(
    config: Path = typer.Argument(..., help="The same TOML config diffusion ran"),
) -> None:
    """Pool the saved diffusion analyses of CONFIG's bundles by sample: each sample's movies in one D
    population (log-normal, deconvolved, shared D; per replicate too where a sample has several), and
    optionally the ensemble-averaged MSD. Samples are not compared here: the written (mu, sigma) draws
    are for that, outside.

    Nothing is refitted: each bundle's saved posteriors (`gemscape2 diffusion` first) and the filters it
    was saved with are read back, and only tracks that passed them are pooled. Writes
    pooled_distributions_D.csv, pooled_populations_D.csv, pooled_lognormal_draws_D.csv,
    pooled_summary.json (and the ensemble MSD tables)
    to `<results_root>/pooled/`, or to `[pool] output`. Bundles are grouped by their `sample`:
        [[inputs]]
        path = "data/wt_1.tif"
        sample = "wt"           # replicates share it; default: the bundle's own name
        replicate = "worm2_pp"  # optional: movies sharing it are merged into one replicate (two focal planes
                                # of one worm's field), not counted as two; default: the bundle is its own
        # result_id = "<region>/<movie>" reads a bundle saved within a region (results/<region>/<movie>/)
        spatial_class = 1       # optional: only this saved spatial class's tracks (by their neighbours'
                                # class). Classes are numbered per movie: match them across movies yourself,
                                # and list a movie once per class to pool its classes into different samples.

        [pool]
        output = "pooled"       # a folder under the config's folder (default: results_root/pooled)
        n_boot = 200            # ensemble MSD: bootstrap resamples of tracks
        # Ensemble-averaged MSD, off by default. Its windows are explicit: each track's MSD is computed
        # to ensemble_max_lag; the linear fit (D) uses the averaged curve's first ensemble_n_points lags,
        # the log-log fit (alpha) its first ensemble_alpha_points (default: all ensemble_max_lag).
        ensemble_msd = true
        ensemble_max_lag = 10
        ensemble_n_points = 3
        ensemble_alpha_points = 10
        ensemble_offset = "provided"   # or "fit": the intercept of the linear fit (no SDs used)
    A bundle without a saved or current analysis stops the pooling: a missing replicate would bias it.
    """
    from napari_gemscape2.pooling import PoolSettings, load_pooled_bundle, n_pooled, run_pooling, write_pool

    cfg, base = _load_config(config)
    results_root = _resolve(base, cfg.get("results_root", "results"))
    pool_cfg = dict(cfg.get("pool", {}))
    output = pool_cfg.pop("output", None)
    unknown = set(pool_cfg) - PoolSettings.names()
    if unknown:
        raise typer.BadParameter(f"[pool] has unknown keys: {', '.join(sorted(unknown))}", param_hint="CONFIG")
    try:
        settings = PoolSettings(**pool_cfg)
    except (TypeError, ValueError) as exc:
        raise typer.BadParameter(f"[pool] {exc}", param_hint="CONFIG") from exc
    out_dir = _resolve(base, output) if output else results_root / "pooled"

    bundles, problems = [], []
    for entry in cfg["inputs"]:
        result_dir = _result_dir(entry, results_root)
        try:
            bundles.append(load_pooled_bundle(result_dir, entry.get("sample"), entry.get("spatial_class"),
                                              entry.get("replicate"), entry.get("result_id")))
        except (ValueError, OSError) as exc:
            problems.append(f"[{result_dir.name}] {exc}")
    if problems:
        for line in problems:
            typer.echo(f"  ! {line}")
        raise typer.Exit(code=1)
    for b in bundles:
        typer.echo(f"[{b.result_id}] sample {b.sample}: {n_pooled(b)} fitted tracks pooled")

    try:
        result = run_pooling(bundles, settings)
    except ValueError as exc:
        typer.echo(f"  ! {exc}")
        raise typer.Exit(code=1) from exc
    write_pool(out_dir, result)
    typer.echo(f"  -> {out_dir}  ({len(result.summary['samples'])} samples, "
               f"{len(result.summary['replicates'])} replicates, {len(bundles)} bundles)")


@app.command("check")
def check(
    folder: Path = typer.Argument(..., help="A folder of movies, a results folder, or one bundle"),
    region: Optional[str] = typer.Option(
        None, "--region", help='One region\'s bundles only (its results folder\'s name, e.g. "cell body")'
    ),
    all_bundles: bool = typer.Option(False, "--all", help="List sound bundles too"),
) -> None:
    """Read back every results bundle under FOLDER (or one region's) and report the broken and out-of-date
    ones, and those whose movie is gone (see `bundle_check`). Writes nothing. Exits 1 when any bundle is broken
    or has no movie."""
    from napari_gemscape2 import bundle_check

    folder = folder.expanduser()
    if not folder.is_dir():
        raise typer.BadParameter(f"no folder at {folder}", param_hint="FOLDER")
    root = bundle_check.results_root(folder)
    if region is not None:
        known = bundle_check.regions(root)
        if region not in known:
            raise typer.BadParameter(
                f"no region {region!r} under {root}; there are: {', '.join(repr(r) for r in known) or 'none'}",
                param_hint="--region",
            )
        typer.echo(f"region {region!r}")
    report = bundle_check.check_folder(root, region=region)
    if not report:
        typer.echo(f"no results bundles under {folder}")
        return
    folder = root
    for line in bundle_check.report_lines(report, folder):
        typer.echo(line)
    if all_bundles:
        for bundle in sorted(b for b, problems in report.items() if not problems):
            typer.echo(f"{bundle.relative_to(folder).as_posix() or '.'}  [sound]")
    typer.echo(bundle_check.summary_line(report))
    n = bundle_check.counts(report)
    if n[bundle_check.BROKEN] or n[bundle_check.ORPHAN]:
        raise typer.Exit(code=1)


@app.command("view")
def view(result_dir: Path) -> None:
    """Launch napari and load ONE results bundle's layers."""
    from napari_gemscape2.viewer import launch_viewer

    launch_viewer(result_dir)


@app.command("project-init")
def project_init(
    bundle: Path = typer.Argument(..., help="An analyzed results bundle whose settings every run of the project gets"),
    folder: Path = typer.Option(
        None, "--folder", help="The project's folder (default: the data folder the bundle's results are in)"
    ),
    two_d: list[str] = typer.Option(
        [], "--two-d", help='Of a 1D project: a region always run in 2D (repeat for several, e.g. "cell body")'
    ),
    force: bool = typer.Option(False, "--force", help="Replace a project file already there"),
) -> None:
    """Write the project settings file (gemscape2_project.toml) from one analyzed bundle: its detect+track
    settings and its saved diffusion analysis's, for every movie and region of the project (see `project`)."""
    from napari_gemscape2.project import PROJECT_FILENAME, project_from_bundle, write_project

    bundle = bundle.parent if bundle.name == "manifest.json" else bundle
    if not has_result(bundle):
        raise typer.BadParameter(f"no results bundle at {bundle}", param_hint="BUNDLE")
    if folder is None:
        # <data>/results/<movie>/ or <data>/results/<region>/<movie>/
        folder = next((p.parent for p in bundle.resolve().parents if p.name == "results"), bundle.parent)
    target = folder / PROJECT_FILENAME
    if target.exists() and not force:
        typer.echo(f"  ! {target} exists already -- edit it, or pass --force to replace it")
        raise typer.Exit(code=1)
    try:
        detect, diffusion = project_from_bundle(bundle)
    except ValueError as exc:
        raise typer.BadParameter(str(exc), param_hint="BUNDLE") from exc
    write_project(target, detect, diffusion, source=bundle.as_posix(), two_d_regions=two_d)
    typer.echo(f"wrote {target}")


@app.command("update")
def update(
    folder: Path = typer.Argument(..., help="The project's folder, or a folder of movies inside it"),
    dry_run: bool = typer.Option(False, "--dry-run", help="Say what would run, and why; run nothing"),
    show_current: bool = typer.Option(False, "--all", help="List the runs that are up to date too"),
) -> None:
    """Bring every movie under FOLDER up to date with its project's settings (gemscape2_project.toml, here or
    in a folder above): each region painted in each movie's mask is tracked if its tracks are missing or were
    made otherwise, and analyzed if its analysis is missing or not of those tracks and settings. What is
    already current is left alone, and nothing is removed before its replacement is written. Exits 1 when any
    run is blocked or fails."""
    from napari_gemscape2.project import PROJECT_FILENAME, find_project, load_project
    from napari_gemscape2.update import BLOCKED, plan_update, run_update

    path = find_project(folder)
    if path is None:
        typer.echo(f"  ! no {PROJECT_FILENAME} in {folder} or above it: write one with `gemscape2 project-init "
                   "<an analyzed bundle>`")
        raise typer.Exit(code=1)
    try:
        settings = load_project(path)
    except ValueError as exc:
        typer.echo(f"  ! {exc}")
        raise typer.Exit(code=1) from exc
    typer.echo(f"project settings: {path}")
    plan = plan_update(settings, folder)
    typer.echo(plan.report(current=show_current))
    blocked = bool(plan.by_action(BLOCKED))
    if dry_run or not plan.to_run:
        if blocked:
            raise typer.Exit(code=1)
        return

    def on_item(index: int, total: int, item) -> None:
        typer.echo(f"[{index + 1}/{total}] {item.action} {item.label}")

    def on_done(item, ok: bool, message: str) -> None:
        typer.echo(f"  {'' if ok else '! '}{message}")

    n_ok, n_failed = run_update(plan, on_item=on_item, on_done=on_done)
    typer.echo(f"done: {n_ok} runs brought up to date" + (f", {n_failed} failed" if n_failed else ""))
    if n_failed or blocked:
        raise typer.Exit(code=1)


def main() -> None:
    app()


if __name__ == "__main__":
    main()
