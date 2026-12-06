"""GUI-free pooling of saved diffusion analyses across bundles (movies): what `gemscape2 pool` and the
experiment list's "Pool analyses…" do, through `run_pooling` and `write_pool`.

Each bundle that `gemscape2 diffusion` (or the widget's Save analysis) wrote holds its tracks' posteriors
over D (`loglik_D.parquet`) and which tracks passed the filters. Pooling reads those back -- nothing is
refitted -- and hands them to diffusionkit's batch layer:

- the D population of each sample (the bundles that are replicates of each other): the tracks of all its
  movies in one fit, their log-likelihoods added -- the ensemble a sample makes when each movie has only a
  few tracks (small cells). Each is read three ways, as in a single movie's Ensemble: the log-normal
  (`gridpost.lognormal_tracks`: median D, spread, mean D), the deconvolved distribution as the check on its
  shape, and the shared D. One fit per sample assumes its movies share one population, so where a sample has
  several, each movie is also read on its own, to see whether they do;
- optionally the ensemble-averaged MSD (`classic.ensemble_msd`) of each sample, recomputed from the tracks,
  with D and alpha each fitted over an explicit number of lags.

A *replicate* is what the movies of a sample are independent copies of -- the worm, or the worm and the field
on it. By default each bundle is its own replicate; bundles given one `replicate` name are merged into it
before anything is fitted, so two movies of one field (two focal planes of one worm's dendrites, say) are read
as one replicate, not as two worms. `guess_replicate` proposes it from a file name. Bundles of one replicate
must belong to one sample and share a frame interval and exposure.

Only tracks that passed the filters when each bundle was saved enter either. The likelihoods must share one D
grid. An input can also be one spatial class of a movie (`spatial_class`): the tracks its neighbours put in that
class (`spatial_class_neighbours` in the saved table), so a class matched by the user across movies is pooled as a
sample. Classes are numbered per movie, so which numbers match is the user's call. Comparing samples is left to analysis outside the GUI: the per-sample and per-movie draws of the
log-normal's (mu, sigma) are written for it, per replicate as well where a sample has several, and the
replicate -- not the track, and not a movie of a replicate that has several -- is the unit such a comparison
must treat as independent. The ensemble MSD runs with the exposure treated as 0, as the widget's MSD comparison does: the MSD
estimators have no blur model, so it is labelled as that wherever it shows.
"""

from __future__ import annotations

import json
import re
import warnings
from dataclasses import dataclass, fields
from pathlib import Path
from typing import Callable, Optional

import numpy as np
import polars as pl
from diffusionkit import Acquisition, Experiment
from diffusionkit.classic import EnsembleMSD
from diffusionkit.gridpost import GridLikelihoods, GridPosteriorAnalysis, GridPostBatch
from diffusionkit.gridpost.workflow import FIT_SCHEMA as DK_FIT_SCHEMA

from napari_gemscape2.batch import _relative
from napari_gemscape2.path1d import is_1d_table
from napari_gemscape2.diffusion import (
    ENSEMBLE_MSD_BOOT,
    ENSEMBLE_MSD_OFFSETS,
    PosteriorAnalysis,
    ensemble_msd_blur_free,
    ensemble_msd_fits,
    grid_record,
    lognormal_summary_of,
    fitted_tracks_match,
    restore_analysis,
    saved_layouts,
    tracks_to_diffusionkit_df,
)
from napari_gemscape2.diffusion_batch import bundle_track_table
from napari_gemscape2.results import (
    load_diffusion_results,
    load_diffusion_summary,
    load_result,
    load_tracks_summary,
    package_provenance,
    write_pooled_results,
    write_text,
)
from napari_gemscape2.viewer import layer_units_metadata

OFFSETS = ENSEMBLE_MSD_OFFSETS
# Posterior draws of each pooled population: its bands and the written (mu, sigma) draws.
POPULATION_DRAWS = 1000


@dataclass(frozen=True)
class PooledBundle:
    """One bundle's saved analysis, restored, and the tracks it was run on."""

    result_id: str
    sample: str
    analysis: PosteriorAnalysis
    passing_ids: Optional[set]  # None: every track passed
    tracks: pl.DataFrame  # `tracks_to_diffusionkit_df`'s table
    replicate: Optional[str] = None  # bundles sharing it are one replicate; None: the bundle is its own

    @property
    def replicate_name(self) -> str:
        return self.replicate or self.result_id


@dataclass(frozen=True)
class PoolSettings:
    """`[pool]` in the config. The ensemble MSD is off unless asked for, and then its windows are explicit:
    `ensemble_max_lag` is how far each track's MSD is computed, `ensemble_n_points` how many of the averaged
    curve's first lags the linear fit (D) uses -- the window changes D, so it has no default -- and
    `ensemble_alpha_points` how many the log-log fit (alpha) uses, the whole curve when left out."""

    ensemble_msd: bool = False
    ensemble_max_lag: Optional[int] = None
    ensemble_n_points: Optional[int] = None
    ensemble_alpha_points: Optional[int] = None
    ensemble_offset: str = "provided"  # where the localization offset comes from: the tracks' SDs, or the fit's intercept
    n_boot: int = ENSEMBLE_MSD_BOOT

    def __post_init__(self):
        if self.ensemble_offset not in OFFSETS:
            raise ValueError(f"ensemble_offset must be one of {OFFSETS}, got {self.ensemble_offset!r}")
        if self.ensemble_msd:
            if self.ensemble_max_lag is None or self.ensemble_n_points is None:
                raise ValueError("ensemble_msd needs ensemble_max_lag and ensemble_n_points (the fit's lag window is explicit)")
            if not 3 <= self.ensemble_n_points <= self.ensemble_max_lag:
                raise ValueError("need 3 <= ensemble_n_points <= ensemble_max_lag")
            if self.ensemble_alpha_points is None:
                # Recorded resolved, so the summary and a written config say the window used.
                object.__setattr__(self, "ensemble_alpha_points", self.ensemble_max_lag)
            if not 3 <= self.ensemble_alpha_points <= self.ensemble_max_lag:
                raise ValueError("need 3 <= ensemble_alpha_points <= ensemble_max_lag")

    @classmethod
    def names(cls) -> set[str]:
        return {f.name for f in fields(cls)}


def load_pooled_bundle(
    result_dir: str | Path, sample: Optional[str] = None, spatial_class: Optional[int] = None,
    replicate: Optional[str] = None, name: Optional[str] = None,
) -> PooledBundle:
    """Restore the saved analysis of one bundle. Raises ValueError if it has none, or it is stale (its tracks
    differ from the bundle's now); `sample` defaults to the bundle's name (with " class c" for a spatial class),
    `replicate` to the bundle itself. `name` is what the bundle is called in the pool (default its folder's name;
    a region's bundle, `results/<region>/<movie>/`, is "<region>/<movie>", its movie's other regions being
    bundles of the same folder name).

    `spatial_class` keeps only the passing tracks of that saved spatial class, by their neighbours' class; the
    bundle's name then carries the class, so two classes of one movie are two inputs."""
    result_dir = Path(result_dir)
    saved = load_diffusion_results(result_dir)
    if saved is None:
        raise ValueError("no saved diffusion analysis here -- run `gemscape2 diffusion` first")
    tracks, layouts = _bundle_tracks(result_dir)
    restored = restore_analysis(tracks, **saved, layouts=layouts)
    passes = saved["tracks_summary"].filter(pl.col("passes_filters"))["track_id"] if (
        "passes_filters" in saved["tracks_summary"].columns
    ) else None
    ids = None if passes is None else set(passes.to_list())
    name = name or result_dir.name
    if spatial_class is not None:
        table = saved["tracks_summary"]
        if "spatial_class_neighbours" not in table.columns or not saved["summary"].get("spatial"):
            raise ValueError("no spatial classes saved here -- run them (Spatial tab, or `spatial = true`) first")
        n_classes = saved["summary"]["spatial"]["n_classes"]
        if not 1 <= int(spatial_class) <= n_classes:
            raise ValueError(f"spatial_class {spatial_class} is not one of this movie's classes 1..{n_classes}")
        members = set(table.filter(pl.col("spatial_class_neighbours") == int(spatial_class))["track_id"].to_list())
        ids = members if ids is None else ids & members
        name = f"{name} class {int(spatial_class)}"
    return PooledBundle(name, sample or name, restored.analysis, ids, tracks, replicate or None)


# `analysis_problem`'s answers that `bundle_check` tells apart.
STALE_ANALYSIS = "tracks changed since its analysis was saved"
NO_TRACKS = "its tracks are gone (a \"Save detections\" since removed them): re-run Track and Save results"


def _bundle_tracks(result_dir: Path) -> tuple[pl.DataFrame, list[pl.DataFrame]]:
    """The bundle's tracks as its analysis was run on them (`tracks_to_diffusionkit_df`), and the same at
    the arc-length offsets its spline was saved at (`diffusion.saved_layouts`). ValueError (`NO_TRACKS`)
    for a bundle with none saved."""
    _points, tracks_df, manifest, _labels, regions = load_result(result_dir)
    if tracks_df.height == 0 or "track_id" not in tracks_df.columns:
        raise ValueError(NO_TRACKS)
    params = manifest.get("params", {})
    units = layer_units_metadata(params.get("pixel_size_um"), params.get("dt_s"), result_dir, params.get("exposure_s"))
    track_points = bundle_track_table(tracks_df, units["pixel_size_um"], units["dt_s"], regions)
    tracks = tracks_to_diffusionkit_df(track_points, units["pixel_size_um"], units["dt_s"])
    return tracks, saved_layouts(track_points, result_dir, units["pixel_size_um"], units["dt_s"])


def analysis_problem(result_dir: str | Path) -> str:
    """Why the bundle's saved analysis can't be pooled, or "" when it can -- the check `load_pooled_bundle`
    makes on the tracks, without restoring the posteriors: none saved, unreadable, or fitted on tracks that
    have changed since (re-tracked, re-linked or rescaled). Re-run and save the analysis to fix the last."""
    result_dir = Path(result_dir)
    summary = load_diffusion_summary(result_dir)
    if summary is None:
        return "no saved analysis"
    try:
        table = load_tracks_summary(result_dir)
        if table is None or "posterior_status" not in table.columns or "track_id" not in table.columns:
            return "its saved analysis has no per-track table"
        fit_ids = table.filter(pl.col("posterior_status").is_not_null())["track_id"].cast(pl.Int64)
        tracks, layouts = _bundle_tracks(result_dir)
    except ValueError as exc:
        if str(exc) == NO_TRACKS:
            return NO_TRACKS
        return f"its saved analysis can't be read ({exc})"
    except Exception as exc:  # whatever a damaged file raises: polars, h5py, OSError
        return f"its saved analysis can't be read ({exc})"
    if not fitted_tracks_match(tracks, fit_ids, summary.get("tracks_sha256"), layouts):
        return STALE_ANALYSIS
    return ""


def n_pooled(bundle: PooledBundle) -> int:
    """How many of the bundle's fitted tracks enter the pooling: those that passed its saved filters."""
    fitted = bundle.analysis.fitted_ids
    return len(fitted) if bundle.passing_ids is None else len(set(fitted.tolist()) & bundle.passing_ids)


def guess_sample(name: str) -> str:
    """A bundle name with a trailing replicate number taken off ("wt_2" -> "wt", "mut-03" -> "mut"); the name
    itself when nothing is left. A starting guess to edit, never applied unasked."""
    return re.sub(r"[ _.\-]*\d+$", "", name) or name


def guess_replicate(name: str) -> str:
    """The worm and field a movie was taken at, read off its name: everything up to its `worm<N>` and the
    location after it -- "20260320_PVDGEMs_WT_day1_worm2_posteriorproximal_pden_vup_" (and its "_tden_"
    twin, the other focal plane) -> "20260320_PVDGEMs_WT_day1_worm2_posteriorproximal". The name itself, less
    a trailing copy number ("__0001"), when it has no worm number. A starting guess to edit, never applied
    unasked: a typo in either movie's name keeps them apart."""
    match = re.match(r"(.*?(?:^|_)worm\d+)_([^_]+)", name, flags=re.IGNORECASE)
    if match:
        return f"{match.group(1)}_{match.group(2)}"
    return re.sub(r"_+\d{4}$", "", name).rstrip("_") or name


def _replicates(bundles: list[PooledBundle]) -> dict[str, list[PooledBundle]]:
    """The bundles grouped by replicate, in order; ValueError when a replicate spans samples, or bundle names
    repeat."""
    names = [b.result_id for b in bundles]
    if len(set(names)) != len(names):
        raise ValueError(f"bundle names must be unique, repeated: {sorted({n for n in names if names.count(n) > 1})}")
    groups: dict[str, list[PooledBundle]] = {}
    for b in bundles:
        groups.setdefault(b.replicate_name, []).append(b)
    for name, members in groups.items():
        samples = sorted({b.sample for b in members})
        if len(samples) > 1:
            raise ValueError(f"replicate {name!r} spans samples {', '.join(samples)}: one replicate is one sample's")
        for what, values in (("frame intervals", [b.analysis.acquisition.dt_s for b in members]),
                             ("exposures", [b.analysis.acquisition.exposure_s for b in members])):
            if not _same_timing(values):
                shown = ", ".join(f"{b.result_id}: {v if v is None else f'{v * 1e3:.4g} ms'}"
                                  for b, v in zip(members, values))
                raise ValueError(f"replicate {name!r} mixes movies of different {what} ({shown})")
    return groups


# How far apart two movies' frame intervals (or exposures) may be and still be one acquisition setting. The
# interval is read off each movie's own timestamps (their median), so the two planes of one field differ in
# the 4th-5th digit -- 0.02% at most on the PVD movies -- while two settings differ by far more than this.
TIMING_RTOL = 0.01


def _same_timing(values: list[Optional[float]]) -> bool:
    """Whether the values are one setting: all None, or all numbers within `TIMING_RTOL` of each other."""
    if all(v is None for v in values):
        return True
    if any(v is None for v in values):
        return False
    lo, hi = min(values), max(values)
    return hi - lo <= TIMING_RTOL * abs(lo) if lo else hi == lo


def _id_offsets(parts: list[np.ndarray]) -> list[int]:
    """Offsets that keep the track ids of several movies apart once they are one replicate."""
    offsets, offset = [], 0
    for ids in parts:
        offsets.append(offset)
        offset += (int(np.max(ids)) + 1) if len(ids) else 0
    return offsets


def _merged(analyses: list[GridPosteriorAnalysis]) -> GridPosteriorAnalysis:
    """Several movies' analyses as one replicate's: their tracks side by side, ids kept apart."""
    if len(analyses) == 1:
        return analyses[0]
    offsets = _id_offsets([np.concatenate([a.likelihoods.track_ids, a.fits["track_id"].to_numpy()])
                           for a in analyses])
    fits = pl.concat([a.fits.with_columns(pl.col("track_id") + k) for a, k in zip(analyses, offsets)])
    likelihoods = GridLikelihoods(
        np.concatenate([a.likelihoods.track_ids + k for a, k in zip(analyses, offsets)]),
        np.concatenate([a.likelihoods.n_frames for a in analyses]),
        np.vstack([a.likelihoods.loglik_D for a in analyses]),
    )
    first = analyses[0]
    return GridPosteriorAnalysis(fits, first.acquisition, first.options, likelihoods)


def _replicate_tracks(members: list[PooledBundle]) -> pl.DataFrame:
    """The passing tracks of a replicate's movies in one table, ids kept apart as `_merged` keeps them."""
    tables = [b.tracks if b.passing_ids is None else b.tracks.filter(pl.col("track_id").is_in(list(b.passing_ids)))
              for b in members]
    if len(tables) == 1:
        return tables[0]
    offsets = _id_offsets([np.concatenate([b.tracks["track_id"].to_numpy(), b.analysis.fitted_ids])
                           for b in members])
    return pl.concat([t.with_columns(pl.col("track_id") + k) for t, k in zip(tables, offsets)], how="diagonal_relaxed")


def to_gridpost(analysis: PosteriorAnalysis, ids: Optional[set]) -> GridPosteriorAnalysis:
    """diffusionkit's `GridPosteriorAnalysis` of this analysis's tracks `ids` (None: all): the GUI's column names
    mapped back to diffusionkit's, the log-likelihoods of the fitted ones."""
    fits = analysis.fits if ids is None else analysis.fits.filter(pl.col("track_id").is_in(list(ids)))
    dk_fits = fits.select(
        "track_id", "n_frames",
        pl.lit("posterior_D").alias("model"), pl.lit("grid_posterior").alias("method"),
        pl.col("posterior_status").alias("status"), "message",
        pl.lit("credible_interval").alias("uncertainty_method"),
        pl.col("D_mean_um2_s").alias("D_post_mean_um2_s"), pl.col("D_low_um2_s").alias("D_post_lo_um2_s"),
        pl.col("D_high_um2_s").alias("D_post_hi_um2_s"), pl.col("D_info_bits").alias("D_post_info_bits"),
        "D_floor_um2_s", "D_grid_edge",
    ).select(DK_FIT_SCHEMA.keys()).cast(DK_FIT_SCHEMA)
    rows = analysis.rows_for(ids)
    return GridPosteriorAnalysis(
        dk_fits, analysis.acquisition, analysis.options,
        GridLikelihoods(analysis.fitted_ids[rows], analysis.fitted_frames[rows], analysis.loglik_D[rows]),
    )


def pooled_batch(bundles: list[PooledBundle]) -> GridPostBatch:
    """diffusionkit's batch over the bundles' passing tracks, one experiment per replicate (`_replicates`:
    a replicate's movies merged; bundle names must be unique)."""
    groups = _replicates(bundles)
    return GridPostBatch.from_analyses(
        {name: _merged([to_gridpost(b.analysis, b.passing_ids) for b in members]) for name, members in groups.items()},
        {name: members[0].sample for name, members in groups.items()},
    )


def population_tables(
    batch: GridPostBatch, level: float, n_samples: int = POPULATION_DRAWS
) -> tuple[pl.DataFrame, pl.DataFrame, pl.DataFrame]:
    """`(distributions, populations, draws)` of the batch's D populations, per sample (`by` = "sample") and,
    when some sample has several replicates, per replicate (`by` = "replicate": a bundle, or the bundles merged
    into one -- `pooled_batch`).

    distributions: long on the D grid, by `by` and `group`: `n_tracks`, `n_excluded`, `D_um2_s`, `lognormal`
    (the log-normal at its posterior mode) and `deconvolved` (weights summing to 1 over the grid, as in
    `distributions_D.csv`), each with its pointwise `level` band (`_low`, `_high`).
    populations: one row per group: `sample`, the counts, the log-normal's numbers
    (`diffusion.lognormal_summary_of`: `lognormal_D_median_um2_s`, `lognormal_sigma_ln_D`,
    `lognormal_D_mean_um2_s`, each with `_low`/`_high`, and `lognormal_problem`) and the shared D
    (`shared_D_median_um2_s` with `_low`/`_high`).
    draws: `by`, `group`, `draw`, `mu_ln_D`, `sigma_ln_D`: the log-normal's posterior draws, what a comparison
    of samples outside the GUI starts from (with the replicate as the independent unit).

    Warnings from fits of few tracks are kept in `lognormal_problem` rather than raised."""
    kinds = ["sample"] + (["experiment"] if len(batch.acquisitions) > len(set(batch.samples.values())) else [])
    grid = np.exp(batch.options.u_D())
    dist_parts, rows, draw_parts = [], [], []
    for by in kinds:
        label = "replicate" if by == "experiment" else by
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            lognormals = batch.populations(by, n_samples=n_samples, model="lognormal")
            deconvolved = batch.populations(by, n_samples=n_samples)
            shared = batch.shared_D(by)
        for name, logn in lognormals.items():
            dec = deconvolved[name]
            ln_lo, ln_hi = logn.band(level)
            dec_lo, dec_hi = dec.band(level)
            dist_parts.append(pl.DataFrame({
                "by": label, "group": name, "n_tracks": logn.n_tracks, "n_excluded": logn.n_excluded, "D_um2_s": grid,
                "lognormal": logn.weights, "lognormal_low": ln_lo, "lognormal_high": ln_hi,
                "deconvolved": dec.weights, "deconvolved_low": dec_lo, "deconvolved_high": dec_hi,
            }))
            sh = shared[name].summary(level)
            rows.append({
                "by": label, "group": name, "sample": name if by == "sample" else batch.samples[name],
                "n_tracks": logn.n_tracks, "n_excluded": logn.n_excluded,
                **lognormal_summary_of(logn, level),
                "shared_D_median_um2_s": sh["median"], "shared_D_low_um2_s": sh["lo"], "shared_D_high_um2_s": sh["hi"],
            })
            draw_parts.append(pl.DataFrame({
                "by": label, "group": name, "draw": np.arange(len(logn.draws)),
                "mu_ln_D": logn.draws[:, 0], "sigma_ln_D": logn.draws[:, 1],
            }))
    populations = pl.DataFrame(rows).with_columns(pl.col("lognormal_problem").cast(pl.String))
    return pl.concat(dist_parts), populations, pl.concat(draw_parts)


def pooled_ensemble_msd(bundles: list[PooledBundle], settings: PoolSettings) -> tuple[EnsembleMSD, pl.DataFrame]:
    """The ensemble-averaged MSD of each sample, and its fits: D over `settings.ensemble_n_points` lags, alpha
    over `settings.ensemble_alpha_points` (a sample whose curve stops short gets `insufficient_data` rows).

    Tracks are the bundles' passing ones, with the exposure treated as 0 (blur-free); each track's MSD is
    computed to `ensemble_max_lag`, then averaged, pair-weighted, per sample. Intervals resample tracks."""
    experiments = [
        Experiment(name, _replicate_tracks(members), Acquisition(dt_s=members[0].analysis.acquisition.dt_s),
                   members[0].sample)
        for name, members in _replicates(bundles).items()
    ]
    min_frames = max(b.analysis.min_frames for b in bundles)
    ens = ensemble_msd_blur_free(experiments, min_frames, settings.ensemble_max_lag, settings.n_boot)
    fits = ensemble_msd_fits(
        ens, settings.ensemble_n_points, settings.ensemble_offset, bundles[0].analysis.level,
        settings.ensemble_alpha_points,
    )
    return ens, fits


@dataclass(frozen=True)
class PoolResult:
    """Everything one pooling found: what `write_pool` saves and the pooling dialog draws."""

    distributions: pl.DataFrame  # `population_tables`
    populations: pl.DataFrame
    draws: pl.DataFrame
    summary: dict  # pooled_summary.json
    ensemble: Optional[EnsembleMSD] = None  # with `settings.ensemble_msd`
    ensemble_fits: Optional[pl.DataFrame] = None


def run_pooling(
    bundles: list[PooledBundle], settings: PoolSettings, progress: Optional[Callable[[str], None]] = None
) -> PoolResult:
    """Pool `bundles` (from `load_pooled_bundle`) by their samples: the D populations, and the ensemble MSD
    when `settings` ask for it. `progress` is told each stage. Raises ValueError for bundles that
    cannot be pooled (repeated names, different D grids)."""
    report = progress or (lambda _stage: None)
    dims = {b.result_id: is_1d_table(b.tracks) for b in bundles}
    if len(set(dims.values())) > 1:
        one = sorted(name for name, d in dims.items() if d)
        raise ValueError(
            "can't pool 1D (along a path) and 2D analyses together: "
            f"{', '.join(one)} {'is' if len(one) == 1 else 'are'} 1D, the rest 2D"
        )
    report("fitting the D populations")
    level = bundles[0].analysis.level
    distributions, populations, draws = population_tables(pooled_batch(bundles), level)
    ens = fits = None
    if settings.ensemble_msd:
        report("averaging the MSD over tracks")
        ens, fits = pooled_ensemble_msd(bundles, settings)

    import diffusionkit
    import napari_gemscape2

    samples: dict[str, list[str]] = {}
    for b in bundles:
        samples.setdefault(b.sample, []).append(b.result_id)
    replicates = {name: [b.result_id for b in members] for name, members in _replicates(bundles).items()}
    summary = {
        "analysis": "diffusionkit.gridpost populations: each sample's tracks, from all its movies, combined by "
        "their log-likelihoods (log-normal, deconvolved, shared D); per replicate too where a sample has "
        "several, a replicate's movies merged into one",
        "samples": samples,
        "replicates": replicates,
        "tracks_pooled": {b.result_id: n_pooled(b) for b in bundles},
        "credible_level": level,
        "grid": grid_record(bundles[0].analysis.options),
        "tracks_selection": "those that passed each bundle's saved filters",
        "ensemble_msd": (
            {**{k: v for k, v in vars(settings).items() if k != "ensemble_msd"},
             "exposure": "treated as 0 (no blur model)", "weight": "pairs", "resample": "track"}
            if settings.ensemble_msd
            else None
        ),
        "packages": package_provenance(diffusionkit, napari_gemscape2),
    }
    return PoolResult(distributions, populations, draws, summary, ens, fits)


def write_pool(out_dir: str | Path, result: PoolResult) -> None:
    """`result`'s tables and summary to `out_dir` (`results.write_pooled_results`)."""
    write_pooled_results(
        out_dir,
        distributions_D=result.distributions,
        populations_D=result.populations,
        lognormal_draws_D=result.draws,
        summary=result.summary,
        ensemble_msd=None if result.ensemble is None else result.ensemble.curves,
        ensemble_msd_fits=result.ensemble_fits,
    )


def write_pool_config(
    config_path: Path,
    *,
    results_root: Path,
    inputs: list[tuple],
    settings: PoolSettings,
    output: Optional[Path] = None,
) -> None:
    """The TOML config `gemscape2 pool` re-runs this pooling from: `inputs` are `(image_path, result_id,
    sample)` or `(image_path, result_id, sample, replicate)` (replicate None: the bundle's own; a region's
    bundle has result_id "<region>/<movie>"), `output` the pooled folder (None: `<results_root>/pooled`). Paths are relative to the config's
    own folder, as in `batch.write_batch_config`."""
    base = config_path.parent
    s = json.dumps  # a JSON string is a valid TOML basic string
    lines = [
        "# Written by the experiment list's \"Pool analyses…\"; re-run with",
        "#   gemscape2 pool <this file>",
        f"results_root = {s(_relative(results_root, base))}",
        "",
        "[pool]",
    ]
    if output is not None:
        lines.append(f"output = {s(_relative(output, base))}")
    lines.append(f"ensemble_msd = {'true' if settings.ensemble_msd else 'false'}")
    if settings.ensemble_msd:
        lines += [
            f"ensemble_max_lag = {settings.ensemble_max_lag}",
            f"ensemble_n_points = {settings.ensemble_n_points}",
            f"ensemble_alpha_points = {settings.ensemble_alpha_points}",
            f"ensemble_offset = {s(settings.ensemble_offset)}",
            f"n_boot = {settings.n_boot}",
        ]
    for image_path, result_id, sample, *rest in inputs:
        replicate = rest[0] if rest else None
        lines += ["", "[[inputs]]", f"path = {s(_relative(image_path, base))}", f"result_id = {s(result_id)}",
                  f"sample = {s(sample)}"]
        if replicate:
            lines.append(f"replicate = {s(replicate)}")
    write_text(config_path, "\n".join(lines) + "\n")
