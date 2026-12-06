"""Reproducible per-image results bundle: points + tracks + provenance manifest.

A results bundle is a directory:
    <result_dir>/points.parquet
    <result_dir>/tracks.parquet  (optional -- only once tracking has been saved)
    <result_dir>/manifest.json
    <result_dir>/labels.tif     (optional -- only if regions were used)
    <result_dir>/regions.json   (alongside labels.tif)
    <result_dir>/tracks_1d.parquet  (a 1D run: the tracks projected onto the path)
    <result_dir>/splines.h5, splines.png, kymographs/, kymographs.csv  (a 1D run, see `path1d`)

and, once a mask has been painted for the movie (`save_mask`):
    <result_dir>/mask.json      the movie's mask: its regions table
    <result_dir>/mask.tif       (alongside mask.json, unless it is empty)

`labels.tif`/`regions.json` are the mask the results were made with,
written with them; `mask.tif`/`mask.json` are the movie's mask as it is
painted now, saved on every edit whether or not there are results yet.
Any run of the movie -- the GUI's, a batch's, the CLI's -- is restricted
to the latter (`load_mask`), and a movie without one is analyzed over the
whole field. When the two differ the results are out of date
(`mask_is_stale`): the mask was edited since they were made. An empty
`mask.json` (no `mask.tif`) records a mask erased on purpose, so that
too can make results out of date; with no `mask.json` at all the movie
has no mask.

The mask is always in the movie's own result folder,
`<results_root>/<movie>/`. Results made within its regions are not: each
region name has a results folder of its own, and the movie's bundle for
that region is `<results_root>/<region>/<movie>/`, whether the movie was
run on its own or by a batch (`batch.region_results_root`,
`batch.split_by_region`).

and, once the diffusion widget has saved an analysis of it
(`write_diffusion_results`):
    <result_dir>/tracks_summary.csv       one row per track
    <result_dir>/loglik_D.parquet         every track's log-likelihood over D
    <result_dir>/loglik_alpha_D.parquet   every track's likelihood over (alpha, log10 D at the frame interval), if α · D was run
    <result_dir>/profile_alpha.parquet    every track's profile log-likelihood of alpha, if α · D was run
    <result_dir>/spatial_classes.parquet  each track's spatial class probabilities and centroid, if spatial classes were run
    <result_dir>/spatial_class_map.tif    the class map pixel by pixel, (H, W) uint8: 1..C, 0 where no track is near,
                                          if the classes have a spatial pattern (`spatial.class_map`)
    <result_dir>/spatial_class_probability.tif  each class's probability there, (C, H, W) float32, NaN where blank
    <result_dir>/populations.csv          one row per group of tracks: the D and alpha populations' numbers
    <result_dir>/distributions_D.csv      the D populations on the D grid, by group
    <result_dir>/distributions_alpha.csv  the alpha populations on the alpha grid, by group, if α · D was run
    <result_dir>/diffusion_summary.json   settings + population numbers

Across bundles, `gemscape2 pool` writes one more directory (`write_pooled_results`), by default
`<results_root>/pooled/`: the D population of each sample (and of each bundle where a sample has replicates),
the draws a comparison outside the GUI starts from, and optionally the ensemble-averaged MSD, all read from the
saved analyses above.

Points and tracks are the atomic data, and stay parquet: everything else
is derived from them. The per-track summary and the distributions are the
tables people open in a spreadsheet or Prism, so they are CSV. The
likelihoods share one grid and run to hundreds of rows per track, so they
are long-format parquet (`track_id`, `D_um2_s`, `loglik`).

Detection and tracking are two files, saved by two different actions
(`write_result` for both, `write_detection_result` for points alone) -- a
bundle can hold detections with no tracks yet, but never the reverse, since
tracks are always linked from some points table. `load_result` reflects
that: it returns an empty `tracks_df` rather than raising when
`tracks.parquet` isn't there.

The source image is referenced by path in the manifest, not copied.

`labels.tif`/`mask.tif` are painted regions images (uint16, 0 =
background) and `regions.json`/`mask.json` name each of their labels
(`regions.Regions.to_json`) -- see `napari_gemscape2.regions`. Reloading a
bundle (`viewer.show_result`) adds the movie's mask back as a Labels layer,
so it can be reused or edited.
"""

from __future__ import annotations

import importlib.metadata
import json
import os
import subprocess
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterator, Optional

import numpy as np
import polars as pl
import tifffile

from napari_gemscape2.regions import LABELS_DTYPE, Regions, keep_classes

POINTS_FILENAME = "points.parquet"
TRACKS_FILENAME = "tracks.parquet"
# A 1D run's tracks projected onto its path (`path1d.tracks_1d_table`), beside the raw 2D ones.
TRACKS_1D_FILENAME = "tracks_1d.parquet"
MANIFEST_FILENAME = "manifest.json"
LABELS_FILENAME = "labels.tif"
REGIONS_FILENAME = "regions.json"
MASK_LABELS_FILENAME = "mask.tif"
MASK_REGIONS_FILENAME = "mask.json"
DIFFUSION_SUMMARY_FILENAME = "diffusion_summary.json"
# One row per track: identity, size, position, shape, mean detection QC
# and the posterior D (median, low, high) -- the table to read an
# experiment's tracks from and to pool across experiments
# (`diffusion.tracks_summary_table`).
TRACKS_SUMMARY_FILENAME = "tracks_summary.csv"
LOGLIK_D_FILENAME = "loglik_D.parquet"
# The α · D run's joint likelihoods (`fbm.loglik_long_table`), what its population is deconvolved from.
LOGLIK_ALPHA_D_FILENAME = "loglik_alpha_D.parquet"
# The α · D run's per-track profiles of alpha (`fbm.profile_long_table`), what its shared alpha sums.
PROFILE_ALPHA_FILENAME = "profile_alpha.parquet"
# The spatial classes' per-track class probabilities and centroids (`SpatialAnalysis.probabilities`), what
# the run is restored from with its record in the summary.
SPATIAL_CLASSES_FILENAME = "spatial_classes.parquet"
# The class map on the movie's pixel grid (`spatial.class_map`), for figures made outside the widget; written
# only when the classes have a spatial pattern, as the "Class map" figure only shades one then.
SPATIAL_CLASS_MAP_FILENAME = "spatial_class_map.tif"
SPATIAL_CLASS_PROBABILITY_FILENAME = "spatial_class_probability.tif"
# One row per group of tracks ("all", each region class, each spatial class): the numbers of its D and alpha
# populations (`outputs.populations_table`), the table to plot movies against each other from.
POPULATIONS_FILENAME = "populations.csv"
DISTRIBUTIONS_D_FILENAME = "distributions_D.csv"
# The alpha populations' margins on the alpha grid, by group (`outputs.alpha_distributions_table`).
DISTRIBUTIONS_ALPHA_FILENAME = "distributions_alpha.csv"
# Written by earlier versions of the diffusion widget; removed on the next
# save so a bundle never mixes two analyses.
_STALE_DIFFUSION_FILES = (
    "diffusion_fits.parquet", "tracks_summary.parquet", "posterior_alpha.parquet", "posterior_D.parquet",
    "distributions_D_by_length.csv",
)

# Every file of a bundle is written whole or not at all: to a temporary name beside it first, then renamed over
# it (`atomic_path`), so a crash, a full disk or a drive pulled out mid-save leaves the old file as it was rather
# than a truncated one. A temporary file found later is a save that never finished (`bundle_check`).
PARTIAL_MARK = ".partial"


@contextmanager
def atomic_path(path: str | Path) -> Iterator[Path]:
    """A temporary path to write `path`'s new contents to: renamed over `path` when the block ends, removed
    instead when it raises. Hidden (a leading dot) and with `path`'s own extension, which some writers go by."""
    path = Path(path)
    tmp = path.with_name(f".{path.stem}{PARTIAL_MARK}{path.suffix}")
    try:
        yield tmp
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def write_text(path: str | Path, text: str) -> None:
    with atomic_path(path) as tmp:
        tmp.write_text(text, encoding="utf-8")


def write_json(path: str | Path, obj) -> None:
    write_text(path, json.dumps(obj, indent=2))


def write_parquet(table: pl.DataFrame, path: str | Path) -> None:
    with atomic_path(path) as tmp:
        table.write_parquet(tmp)


def write_csv(table: pl.DataFrame, path: str | Path) -> None:
    with atomic_path(path) as tmp:
        table.write_csv(tmp)


def write_tif(path: str | Path, image: np.ndarray, **kwargs) -> None:
    with atomic_path(path) as tmp:
        tifffile.imwrite(tmp, image, **kwargs)


def git_sha(repo_path: str | Path) -> str | None:
    """`git rev-parse HEAD` in `repo_path` (any directory inside the
    repo), or None if unavailable (not a git repo, git not installed,
    etc.) -- provenance is best-effort."""
    try:
        result = subprocess.run(
            ["git", "-C", str(repo_path), "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            check=True,
        )
        return result.stdout.strip()
    except (subprocess.CalledProcessError, FileNotFoundError):
        return None


def _installed_commit(dist: importlib.metadata.Distribution) -> str | None:
    """The commit an installer recorded for a package installed from git
    (PEP 610's `direct_url.json`), or None -- a release wheel or a PyPI
    install has none, and its version alone says what it is."""
    try:
        direct_url = json.loads(dist.read_text("direct_url.json") or "null")
    except json.JSONDecodeError:
        return None
    return ((direct_url or {}).get("vcs_info") or {}).get("commit_id")


def package_provenance(*modules) -> dict[str, dict[str, str | None]]:
    """`{package: {"version", "git_sha"}}` for each module.

    `git_sha` is the module's source checkout's HEAD when it runs from one
    (an editable install -- asked from the package's own directory, so it
    holds for a `src/` layout and a flat one alike), else the commit
    recorded at install time for a package installed from git (diffusionkit
    and qtkit in the standard install, everything in `uv tool install`).
    A site-packages install is never asked of git directly: the repo
    enclosing it, if the venv sits in one, would be the wrong answer. None
    for a release wheel (spotsolve's), where `version` identifies it."""
    packages = {}
    for module in modules:
        package_dir = Path(module.__file__).resolve().parent
        try:
            dist = importlib.metadata.distribution(module.__name__)
        except importlib.metadata.PackageNotFoundError:
            dist = None
        if "site-packages" not in package_dir.parts:
            sha = git_sha(package_dir)
        else:
            sha = _installed_commit(dist) if dist is not None else None
        packages[module.__name__] = {
            "version": dist.version if dist is not None else None,
            "git_sha": sha,
        }
    return packages


def build_manifest(
    *,
    result_id: str,
    source_image_path: str | Path,
    params: dict,
    packages: dict[str, dict[str, str | None]] | None = None,
) -> dict:
    return {
        "result_id": result_id,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "source_image_path": str(Path(source_image_path).resolve()),
        "params": params,
        "packages": packages or {},
    }


def write_result(
    result_dir: str | Path,
    points_df: pl.DataFrame,
    tracks_df: pl.DataFrame,
    manifest: dict,
    labels: np.ndarray | None = None,
    regions: Regions | None = None,
) -> None:
    """`labels`/`regions`, if given, are written to `labels.tif` and
    `regions.json` (see `_write_regions`).

    Tracks projected onto a path (a 1D run: `path1d.PATH_COLUMNS` on
    `tracks_df`) are written twice over: the raw 2D tracks, without the
    path columns, to `tracks.parquet` as always, and the projection to
    `tracks_1d.parquet` (`path1d.tracks_1d_table`); `load_result` joins
    them back. A table without path columns removes a stale
    `tracks_1d.parquet`."""
    from napari_gemscape2.path1d import PATH_COLUMNS, has_path_columns, tracks_1d_table

    result_dir = Path(result_dir)
    result_dir.mkdir(parents=True, exist_ok=True)
    write_parquet(points_df, result_dir / POINTS_FILENAME)
    tracks_1d_path = result_dir / TRACKS_1D_FILENAME
    if has_path_columns(tracks_df):
        pixel_size_um = (manifest.get("params") or {}).get("pixel_size_um")
        write_parquet(tracks_1d_table(tracks_df, pixel_size_um), tracks_1d_path)
        tracks_df = tracks_df.drop([c for c in PATH_COLUMNS if c in tracks_df.columns])
    else:
        tracks_1d_path.unlink(missing_ok=True)
    write_parquet(tracks_df, result_dir / TRACKS_FILENAME)
    _write_regions(result_dir, labels, regions)
    # Last: a bundle whose manifest is older than its tables is one whose save was cut short.
    write_json(result_dir / MANIFEST_FILENAME, manifest)


def write_detection_result(
    result_dir: str | Path,
    points_df: pl.DataFrame,
    manifest: dict,
    labels: np.ndarray | None = None,
    regions: Regions | None = None,
) -> None:
    """The Detect stage's own save: `points.parquet` and `manifest.json`
    (plus the regions) alone, usable before tracking has run at all.

    Removes a stale `tracks.parquet`: whatever tracks it held were linked
    from a `points.parquet` that this call just replaced, so keeping it
    would leave a tracks table on disk that no longer matches the points
    beside it. Re-run tracking and `write_result` (the "Save results"
    button) to get a bundle with tracks in it again."""
    result_dir = Path(result_dir)
    result_dir.mkdir(parents=True, exist_ok=True)
    write_parquet(points_df, result_dir / POINTS_FILENAME)
    _write_regions(result_dir, labels, regions)
    (result_dir / TRACKS_FILENAME).unlink(missing_ok=True)
    (result_dir / TRACKS_1D_FILENAME).unlink(missing_ok=True)
    write_json(result_dir / MANIFEST_FILENAME, manifest)


def has_regions(result_dir: str | Path) -> bool:
    """Whether the results here were made with a mask (`labels.tif` +
    `regions.json`)."""
    return (Path(result_dir) / LABELS_FILENAME).exists() and (Path(result_dir) / REGIONS_FILENAME).exists()


def load_regions(result_dir: str | Path) -> tuple[np.ndarray | None, Regions | None]:
    """`(labels, regions)` the results in `result_dir` were made with, or
    `(None, None)`."""
    result_dir = Path(result_dir)
    if not has_regions(result_dir):
        return None, None
    labels = tifffile.imread(result_dir / LABELS_FILENAME).astype(LABELS_DTYPE, copy=False)
    regions = Regions.from_json(json.loads((result_dir / REGIONS_FILENAME).read_text(encoding="utf-8")))
    return labels, regions


def save_mask(result_dir: str | Path, labels: np.ndarray | None, regions: Regions | None) -> None:
    """The movie's mask as painted now: `mask.tif` + `mask.json`, or --
    with no labels or no regions -- an empty `mask.json` alone, recording
    that it has none. Results already here are left as they are."""
    result_dir = Path(result_dir)
    result_dir.mkdir(parents=True, exist_ok=True)
    tif_path = result_dir / MASK_LABELS_FILENAME
    if labels is None or regions is None or not regions.table:
        tif_path.unlink(missing_ok=True)
        regions = Regions()
    else:
        write_tif(tif_path, np.asarray(labels, dtype=LABELS_DTYPE), compression="zlib")
    write_json(result_dir / MASK_REGIONS_FILENAME, regions.to_json())


def load_mask(result_dir: str | Path) -> tuple[np.ndarray | None, Regions | None]:
    """The movie's mask `(labels, regions)` -- what a run of it is
    restricted to -- or `(None, None)` without one."""
    result_dir = Path(result_dir)
    json_path = result_dir / MASK_REGIONS_FILENAME
    if not json_path.exists():
        return None, None
    regions = Regions.from_json(json.loads(json_path.read_text(encoding="utf-8")))
    tif_path = result_dir / MASK_LABELS_FILENAME
    if not regions.table or not tif_path.exists():
        return None, None
    return tifffile.imread(tif_path).astype(LABELS_DTYPE, copy=False), regions


def has_mask(result_dir: str | Path) -> bool:
    """Whether the movie has a mask (`load_mask` isn't `(None, None)`),
    without reading the image."""
    result_dir = Path(result_dir)
    return (result_dir / MASK_REGIONS_FILENAME).exists() and (result_dir / MASK_LABELS_FILENAME).exists()


def _class_names(path: Path) -> list[str]:
    if not path.exists():
        return []
    return Regions.from_json(json.loads(path.read_text(encoding="utf-8"))).class_names()


def mask_two_d_classes(result_dir: str | Path) -> set[str]:
    """The names the movie's mask marks as analyzed in 2D in a run along a
    path (`Regions.two_d_classes`), without reading the image."""
    path = Path(result_dir) / MASK_REGIONS_FILENAME
    if not has_mask(result_dir) or not path.exists():
        return set()
    return Regions.from_json(json.loads(path.read_text(encoding="utf-8"))).two_d_classes()


def mask_class_names(result_dir: str | Path) -> list[str]:
    """The region names of the movie's mask (`mask.json`), without
    reading the image; empty without a mask."""
    return _class_names(Path(result_dir) / MASK_REGIONS_FILENAME) if has_mask(result_dir) else []


def result_class_names(result_dir: str | Path) -> list[str]:
    """The region names the results here were made with
    (`regions.json`), without reading the image; empty without regions."""
    return _class_names(Path(result_dir) / REGIONS_FILENAME) if has_regions(result_dir) else []


def mask_is_stale(result_dir: str | Path) -> bool:
    """Whether results are saved here but the movie's mask has changed
    since they were made: painted, repainted, renamed or erased.

    Results a batch made within named regions only (the manifest's
    `region_classes`, see `batch.movie_mask`) are current while the mask's
    regions of those names are the ones they were made with, whatever
    else is painted beside them."""
    if not has_result(result_dir):
        return False
    mask, made_with = load_mask(result_dir), load_regions(result_dir)
    if same_mask(mask, made_with):
        return False
    classes = (load_manifest(result_dir).get("params") or {}).get("region_classes")
    if classes and mask[0] is not None:
        return not same_mask(keep_classes(*mask, classes), made_with)
    return True


def same_mask(a: tuple, b: tuple) -> bool:
    """Whether two `(labels, regions)` masks are the same pixels and names
    (two absent ones, `(None, None)`, are the same)."""
    (labels_a, regions_a), (labels_b, regions_b) = a, b
    if labels_a is None or labels_b is None:
        return labels_a is None and labels_b is None
    return np.array_equal(labels_a, labels_b) and regions_a.to_json() == regions_b.to_json()


def _write_regions(result_dir: Path, labels: np.ndarray | None, regions: Regions | None) -> None:
    """`labels.tif` + `regions.json`, or -- with no labels -- remove any
    stale pair from a previous run of this bundle, so a re-run without
    regions doesn't leave behind ones that no longer apply."""
    labels_path = result_dir / LABELS_FILENAME
    regions_path = result_dir / REGIONS_FILENAME
    if labels is not None and regions is not None:
        write_tif(labels_path, np.asarray(labels, dtype=LABELS_DTYPE), compression="zlib")
        write_json(regions_path, regions.to_json())
    else:
        labels_path.unlink(missing_ok=True)
        regions_path.unlink(missing_ok=True)


def load_result(
    result_dir: str | Path,
) -> tuple[pl.DataFrame, pl.DataFrame, dict, np.ndarray | None, Regions | None]:
    """Returns `(points_df, tracks_df, manifest, labels, regions)` --
    `labels`/`regions` are None for a bundle that never used regions;
    `tracks_df` is an empty `DataFrame` (rather than raising) for a
    detections-only bundle written by `write_detection_result`."""
    result_dir = Path(result_dir)
    points_df = pl.read_parquet(result_dir / POINTS_FILENAME)
    tracks_path = result_dir / TRACKS_FILENAME
    tracks_df = pl.read_parquet(tracks_path) if tracks_path.exists() else pl.DataFrame()
    tracks_1d_path = result_dir / TRACKS_1D_FILENAME
    if tracks_df.height and tracks_1d_path.exists():
        # A 1D run's projection, back on the tracks it was made from.
        from napari_gemscape2.path1d import PATH_COLUMNS

        path = pl.read_parquet(tracks_1d_path)
        # Bundles saved before the across-path columns have the rest only.
        path = path.select("track_id", "frame", *(c for c in PATH_COLUMNS if c in path.columns))
        tracks_df = tracks_df.join(
            path.with_columns(
                pl.col("track_id").cast(tracks_df.schema["track_id"]), pl.col("frame").cast(tracks_df.schema["frame"])
            ),
            on=["track_id", "frame"],
            how="left",
            maintain_order="left",
        )
    if tracks_df.height and (result_dir / "splines.h5").exists():  # path1d.SPLINES_FILENAME
        # At the offsets its network is read back with (`path1d.lay_out_tracks`).
        from napari_gemscape2 import path1d

        if path1d.has_path_columns(tracks_df):
            tracks_df = path1d.lay_out_tracks(tracks_df, path1d.bundle_network(result_dir))
    manifest = json.loads((result_dir / MANIFEST_FILENAME).read_text(encoding="utf-8"))
    labels, regions = load_regions(result_dir)
    return points_df, tracks_df, manifest, labels, regions


def write_diffusion_results(
    result_dir: str | Path,
    *,
    tracks_summary: pl.DataFrame,
    summary: dict,
    loglik_D: Optional[pl.DataFrame] = None,
    loglik_alpha_D: Optional[pl.DataFrame] = None,
    profile_alpha: Optional[pl.DataFrame] = None,
    spatial_classes: Optional[pl.DataFrame] = None,
    spatial_class_map: Optional[tuple[np.ndarray, np.ndarray]] = None,
    populations: Optional[pl.DataFrame] = None,
    distributions_D: Optional[pl.DataFrame] = None,
    distributions_alpha: Optional[pl.DataFrame] = None,
) -> None:
    """The diffusion widget's analysis of this bundle's tracks (see this
    module's docstring for the files). An optional table left as None has
    its file removed rather than kept, so what is on disk is always one
    analysis -- the distributions of an earlier run never sit beside the
    per-track table of a later one that wrote none."""
    result_dir = Path(result_dir)
    result_dir.mkdir(parents=True, exist_ok=True)
    write_csv(tracks_summary, result_dir / TRACKS_SUMMARY_FILENAME)
    for table, filename in ((loglik_D, LOGLIK_D_FILENAME), (loglik_alpha_D, LOGLIK_ALPHA_D_FILENAME),
                            (profile_alpha, PROFILE_ALPHA_FILENAME), (spatial_classes, SPATIAL_CLASSES_FILENAME)):
        if table is None:
            (result_dir / filename).unlink(missing_ok=True)
        else:
            write_parquet(table, result_dir / filename)
    for table, filename in (
        (populations, POPULATIONS_FILENAME),
        (distributions_D, DISTRIBUTIONS_D_FILENAME),
        (distributions_alpha, DISTRIBUTIONS_ALPHA_FILENAME),
    ):
        if table is None:
            (result_dir / filename).unlink(missing_ok=True)
        else:
            write_csv(table, result_dir / filename)
    for image, filename in zip(spatial_class_map or (None, None),
                               (SPATIAL_CLASS_MAP_FILENAME, SPATIAL_CLASS_PROBABILITY_FILENAME)):
        if image is None:
            (result_dir / filename).unlink(missing_ok=True)
        else:
            write_tif(result_dir / filename, image, compression="zlib")
    for filename in _STALE_DIFFUSION_FILES:
        (result_dir / filename).unlink(missing_ok=True)
    # Last, as the manifest is: the summary is what says an analysis is saved here at all.
    write_json(result_dir / DIFFUSION_SUMMARY_FILENAME, summary)


POOLED_DISTRIBUTIONS_FILENAME = "pooled_distributions_D.csv"
POOLED_POPULATIONS_FILENAME = "pooled_populations_D.csv"
POOLED_DRAWS_FILENAME = "pooled_lognormal_draws_D.csv"
# Written by earlier versions; removed so the folder is always one pooling.
_STALE_POOLED_FILES = ("pooled_distances_D.csv",)
POOLED_ENSEMBLE_MSD_FILENAME = "pooled_ensemble_msd.csv"
POOLED_ENSEMBLE_MSD_FITS_FILENAME = "pooled_ensemble_msd_fits.csv"
POOLED_SUMMARY_FILENAME = "pooled_summary.json"


def write_pooled_results(
    out_dir: str | Path,
    *,
    distributions_D: pl.DataFrame,
    populations_D: pl.DataFrame,
    lognormal_draws_D: pl.DataFrame,
    summary: dict,
    ensemble_msd: Optional[pl.DataFrame] = None,
    ensemble_msd_fits: Optional[pl.DataFrame] = None,
) -> None:
    """What `gemscape2 pool` found across bundles. The ensemble MSD tables left as None have their files removed,
    so the directory is always one pooling."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    write_json(out_dir / POOLED_SUMMARY_FILENAME, summary)
    write_csv(distributions_D, out_dir / POOLED_DISTRIBUTIONS_FILENAME)
    write_csv(populations_D, out_dir / POOLED_POPULATIONS_FILENAME)
    write_csv(lognormal_draws_D, out_dir / POOLED_DRAWS_FILENAME)
    for filename in _STALE_POOLED_FILES:
        (out_dir / filename).unlink(missing_ok=True)
    for table, filename in (
        (ensemble_msd, POOLED_ENSEMBLE_MSD_FILENAME),
        (ensemble_msd_fits, POOLED_ENSEMBLE_MSD_FITS_FILENAME),
    ):
        if table is None:
            (out_dir / filename).unlink(missing_ok=True)
        else:
            write_csv(table, out_dir / filename)


def load_diffusion_summary(result_dir: str | Path) -> Optional[dict]:
    """The saved `diffusion_summary.json`, or None if this bundle has no
    saved analysis yet."""
    path = Path(result_dir) / DIFFUSION_SUMMARY_FILENAME
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None


def load_diffusion_results(result_dir: str | Path) -> Optional[dict]:
    """What `write_diffusion_results` wrote, under its keyword names
    (`summary`, `tracks_summary`, `loglik_D`) -- or None when there is
    no saved posterior analysis to read back."""
    result_dir = Path(result_dir)
    summary = load_diffusion_summary(result_dir)
    loglik_path = result_dir / LOGLIK_D_FILENAME
    summary_path = result_dir / TRACKS_SUMMARY_FILENAME
    if summary is None or not loglik_path.exists() or not summary_path.exists():
        return None
    return {
        "summary": summary,
        # Every row read before typing a column: one that is empty for the
        # first thousand tracks (MSD) would otherwise be a string.
        "tracks_summary": pl.read_csv(summary_path, infer_schema_length=None),
        "loglik_D": pl.read_parquet(loglik_path),
    }


def load_loglik_alpha_D(result_dir: str | Path) -> Optional[pl.DataFrame]:
    """The saved α · D joint likelihoods, or None if none were saved."""
    path = Path(result_dir) / LOGLIK_ALPHA_D_FILENAME
    return pl.read_parquet(path) if path.exists() else None


def load_profile_alpha(result_dir: str | Path) -> Optional[pl.DataFrame]:
    """The saved α · D per-track profiles of alpha, or None if none were saved."""
    path = Path(result_dir) / PROFILE_ALPHA_FILENAME
    return pl.read_parquet(path) if path.exists() else None


def frame_shape_px(result_dir: str | Path, manifest: Optional[dict] = None) -> Optional[tuple[int, int]]:
    """The movie's frame (H, W) in pixels: what the manifest records (`frame_shape_px`), else the shape of
    the bundle's `labels.tif`, else None (bundles saved before it was recorded, without regions)."""
    manifest = load_manifest(result_dir) if manifest is None else manifest
    shape = (manifest or {}).get("params", {}).get("frame_shape_px")
    if shape:
        return int(shape[0]), int(shape[1])
    path = Path(result_dir) / LABELS_FILENAME
    if path.exists():
        with tifffile.TiffFile(path) as tif:
            return tuple(int(v) for v in tif.pages[0].shape[-2:])
    return None


def load_spatial_classes(result_dir: str | Path) -> Optional[pl.DataFrame]:
    """The saved spatial classes' per-track table, or None if none was saved."""
    path = Path(result_dir) / SPATIAL_CLASSES_FILENAME
    return pl.read_parquet(path) if path.exists() else None


def load_tracks_summary(result_dir: str | Path) -> Optional[pl.DataFrame]:
    """The saved `tracks_summary.csv`, or None if there is none."""
    path = Path(result_dir) / TRACKS_SUMMARY_FILENAME
    return pl.read_csv(path, infer_schema_length=None) if path.exists() else None


def load_manifest(result_dir: str | Path) -> dict:
    """Just the manifest -- what a folder scan needs (`params.n_tracks`)
    without reading either table."""
    return json.loads((Path(result_dir) / MANIFEST_FILENAME).read_text(encoding="utf-8"))


def has_result(result_dir: str | Path) -> bool:
    return (Path(result_dir) / MANIFEST_FILENAME).exists()


def result_dir_for(results_root: str | Path, image_path: str | Path) -> Path:
    """Default bundle location for a raw image: `<results_root>/<stem>`."""
    return Path(results_root) / Path(image_path).stem
