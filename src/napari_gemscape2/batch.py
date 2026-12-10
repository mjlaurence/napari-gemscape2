"""Batch runs from a template bundle: the headless steps the `gemscape2`
CLI and the experiment list's "Batch from this movie…" dialog share.

A batch reuses one movie's saved settings -- its manifest for
detect+track (`pipeline.detect_track_params_from_manifest`), its
`diffusion_summary.json` for the diffusion analysis
(`diffusion_batch.settings_from_summary`) -- on other movies, so both
entry points write the same bundles. `write_batch_config` records a GUI
batch as the TOML config the CLI reads, so it can be re-run headless.

Regions are each movie's own (`movie_mask`). A template analyzed over
the whole field leaves them at that: a movie with a painted mask is
restricted to it, one without is analyzed whole. A template analyzed
within regions ("restrict to regions" on, so its bundle has
`regions.json`) asks more: `template_region_classes` are its regions'
names, and each is run on its own. Only a movie whose own mask has a
region of that name can be run for it, within that region alone, and
the bundle goes into a results folder named after the region
(`region_results_root`: `results/cell body/<movie>/`), so every
region's results sit together. The movie's mask is still read from its
usual result folder (`mask_dir`), where the widget saves it.

A movie run on its own in the widget within regions is saved the same
way (`split_by_region`, `region_params`): one bundle per region name, in
that region's results folder, so a region's results sit together however
they were made.

`detect_track_is_current` (and `diffusion_batch.analysis_is_current`) say
whether a movie's saved results are already what a step would write, so
a batch can leave them alone.
"""

from __future__ import annotations

import json
import os
import re
import threading
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Iterable, Optional, Sequence

import numpy as np
import polars as pl

from napari_gemscape2 import path1d
from napari_gemscape2.pipeline import (
    DEFAULT_CAMERA_KWARGS,
    DEFAULT_DETECT_KWARGS,
    DetectTrackParams,
    ProgressCallback,
    apply_track_filters,
    detect_track_params_from_manifest,
    run_detect_track_session,
    session_manifest_extra,
)
from napari_gemscape2.regions import Regions, keep_classes, label_points
from napari_gemscape2.results import (
    POINTS_FILENAME,
    TRACKS_FILENAME,
    build_manifest,
    has_result,
    load_diffusion_summary,
    load_manifest,
    load_mask,
    load_regions,
    mask_class_names,
    result_class_names,
    same_mask,
    write_result,
    write_text,
)


def template_region_classes(template: str | Path) -> Optional[list[str]]:
    """The names of the regions the template's results were made within,
    or None for a template analyzed over the whole field."""
    return result_class_names(template) or None


# What a folder name can't hold on one platform or another.
_UNSAFE_IN_FOLDER_NAME = re.compile(r'[<>:"/\\|?*\x00-\x1f]')


def region_folder_name(region: str) -> str:
    """The folder a region's results go in: its name, with what no
    folder name can hold replaced ("soma/proximal" -> "soma_proximal")."""
    name = _UNSAFE_IN_FOLDER_NAME.sub("_", region).strip().rstrip(".")
    return name or "region"


def region_results_root(results_root: str | Path, region: str) -> Path:
    """Where a batch within the regions named `region` writes its
    bundles: `<results_root>/<region>/`, a results folder of its own (one
    bundle per movie, named as usual)."""
    return Path(results_root) / region_folder_name(region)


def region_folders(region_classes: Sequence[str]) -> dict[str, str]:
    """`{region name: folder name}`; raises ValueError when two names
    would share a folder."""
    folders: dict[str, str] = {}
    for region in region_classes:
        folder = region_folder_name(region)
        # Compared as a case-insensitive file system would.
        clash = next((other for other, taken in folders.items() if taken.casefold() == folder.casefold()), None)
        if clash is not None:
            raise ValueError(f"the regions {quoted([clash, region])} would share the results folder {folder!r}")
        folders[region] = folder
    return folders


@dataclass
class RegionResult:
    """What a run within one region of a movie's mask has left for it."""

    region: str
    # Where that run writes the movie's bundle (`region_results_root`).
    result_dir: Path
    analyzed: bool = False
    n_tracks: Optional[int] = None
    # The region was repainted since its results were made.
    stale: bool = False


def region_results(result_dir: str | Path) -> list[RegionResult]:
    """One `RegionResult` per region painted in the mask of the movie
    whose own result folder is `result_dir`, in label order: whether a
    run within that region (a batch's, or the movie's own) has written its bundle
    (`<results_root>/<region>/<movie>/`), how many tracks it holds, and
    whether the region was repainted since. Empty for a movie without a
    mask."""
    result_dir = Path(result_dir)
    found = []
    for region in mask_class_names(result_dir):
        result = RegionResult(region, region_results_root(result_dir.parent, region) / result_dir.name)
        if has_result(result.result_dir):
            result.analyzed = True
            try:
                result.n_tracks = (load_manifest(result.result_dir).get("params") or {}).get("n_tracks")
                result.stale = mask_changed(result.result_dir, [region], result_dir)
            except (OSError, ValueError):
                # Unreadable, or named in the mask's table with no pixels left.
                result.stale = True
        found.append(result)
    return found


def split_by_region(
    points_df: pl.DataFrame,
    tracks_df: Optional[pl.DataFrame],
    labels: np.ndarray,
    regions: Regions,
) -> list[tuple[str, pl.DataFrame, Optional[pl.DataFrame], np.ndarray, Regions]]:
    """One movie's results within its regions, taken apart by region
    name: `(name, points, tracks, labels, regions)` for each name painted
    in `labels`, in label order -- what a run within the regions of that
    name alone holds (`movie_mask`), so a region's bundle reads the same
    whether the movie was run on its own or by a batch. `tracks` is None
    when `tracks_df` is. A detection outside every region belongs to
    none of them."""

    def within(df: Optional[pl.DataFrame], own: list[int]) -> Optional[pl.DataFrame]:
        if df is None:
            return None
        if "region" not in df.columns:
            df = label_points(df, labels, regions)
        return df.filter(pl.col("region").is_in(own))

    parts = []
    for name in regions.class_names():
        kept_labels, kept_regions = keep_classes(labels, regions, [name])
        own = sorted(kept_regions.table)
        if own:  # named in the table, and painted
            parts.append((name, within(points_df, own), within(tracks_df, own), kept_labels, kept_regions))
    return parts


# A manifest's counts over everything a run linked: they can't be told
# apart by region afterwards.
_WHOLE_RUN_COUNTS = (
    "n_points_dropped_invalid",
    "n_points_dropped_flagged",
    "n_points_dropped_by_filter",
    "n_tracks_linked",
)


def region_params(
    params: dict, region: str, *, n_points: int, n_tracks: Optional[int], alone: bool
) -> dict:
    """A run's manifest `params` as the bundle of one of its regions
    records them (`split_by_region`): the region's own counts and, from
    `track_summary_by_class`, its own linking numbers, with
    `region_classes` as `detect_track_bundle` records it. `alone` says
    the run held no other region, so its whole-run counts are this
    region's too."""
    own = dict(params)
    by_class = own.get("track_summary_by_class") or {}
    linked = by_class.get(region)
    if linked is not None:
        own.update({key: value for key, value in linked.items() if key not in ("n_regions", "n_tracks")})
    own["track_summary_by_class"] = {region: linked} if linked is not None else None
    if not alone:
        own.update(dict.fromkeys(_WHOLE_RUN_COUNTS))
    own["n_points"] = n_points
    own["n_tracks"] = n_tracks
    own["region_classes"] = [region]
    return own


def quoted(names: Iterable[str]) -> str:
    """Region names as a message shows them: `"cell body", "nucleus"`."""
    return ", ".join(f'"{name}"' for name in names)


def missing_classes(present: Iterable[str], region_classes: Optional[Sequence[str]]) -> list[str]:
    """Which of `region_classes` are not among the names `present`."""
    present = set(present)
    return [name for name in region_classes or () if name not in present]


def movie_mask(
    result_dir: str | Path, region_classes: Optional[Sequence[str]] = None
) -> tuple[Optional[np.ndarray], Optional[Regions]]:
    """The mask `(labels, regions)` a batch run of this movie is
    restricted to. Without `region_classes` that is the movie's own mask
    (`results.load_mask`), `(None, None)` for the whole field. With them
    -- a template analyzed within regions of those names -- it is the
    movie's regions of those names and nothing else; raises ValueError
    for a movie that has no mask, or whose mask lacks one of the names."""
    labels, regions = load_mask(result_dir)
    if not region_classes:
        return labels, regions
    if labels is None:
        raise ValueError(
            f"no regions mask painted for this movie -- the template was analyzed within {quoted(region_classes)}"
        )
    labels, regions = keep_classes(labels, regions, region_classes)
    missing = missing_classes(regions.class_names(), region_classes)
    if missing:
        raise ValueError(f"its mask has no region named {quoted(missing)}")
    return labels, regions


def detect_track_bundle(
    image_path: Path,
    result_dir: Path,
    params: DetectTrackParams,
    *,
    packages: dict,
    pixel_size_um: Optional[float] = None,
    dt_s: Optional[float] = None,
    exposure_s: Optional[float] = None,
    progress_callback: Optional[ProgressCallback] = None,
    cancel_event: Optional[threading.Event] = None,
    region_classes: Optional[Sequence[str]] = None,
    mask_dir: Optional[Path] = None,
) -> dict:
    """Detect+track one movie and write its bundle to `result_dir`.
    Returns the manifest's `params` (units, their sources, counts).

    The movie's mask saved in `result_dir` (`results.save_mask`, painted
    in the widget) restricts the run to its regions and is kept in the
    bundle as the results' mask; without one the whole field is analyzed.
    With `region_classes` the run is restricted to the mask's regions of
    those names alone (`movie_mask`, which raises ValueError when the
    movie has none), and the manifest records them. `mask_dir` is where
    the movie's mask is read from when that is not `result_dir`: a
    bundle written to a region's own results folder
    (`region_results_root`)."""
    labels, regions = movie_mask(mask_dir or result_dir, region_classes)
    network = enhancement = None
    if params.path_1d is not None and not (regions is not None and regions.all_two_d()):
        # Along a path: traced within the run's regions (fitted afresh, with
        # the template's settings, so every movie is traced the same way).
        # Regions the movie's mask marks as 2D are left out of it, and a run
        # within such regions alone is a 2D one.
        network, enhancement = run_path_network(mask_dir or result_dir, image_path, labels, regions, params.path_1d)
    session = run_detect_track_session(
        image_path,
        params,
        pixel_size_um=pixel_size_um,
        dt_s=dt_s,
        exposure_s=exposure_s,
        progress_callback=progress_callback,
        cancel_event=cancel_event,
        labels=labels,
        regions=regions,
    )
    if network is not None:
        session.tracks_df = path1d.project_tracks(session.tracks_df, network, regions)
        # A cut on the distance off the path (`mean_path_dist_px`) needed the projection.
        session.tracks_df = apply_track_filters(session.tracks_df, params.track_filters, session.pixel_size_um,
                                                session.dt_s)
        session.path_network = network
        session.path_record = network.record(session.pixel_size_um)
    manifest_extra = session_manifest_extra(session)
    # What makes this bundle's mask differ from the movie's own, when it
    # does (`results.mask_is_stale` reads it).
    manifest_extra["region_classes"] = list(region_classes) if region_classes else None
    manifest = build_manifest(
        result_id=result_dir.name,
        source_image_path=image_path,
        params=manifest_extra,
        packages=packages,
    )
    write_result(result_dir, session.points_df, session.tracks_df, manifest, labels=labels, regions=regions)
    if network is not None:
        # The spline, its check plot and the kymographs: the first look at a
        # 1D run, before any diffusion analysis.
        path1d.write_bundle_path_outputs(
            result_dir, network, session.tracks_df, session.image, session.pixel_size_um, session.dt_s,
            enhancement=enhancement, labels=labels, title=result_dir.name,
        )
    else:
        clear_bundle_path_outputs(result_dir)
    return manifest_extra


def run_path_network(
    mask_dir: Path,
    image_path: Path,
    labels: Optional[np.ndarray],
    regions: Optional[Regions],
    settings: dict,
) -> tuple["path1d.PathNetwork", Optional["path1d.PathEnhancement"]]:
    """The path network a 1D run of this movie projects onto, within `labels`: traced on the movie's path
    image (`path1d.movie_path_image`: the one chosen in the widget, else one found by name) with `settings`.
    Without a path image, the movie's saved `splines.h5` is used if it has one. Raises ValueError for a movie
    with neither, or a run without regions (the path is traced within painted regions only)."""
    if labels is None:
        raise ValueError("a run along a path needs the dendrite painted as a region in the movie's mask")
    settings = path1d.PathSettings.from_record(settings)
    image = path1d.movie_path_image(mask_dir, image_path)
    if image is None:
        saved = Path(mask_dir) / path1d.SPLINES_FILENAME
        if saved.exists():
            two_d = regions.two_d_labels() if regions is not None else set()
            return path1d.read_splines(saved).within(v for v in np.unique(labels[labels > 0]) if int(v) not in two_d), None
        raise ValueError("no path image for this movie: choose one with \"restrict to 1D\" in the Detect tab, "
                         "or put a *_red file named after the movie beside it")
    enhancement = path1d.enhance_path_image(path1d.load_path_image(image), settings)
    network = path1d.fit_path_network(enhancement, labels, regions, settings, source=str(image))
    if not network.segments:
        raise ValueError(f"no spline could be traced on {image.name} within the painted regions")
    return network, enhancement


def clear_bundle_path_outputs(result_dir: Path) -> None:
    """Remove a 1D run's files from a bundle now written in 2D."""
    import shutil

    for name in (path1d.SPLINES_FILENAME, path1d.SPLINES_PLOT_FILENAME, path1d.KYMOGRAPH_INDEX_FILENAME):
        (Path(result_dir) / name).unlink(missing_ok=True)
    shutil.rmtree(Path(result_dir) / path1d.KYMOGRAPH_DIRNAME, ignore_errors=True)


def _settings_key(params: DetectTrackParams) -> dict:
    """`params` as a batch compares them: every setting a run's output
    depends on, with the defaults a run fills in filled in. Not the
    threads, nor the frame range (`detect_track_is_current` checks the
    movie's own)."""
    record = asdict(params)
    del record["n_threads"], record["frame_range"]
    record["camera_kwargs"] = {**DEFAULT_CAMERA_KWARGS, **(record["camera_kwargs"] or {})}
    if record["detect_kwargs"] is None:
        record["detect_kwargs"] = dict(DEFAULT_DETECT_KWARGS)
    # Tuples and lists alike, as a manifest read back has them.
    return json.loads(json.dumps(record, sort_keys=True))


def detect_track_is_current(
    result_dir: str | Path,
    params: DetectTrackParams,
    region_classes: Optional[Sequence[str]] = None,
    mask_dir: Optional[Path] = None,
) -> bool:
    """Whether the bundle in `result_dir` already holds what
    `detect_track_bundle` would write with `params` (a template's): tracks
    made with the same settings, over the whole movie, within the mask
    this run would use (`movie_mask`, read from `mask_dir` when given).
    The package versions are not compared, nor is the movie file itself."""
    result_dir = Path(result_dir)
    if not has_result(result_dir) or not (result_dir / TRACKS_FILENAME).exists():
        return False
    try:
        manifest = load_manifest(result_dir)
        saved = manifest.get("params") or {}
        if params.path_1d is not None:
            # Within regions marked 2D alone, the run is a 2D one (`detect_track_bundle`).
            _labels, regions = movie_mask(mask_dir or result_dir, region_classes)
            if regions is not None and regions.all_two_d():
                params = replace(params, path_1d=None)
        if _settings_key(saved_detect_params(manifest, params)) != _settings_key(params):
            return False
        # A batch runs every frame of the first channel and plane.
        n_frames = saved.get("n_frames_in_file")
        if n_frames is None or list(saved.get("frame_range") or ()) != [0, n_frames]:
            return False
        if saved.get("channel", 0) != 0 or saved.get("z_index", 0) != 0:
            return False
        return not mask_changed(result_dir, region_classes, mask_dir)
    except (OSError, TypeError, ValueError, KeyError):
        # Unreadable, or a movie this run could not use: not current.
        return False


@dataclass
class BatchJob:
    """One run of a batch, "Update all" or `gemscape2 update`: a movie, within one region of its mask or over
    the whole field."""

    image_path: Path
    # Where the bundle is written.
    result_dir: Path
    # The region this run is within, None for one over the whole field. The bundle is then in the region's
    # own results folder, and the movie's mask in `mask_dir`.
    region: Optional[str] = None
    mask_dir: Optional[Path] = None

    @property
    def region_classes(self) -> Optional[list[str]]:
        return [self.region] if self.region else None

    @property
    def label(self) -> str:
        return f"{self.image_path.name} [{self.region}]" if self.region else self.image_path.name


def analysis_current(result_dir: str | Path, settings) -> bool:
    """`diffusion_batch.analysis_is_current`, for a run within a region taking an analysis saved in the
    widget as current too: one saved without `region_classes`, of a bundle made within that region alone --
    its tracks are the region's, so the analysis over all of them is the one within the region."""
    from napari_gemscape2.diffusion_batch import analysis_is_current

    if analysis_is_current(result_dir, settings):
        return True
    if not settings.region_classes:
        return False
    summary = load_diffusion_summary(result_dir) or {}
    within = result_class_names(result_dir) or []
    if summary.get("region_classes") is None and within and set(within) <= set(settings.region_classes):
        return analysis_is_current(result_dir, replace(settings, region_classes=None))
    return False


def saved_detect_params(manifest: dict, params: Optional[DetectTrackParams] = None) -> DetectTrackParams:
    """The settings a bundle was made with (`detect_track_params_from_manifest`), as `params` would be
    compared with them: a camera gain the run estimated from its own movie is that movie's, not a setting,
    so it is left out when `params` set none either (each movie estimates its own)."""
    record = detect_track_params_from_manifest(manifest)
    gain_unset = params is None or (params.camera_kwargs or {}).get("gain") is None
    if gain_unset and (manifest.get("params") or {}).get("gain_source") == "estimated" and record.get("camera_kwargs"):
        record["camera_kwargs"] = {k: v for k, v in record["camera_kwargs"].items() if k != "gain"}
    return DetectTrackParams(**record)


def settings_differences(manifest: dict, params: DetectTrackParams) -> list[str]:
    """The names of the settings a bundle was made with that differ from `params`."""
    saved, wanted = _settings_key(saved_detect_params(manifest, params)), _settings_key(params)
    return sorted(key for key in set(saved) | set(wanted) if saved.get(key) != wanted.get(key))


def run_job(
    image_path: Path,
    result_dir: Path,
    detect_params: Optional[DetectTrackParams],
    diffusion_settings,
    *,
    packages: dict,
    region_classes: Optional[Sequence[str]] = None,
    mask_dir: Optional[Path] = None,
    skip_current: bool = True,
    detect_progress: Optional[ProgressCallback] = None,
    diffusion_progress=None,
    cancel_event: Optional[threading.Event] = None,
) -> tuple[list[str], Optional[int]]:
    """One movie's run (within `region_classes`, when given) -- the step a batch, "Update all" and the CLI's
    `update` share: detect+track with `detect_params` unless the bundle's tracks are already what it would
    write (`detect_track_is_current`, with `skip_current`), then the diffusion analysis with
    `diffusion_settings` (a `DiffusionSettings`) unless current (`analysis_is_current`). New tracks always get
    a new analysis. Either step is left out when its settings are None. Returns the run's notes and the number
    of tracks written (None when it did not track). Raises what the steps raise; writes a bundle only whole."""
    from napari_gemscape2 import units
    from napari_gemscape2.diffusion_batch import analyze_bundle

    notes: list[str] = []
    n_tracks = None
    tracked = False
    if detect_params is not None and skip_current and detect_track_is_current(
        result_dir, detect_params, region_classes, mask_dir
    ):
        notes.append("detect+track up to date")
    elif detect_params is not None:
        extra = detect_track_bundle(
            image_path, result_dir, detect_params, packages=packages, progress_callback=detect_progress,
            cancel_event=cancel_event, region_classes=region_classes, mask_dir=mask_dir,
        )
        tracked = True
        n_tracks = extra["n_tracks"]
        notes.append(f"{extra['n_points']} points, {extra['n_tracks']} tracks")
        notes.extend(f"! {note}" for note in extra.get("metadata_notes") or ())
    if diffusion_settings is not None and skip_current and not tracked and analysis_current(
        result_dir, diffusion_settings
    ):
        notes.append("diffusion analysis up to date")
    elif diffusion_settings is not None:
        if diffusion_progress is not None:
            diffusion_progress(0, 0)
        report = analyze_bundle(result_dir, diffusion_settings, progress=diffusion_progress)
        notes.append(
            f"{report.n_fitted} of {report.n_tracks} tracks fitted, {report.n_passing} pass the filters "
            f"(exposure {units.fmt(report.exposure_s, 'exposure_s')})"
        )
        if not report.units_known:
            notes.append("! no pixel size / frame interval recorded: units are px and frames")
    return notes, n_tracks


def _plain(record) -> object:
    """A record as JSON reads it back: tuples are lists, keys sorted."""
    return json.loads(json.dumps(record, sort_keys=True, default=str))


def bundle_holds(
    result_dir: str | Path,
    points: pl.DataFrame,
    tracks: pl.DataFrame,
    params: dict,
    labels: Optional[np.ndarray],
    regions: Optional[Regions],
) -> bool:
    """Whether the bundle in `result_dir` already holds what a save of these would write: the same detections,
    the same tracks (their 2D table; a 1D projection follows from it and the path, recorded in `params`), the
    same mask, and the same recorded settings (`params`, the manifest's). A save that would change none of it
    leaves the bundle -- and the analysis made from its tracks -- as it is. Any doubt (a file that can't be
    read) is a no."""
    from napari_gemscape2.path1d import PATH_COLUMNS

    result_dir = Path(result_dir)
    try:
        if not has_result(result_dir) or not (result_dir / TRACKS_FILENAME).exists():
            return False
        if _plain(load_manifest(result_dir).get("params")) != _plain(params):
            return False
        if not same_mask((labels, regions), load_regions(result_dir)):
            return False
        if not pl.read_parquet(result_dir / POINTS_FILENAME).equals(points):
            return False
        raw = tracks.drop([c for c in PATH_COLUMNS if c in tracks.columns])
        return pl.read_parquet(result_dir / TRACKS_FILENAME).equals(raw)
    except Exception:  # noqa: BLE001 -- unreadable: rewrite it
        return False


def mask_changed(
    result_dir: str | Path,
    region_classes: Optional[Sequence[str]] = None,
    mask_dir: Optional[Path] = None,
) -> bool:
    """Whether the mask a run would use now (`movie_mask`) differs from
    the one the results in `result_dir` were made with. Raises
    ValueError for a movie that can't be run within `region_classes`."""
    return not same_mask(movie_mask(mask_dir or result_dir, region_classes), load_regions(result_dir))


def _relative(path: Path, base: Path, anchor: Optional[Path] = None) -> str:
    """`path` relative to `base` when it is inside `anchor` -- by default
    `base`'s parent, the data folder of the usual `<data>/results/`
    layout -- so the config moves with the data; absolute otherwise."""
    path, base = Path(path).resolve(), Path(base).resolve()
    anchor = base.parent if anchor is None else Path(anchor).resolve()
    if path.is_relative_to(anchor):
        return os.path.relpath(path, base)
    return str(path)


def write_batch_config(
    config_path: Path,
    *,
    results_root: Path,
    template: Path,
    inputs: Iterable[tuple[Path, str]],
    diffusion: bool,
    region_classes: Optional[Sequence[str]] = None,
    mask_root: Optional[Path] = None,
) -> None:
    """Write the TOML config `gemscape2 detect-track`/`diffusion` read
    for this batch: `template` supplies the settings, `inputs` are
    `(image_path, result_id)` pairs, `region_classes` the region names
    each movie is run within (a template analyzed within regions), and
    `mask_root` the results folder the movies' masks are read from when
    that is not `results_root` (a region's own results folder). Paths
    are relative to the config's own folder."""
    base = config_path.parent
    # The data folder: the parent of the results folder the masks are in.
    anchor = Path(mask_root if mask_root is not None else base).resolve().parent

    def s(value: str) -> str:
        # A JSON string is a valid TOML basic string.
        return json.dumps(value)

    lines = [
        "# Written by the experiment list's \"Batch from this movie…\".",
        "# Settings come from the template bundle; re-run with",
        "#   gemscape2 detect-track <this file>",
    ]
    if diffusion:
        lines.append("#   gemscape2 diffusion <this file>")
    lines += [
        f"results_root = {s(_relative(results_root, base, anchor))}",
        f"template = {s(_relative(template, base, anchor))}",
    ]
    if region_classes:
        lines += [
            "# Each movie is run within its regions of these names only, and",
            "# needs one of each painted in its mask.",
            f"region_classes = [{', '.join(s(name) for name in region_classes)}]",
        ]
    if mask_root is not None:
        lines += [
            "# Where each movie's painted mask is read from (<mask_root>/<result_id>/).",
            f"mask_root = {s(_relative(mask_root, base, anchor))}",
        ]
    for image_path, result_id in inputs:
        lines += [
            "",
            "[[inputs]]",
            f"path = {s(_relative(image_path, base, anchor))}",
            f"result_id = {s(result_id)}",
        ]
    write_text(config_path, "\n".join(lines) + "\n")
