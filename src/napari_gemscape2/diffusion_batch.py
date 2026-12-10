"""Headless diffusion analysis of a saved results bundle -- what the
"Diffusion analysis" widget's D, α · D and MSD runs + "Save analysis" do,
without napari.

`analyze_bundle` rebuilds the table the widget reads off the "tracks"
layer (`bundle_track_table`), runs the same D posteriors and per-track MSD
fits (always both: the MSD fits take seconds), the α · D fits when
`alpha_D_tau_ref_s` is set (a template saved with them sets it), the spatial classes when `spatial`
is set (likewise), and writes the same files
through the same `diffusion` functions, so a bundle analyzed by
`gemscape2 diffusion` reopens in the widget exactly like one analyzed
there.

`analysis_is_current` says whether a bundle's saved analysis is already
the one `analyze_bundle` would write, so a batch can leave it alone.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field, fields, replace
from pathlib import Path
from typing import Callable, Optional

import polars as pl
from diffusionkit import Acquisition

from napari_gemscape2.batch import missing_classes, quoted
from napari_gemscape2.diffusion import (
    EXPOSURE_CLAMP_FRACTION,
    GRID_FIELDS,
    MIN_FRAMES,
    analyze_posteriors,
    base_track_table,
    filter_record,
    MSD_ALPHA_LAG_FRACTION,
    MSD_ALPHA_MAX_LAG,
    MSD_MAX_LAG,
    MSDWindow,
    msd_fits_blur_free,
    msd_track_table,
    passing_track_ids,
    posterior_options,
    posterior_results_table,
    region_class_groups,
    saved_layouts,
    tracks_fingerprint,
    tracks_summary_table,
    tracks_to_diffusionkit_df,
)
from napari_gemscape2.fbm import FBM_GRID_DEFAULTS, analyze_fbm, fbm_options, joint_grid
from napari_gemscape2.outputs import analysis_outputs
from napari_gemscape2.path1d import bundle_network
from napari_gemscape2.pipeline import FilterSpec, track_features_df
from napari_gemscape2.regions import Regions
from napari_gemscape2.results import (
    LOGLIK_D_FILENAME,
    TRACKS_SUMMARY_FILENAME,
    frame_shape_px,
    load_diffusion_summary,
    load_result,
    package_provenance,
    write_diffusion_results,
)
from napari_gemscape2.spatial import N_SHUFFLES, analyze_spatial, spatial_columns, spatial_options
from napari_gemscape2.viewer import layer_units_metadata, region_classes


@dataclass
class DiffusionSettings:
    """The widget's D-, α · D- and MSD-tab controls and tracks-pane filters."""

    min_frames: int = MIN_FRAMES
    # The posterior grid (`diffusion.GRID_FIELDS`, `GridPostOptions`'
    # names): D's range is the flat prior's support. Unset keys are
    # diffusionkit's defaults.
    grid: dict = field(default_factory=dict)
    # The per-track MSD fits' windows (`diffusion.MSDWindow`): D over the
    # first `msd_max_lag` lags, alpha over the first `msd_alpha_max_lag`.
    msd_max_lag: int = MSD_MAX_LAG
    msd_alpha_max_lag: int = MSD_ALPHA_MAX_LAG
    # When set, replaces both: shares of each track's own longest lag, D
    # over `msd_lag_fraction` (the 25-40% rule), alpha over the other.
    msd_lag_fraction: Optional[float] = None
    msd_alpha_lag_fraction: float = MSD_ALPHA_LAG_FRACTION
    # When set, also run the α · D (fBm) fits, D_ref at this lag in
    # seconds (`fbm`). None: don't.
    alpha_D_tau_ref_s: Optional[float] = None
    # Their grids (`fbm.FBM_GRID_DEFAULTS`' keys: n_alpha, alpha_group,
    # d_log10_D, cell_points); any key left out keeps the default.
    alpha_D_grid: dict = field(default_factory=dict)
    # When set, also find spatial classes of D among the tracks the filters
    # pass (`spatial`): `spatial_n_classes` of them, or each movie's
    # suggested number when None (or 0, which a TOML config can write),
    # tested against `spatial_shuffles` shuffles of the positions. A
    # template whose number was set in the widget passes it on.
    spatial: bool = False
    spatial_n_classes: Optional[int] = None
    spatial_shuffles: int = N_SHUFFLES
    # Overrides the bundle's recorded exposure. None: use the manifest's.
    exposure_s: Optional[float] = None
    # Which tracks `passes_filters` marks and the ensemble is over. Every
    # track is fitted either way, as the widget does by default.
    min_track_length: int = 1
    filters: FilterSpec = field(default_factory=dict)
    # When set, only the tracks made within regions of these names are
    # analyzed, and a bundle whose tracks have none is refused: what a
    # batch from a template analyzed within regions asks for
    # (`batch.template_region_classes`). None: every track.
    region_classes: Optional[list[str]] = None

    def __post_init__(self):
        self.region_classes = list(self.region_classes) if self.region_classes else None
        self.spatial_n_classes = int(self.spatial_n_classes) if self.spatial_n_classes else None
        self.msd_window  # validates
        fbm_options(self.min_frames, grid=self.alpha_D_grid), joint_grid(self.alpha_D_grid)  # validate
        self.spatial_options()

    @property
    def msd_window(self) -> MSDWindow:
        return MSDWindow(self.msd_max_lag, self.msd_alpha_max_lag, self.msd_lag_fraction, self.msd_alpha_lag_fraction)

    @classmethod
    def names(cls) -> set[str]:
        return {f.name for f in fields(cls)}

    def spatial_options(self):
        """The spatial run's `SpatialOptions`; raises ValueError for bad ones."""
        return spatial_options(self.spatial_n_classes, self.spatial_shuffles)

    def options(self):
        """The run's `GridPostOptions`; raises ValueError for a bad grid."""
        return posterior_options(self.min_frames, self.grid)


def settings_from_summary(summary: dict) -> dict:
    """`DiffusionSettings` keyword arguments from a saved
    `diffusion_summary.json` -- the settings one movie was analyzed with
    in the widget. Not its exposure, which belongs to that movie."""
    record = summary.get("tracks_summary_filters") or {}
    spatial = (summary.get("spatial") or {}).get("options") or {}
    out = {
        "min_frames": summary.get("min_frames"),
        # Only the D grid: a summary saved with the alpha posterior also
        # records alpha's grid, which no run here has any more.
        "grid": {k: v for k, v in summary["grid"].items() if k in GRID_FIELDS} if summary.get("grid") else None,
        **{k: v for k, v in (summary.get("msd") or {}).items() if k.startswith("msd_")},
        "alpha_D_tau_ref_s": (summary.get("alpha_D") or {}).get("tau_ref_s"),
        "alpha_D_grid": (summary.get("alpha_D") or {}).get("grid"),
        "spatial": True if summary.get("spatial") else None,
        # The number of classes when it was set (the widget's *classes*), so every movie of a batch is split
        # into as many; None when the template took its suggested number, and then each movie takes its own.
        "spatial_n_classes": spatial.get("n_classes"),
        "spatial_shuffles": spatial.get("n_shuffles"),
        "min_track_length": record.get("min_track_length"),
        "filters": (
            {col: tuple(bounds) for col, bounds in record["ranges"].items()}
            if record.get("ranges")
            else None
        ),
        # Set by a batch from a template analyzed within regions; the widget's own save has none.
        "region_classes": summary.get("region_classes"),
    }
    return {key: value for key, value in out.items() if value is not None}


# The Tracks layer's own `data` columns (see `viewer._tracks_layer_arrays`).
_TRACK_DATA_COLUMNS = ("track_id", "frame", "y", "x")


def bundle_track_table(
    tracks_df: pl.DataFrame, pixel_size_um: float, dt_s: float, regions: Optional[Regions]
) -> pl.DataFrame:
    """The per-vertex table the widget reads off the bundle's "tracks"
    layer (`DiffusionAnalysisWidget._layer_track_table`): the vertices,
    every numeric per-vertex property (`viewer.add_tracks_layer` puts
    `track_features_df`'s columns there), and `region_class` named from
    the bundle's regions."""
    feat = track_features_df(tracks_df, pixel_size_um, dt_s)
    props = [
        col
        for col, dtype in feat.schema.items()
        if col not in _TRACK_DATA_COLUMNS and (dtype.is_numeric() or dtype == pl.Boolean)
    ]
    table = feat.select(
        pl.col("track_id").cast(pl.Int64),
        pl.col("frame").cast(pl.Int64),
        pl.col("y").cast(pl.Float64),
        pl.col("x").cast(pl.Float64),
        *props,
    )
    classes = region_classes(regions)
    if "region" in table.columns and classes:
        lookup = pl.DataFrame(
            {"region": list(classes), "region_class": list(classes.values())},
            schema={"region": table.schema["region"], "region_class": pl.Utf8},
        )
        table = table.join(lookup, on="region", how="left", maintain_order="left")
    return table


def run_exposure(exposure_s: Optional[float], dt_s: float) -> float:
    """The exposure to run with -- the widget's rule
    (`_AcquisitionRow._exposure_for_run`): required, and at most the frame
    interval, a hair over being read as equal to it."""
    if exposure_s is None:
        raise ValueError(
            "no camera exposure recorded for this bundle -- set `exposure_s` in "
            "[diffusion] (or on its [[inputs]] entry)"
        )
    if exposure_s > dt_s * (1 + EXPOSURE_CLAMP_FRACTION):
        raise ValueError(f"exposure {exposure_s} s is longer than the frame interval {dt_s} s")
    return min(exposure_s, dt_s)


def tracks_within(tracks_df: pl.DataFrame, regions: Optional[Regions], region_classes: list[str]) -> pl.DataFrame:
    """The rows of `tracks_df` made within the bundle's regions named in
    `region_classes`. Raises ValueError unless the bundle has a region of
    each name: its tracks were then made somewhere else."""
    names = set(region_classes)
    labels = [label for label, region in (regions.table if regions else {}).items() if region.class_ in names]
    missing = missing_classes((regions.table[label].class_ for label in labels), region_classes)
    if missing or "region" not in tracks_df.columns:
        raise ValueError(
            f"its tracks were not made within a region named {quoted(missing or region_classes)} "
            "-- run detect + track on it first"
        )
    return tracks_df.filter(pl.col("region").is_in(labels))


@dataclass
class _BundleTracks:
    """A bundle's tracks as a run reads them, and the acquisition it runs with."""

    track_points: pl.DataFrame  # `bundle_track_table`'s
    diffkit_tracks: pl.DataFrame  # `tracks_to_diffusionkit_df`'s
    manifest: dict
    pixel_size_um: float
    dt_s: float
    exposure_s: float
    units_known: bool


def _bundle_tracks(result_dir: Path, settings: DiffusionSettings) -> _BundleTracks:
    """What `analyze_bundle` runs on; raises ValueError for a bundle it can't run on."""
    _points, tracks_df, manifest, _labels, regions = load_result(result_dir)
    if tracks_df.height == 0 or "track_id" not in tracks_df.columns:
        raise ValueError("the bundle has no tracks")
    if "se_x" not in tracks_df.columns or "se_y" not in tracks_df.columns:
        raise ValueError("the tracks have no se_x/se_y (localization error) columns")
    if settings.region_classes:
        tracks_df = tracks_within(tracks_df, regions, settings.region_classes)
        if tracks_df.height == 0:
            raise ValueError(f"the bundle has no tracks within {quoted(settings.region_classes)}")

    params = manifest.get("params", {})
    units = layer_units_metadata(
        params.get("pixel_size_um"), params.get("dt_s"), result_dir, params.get("exposure_s")
    )
    pixel_size_um, dt_s = units["pixel_size_um"], units["dt_s"]
    exposure_s = run_exposure(
        settings.exposure_s if settings.exposure_s is not None else units["exposure_s"], dt_s
    )
    track_points = bundle_track_table(tracks_df, pixel_size_um, dt_s, regions)
    diffkit_tracks = tracks_to_diffusionkit_df(track_points, pixel_size_um, dt_s)
    return _BundleTracks(
        track_points, diffkit_tracks, manifest, pixel_size_um, dt_s, exposure_s, units["units_known"]
    )


def comparable(settings: DiffusionSettings) -> DiffusionSettings:
    """`settings` as an analysis saved with them records them (`settings_from_summary` of its summary): the
    grids with their defaults filled in, the MSD window by the settings that set it. Two settings that run the
    same analysis compare equal so, whether a default was left out or written in."""
    out = replace(
        settings,
        grid={name: getattr(settings.options(), name) for name in GRID_FIELDS},
        alpha_D_grid={**FBM_GRID_DEFAULTS, **settings.alpha_D_grid} if settings.alpha_D_tau_ref_s is not None else {},
    )
    if settings.msd_lag_fraction is not None:
        return replace(out, msd_max_lag=MSD_MAX_LAG, msd_alpha_max_lag=MSD_ALPHA_MAX_LAG)
    return replace(out, msd_alpha_lag_fraction=MSD_ALPHA_LAG_FRACTION)


def analysis_is_current(result_dir: str | Path, settings: DiffusionSettings) -> bool:
    """Whether the analysis saved in `result_dir` is already the one
    `analyze_bundle` would write with `settings` (a template's): the same
    settings and exposure, fitted on the bundle's tracks as they are now
    (`diffusion.tracks_fingerprint`). A set number of spatial classes is
    compared like any setting (a bundle that chose its own number is not
    current for a template that set one); the package versions are not."""
    result_dir = Path(result_dir)
    saved = load_diffusion_summary(result_dir)
    if saved is None or not all((result_dir / name).exists() for name in (TRACKS_SUMMARY_FILENAME, LOGLIK_D_FILENAME)):
        return False
    try:
        was = DiffusionSettings(**settings_from_summary(saved))
        if comparable(replace(was, exposure_s=settings.exposure_s)) != comparable(settings):
            return False
        bundle = _bundle_tracks(result_dir, settings)
        # Either arc-length layout of a 1D bundle (`diffusion.saved_layouts`).
        layouts = [bundle.diffkit_tracks, *saved_layouts(bundle.track_points, result_dir, bundle.pixel_size_um,
                                                         bundle.dt_s)]
        return (
            math.isclose(saved["exposure_s"], bundle.exposure_s)
            and math.isclose(saved["dt_s"], bundle.dt_s)
            and saved.get("tracks_sha256") in {tracks_fingerprint(table) for table in layouts}
        )
    except (OSError, TypeError, ValueError, KeyError):
        # Unreadable, or a bundle this run could not use: not current.
        return False


@dataclass
class BundleReport:
    n_tracks: int
    n_fitted: int
    n_passing: int
    exposure_s: float
    units_known: bool
    pixel_size_um: float
    dt_s: float


def analyze_bundle(
    result_dir: str | Path,
    settings: DiffusionSettings,
    *,
    progress: Optional[Callable[[int, int], None]] = None,
) -> BundleReport:
    """Run the grid posteriors over one bundle's tracks and save the
    analysis into it (`results.write_diffusion_results`). With
    `settings.region_classes`, over the tracks within regions of those
    names only."""
    if settings.alpha_D_tau_ref_s is not None:
        fbm_options(settings.min_frames, settings.alpha_D_tau_ref_s)  # validates before any work
    result_dir = Path(result_dir)
    bundle = _bundle_tracks(result_dir, settings)
    track_points, diffkit_tracks, manifest = bundle.track_points, bundle.diffkit_tracks, bundle.manifest
    pixel_size_um, dt_s, exposure_s = bundle.pixel_size_um, bundle.dt_s, bundle.exposure_s
    base, _hideable = base_track_table(diffkit_tracks, track_points)

    acquisition = Acquisition(dt_s=dt_s, exposure_s=exposure_s)
    analysis = analyze_posteriors(diffkit_tracks, acquisition, settings.options(), progress=progress)
    msd = msd_track_table(msd_fits_blur_free(diffkit_tracks, dt_s, settings.min_frames, settings.msd_window))
    results = posterior_results_table(analysis, msd)
    fbm = None
    if settings.alpha_D_tau_ref_s is not None:
        grid = settings.alpha_D_grid
        fbm = analyze_fbm(diffkit_tracks, acquisition, fbm_options(settings.min_frames, settings.alpha_D_tau_ref_s, grid),
                          joint=joint_grid(grid), progress=progress)
        results = results.join(fbm.columns(), on="track_id", how="left")

    joined = base.join(results, on="track_id", how="left")
    ids = passing_track_ids(joined, settings.min_track_length, settings.filters)
    by_class = region_class_groups(base, ids)
    spatial = None
    if settings.spatial:
        spatial = analyze_spatial(analysis, base, pixel_size_um, ids, settings.spatial_options())
        results = results.join(spatial_columns(spatial), on="track_id", how="left")
    table = tracks_summary_table(
        base, results, result_id=result_dir.name, pixel_size_um=pixel_size_um, passing_ids=ids
    )
    summary, tables = analysis_outputs(
        analysis, fbm, spatial, ids, by_class, msd=settings.msd_window, result_id=result_dir.name,
        pixel_size_um=pixel_size_um, frame_shape_px=frame_shape_px(result_dir, manifest),
        path_network=bundle_network(result_dir),
    )
    summary["tracks_summary_filters"] = filter_record(settings.min_track_length, settings.filters)
    if settings.region_classes:
        # Only these regions' tracks were analyzed (`tracks_within`).
        summary["region_classes"] = list(settings.region_classes)
    import diffusionkit
    import napari_gemscape2

    summary["packages"] = package_provenance(diffusionkit, napari_gemscape2)
    write_diffusion_results(result_dir, tracks_summary=table, summary=summary, **tables)
    return BundleReport(
        n_tracks=base.height,
        n_fitted=len(analysis.fitted_ids),
        n_passing=base.height if ids is None else len(ids),
        exposure_s=exposure_s,
        units_known=bundle.units_known,
        pixel_size_um=pixel_size_um,
        dt_s=dt_s,
    )
