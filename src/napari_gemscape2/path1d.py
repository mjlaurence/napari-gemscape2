"""Diffusion in 1D along a path: a dendrite traced on a second image, and the tracks projected onto it.

The experiment is two files: the particle movie, analyzed as in 2D, and an image of the path the particles
move along (a dendrite's red channel, say). The path image is enhanced and thresholded once
(`enhance_path_image`: CLAHE, a Meijering ridge filter, Sauvola's local threshold), the dendrites are painted
over by hand as regions on a Labels layer, and inside each painted region the dendrite is traced
(`fit_path_network`). The default tracer (`napari_gemscape2.path_trace`) reads the threshold's skeleton as a
graph of branches and junctions, bridges short straight gaps, chains branches straight through junctions into
strands and centres each strand on Gaussians fitted across the dendrite; the other ("centerline") is the
`gems_pvddendrites_workflow.py` pipeline, a smoothing spline through each connected piece's strip centroids,
cut wherever it leaves the dendrite. Either way a network is a list of *segments*, each a polyline with its
arc length. A region the threshold finds nothing in falls back to the painted pixels themselves, and segments
too short to project onto are dropped.

Tracks are linked in 2D as always, then each track is put on one segment -- the one most of its points are
nearest -- and every point gets its arc length `s` along it (`project_tracks`, after `spline_projection.py`,
continuous rather than snapped to the nearest spline sample), the localization SD along the local tangent,
and its distance off the spline. Those are the `PATH_COLUMNS`, carried on the track table beside the 2D
coordinates; a bundle keeps the raw 2D tracks in `tracks.parquet` and these in `tracks_1d.parquet`
(`results.write_result`).

Downstream, `diffusion.tracks_to_diffusionkit_df` sees the path columns and hands diffusionkit a 1D table:
`x_um` is the arc length, and the second axis is made uninformative -- `y_um` is constant and its
localization SD `UNINFORMATIVE_SD_UM` is so large that its displacements carry no information about D, alpha
or K (their likelihood terms are constant on any grid to ~1e-9 nats). Every diffusionkit likelihood is a sum
of independent per-axis terms, so what is left is exactly the 1D likelihood. Three things read the SDs
directly rather than through a likelihood and are corrected where they are used: the localization floors
(`localization_floor_1d`), the MSD fits (`msd_view` hands those both axes as copies of the path coordinate,
which gives the 1D D and alpha with diffusionkit's 2D MSD = 4 D tau convention), and the Potts graph, whose
positions are the tracks' arc lengths (`spatial.positions_um`), so neighbours are along the path.

Each point's signed offset across the path is kept too (`path_n_px`, and its SD across, `path_ne_px`), which
the 1D table carries as `n_um`/`sigma_n_um`: `across_view` turns it into a 1D table of its own, so the MSD tab
can show the MSD across the path beside the MSD along it -- a particle confined to the dendrite's width has
an across-path MSD that levels off.

Kymographs (`segment_kymograph`) sample the particle movie along each segment, the brightest pixel across a
band around the spline, one row per frame.

Files: the movie's mask folder (`results/<movie>/`) holds `path.json` (which path image, and the settings) and
`splines.h5` beside the mask; a results bundle made in 1D also gets `splines.h5` (the network its tracks were
projected onto), `splines.png`, `tracks_1d.parquet` and `kymographs/`.
"""

from __future__ import annotations

import copy
import json
import re
from dataclasses import asdict, dataclass, field, fields
from difflib import SequenceMatcher
from pathlib import Path
from typing import Iterable, Optional

import numpy as np
import polars as pl

from napari_gemscape2.regions import Regions
from napari_gemscape2.results import atomic_path, write_csv, write_json, write_tif

# --- files ---------------------------------------------------------------

PATH_FILENAME = "path.json"
SPLINES_FILENAME = "splines.h5"
SPLINES_PLOT_FILENAME = "splines.png"
TRACKS_1D_FILENAME = "tracks_1d.parquet"
KYMOGRAPH_DIRNAME = "kymographs"
KYMOGRAPH_INDEX_FILENAME = "kymographs.csv"

# --- the track table's path columns ---------------------------------------

# Per vertex: the segment the track was put on, its arc length along the whole network (each segment offset
# past the one before, `PathSettings.segment_gap_px` apart) and along its own segment, the localization SD
# along the local tangent, the distance off the spline, and the signed offset across it (`ACROSS_COLUMNS`:
# along the normal (-t_y, t_x), one side of the segment positive throughout) with the localization SD across. All in px, like `x`/`y`.
# Bundles saved before the across columns existed have the first five only.
ACROSS_COLUMNS = ("path_n_px", "path_ne_px")
PATH_COLUMNS = ("path_segment", "path_s_px", "path_s_local_px", "path_se_px", "path_dist_px", *ACROSS_COLUMNS)
PATH_SCHEMA = {
    "path_segment": pl.Int32,
    "path_s_px": pl.Float64,
    "path_s_local_px": pl.Float64,
    "path_se_px": pl.Float64,
    "path_dist_px": pl.Float64,
    "path_n_px": pl.Float64,
    "path_ne_px": pl.Float64,
}
# Written to `tracks_1d.parquet` only: the step along the path from the previous frame (null at a track's
# start) -- `spline_projection.py`'s `d_spline`.
STEP_COLUMN = "path_ds_px"

# The localization SD (um) given the second, uninformative axis of a 1D table. Its displacements are 0, so each
# of its likelihood terms is -1/2 ln(D a + 2 s^2): with s = 1e6 um that moves by under 1e-12 relative across
# any D grid, i.e. it is a constant.
UNINFORMATIVE_SD_UM = 1.0e6


def is_1d_table(tracks: pl.DataFrame) -> bool:
    """Whether a `diffusion.tracks_to_diffusionkit_df` table is a 1D one (its y axis made uninformative)."""
    if tracks.height == 0 or "sigma_y_um" not in tracks.columns:
        return False
    low = tracks["sigma_y_um"].min()
    return low is not None and low >= UNINFORMATIVE_SD_UM / 10


def has_path_columns(table: pl.DataFrame) -> bool:
    return "path_s_px" in table.columns and "path_se_px" in table.columns


def has_across_columns(table: pl.DataFrame) -> bool:
    """Whether a projected track table carries the offset across the path (`ACROSS_COLUMNS`)."""
    return set(ACROSS_COLUMNS) <= set(table.columns)


def across_view(tracks: pl.DataFrame) -> Optional[pl.DataFrame]:
    """A 1D diffusionkit table turned across the path: its coordinate the signed offset off the spline
    (`n_um`) with the SD across (`sigma_n_um`), the second axis still the uninformative one. Everything that
    reads a 1D table (`msd_view`, the MSD fits and panels) then gives the MSD across the path, the
    projection of each displacement onto the path's normal. None when the table is not 1D or predates the
    across columns."""
    if not is_1d_table(tracks) or not {"n_um", "sigma_n_um"} <= set(tracks.columns):
        return None
    return tracks.with_columns(pl.col("n_um").alias("x_um"), pl.col("sigma_n_um").alias("sigma_x_um"))


def msd_view(tracks: pl.DataFrame) -> pl.DataFrame:
    """The table diffusionkit's MSD estimators should see: unchanged for 2D, and for 1D both axes a copy of
    the path coordinate with its own SD. diffusionkit sums the MSD over the two axes and fits MSD = 4 D tau
    (+ offset), so two copies of a 1D track give 2 x (2 D tau) and the fitted D is the 1D D; alpha is
    unchanged and K likewise comes out as the 1D one (MSD_1D = 2 K tau^alpha). The curve itself is twice the
    1D MSD (`diffusion.msd_track_panel` halves it to show)."""
    if not is_1d_table(tracks):
        return tracks
    return tracks.with_columns(pl.col("x_um").alias("y_um"), pl.col("sigma_x_um").alias("sigma_y_um"))


def localization_floor_1d(tracks: pl.DataFrame, tau_s: float) -> pl.DataFrame:
    """`track_id`, `floor_um2_s`: each track's localization floor in 1D -- its mean squared SD along the path
    over `tau_s` (diffusionkit's own floors average both axes' SDs, and the second axis of a 1D table is the
    uninformative one). `tau_s` is dt - exposure/3 for the D floor, tau_ref for the D_ref floor."""
    return tracks.group_by("track_id").agg((pl.col("sigma_x_um") ** 2).mean().alias("_var")).select(
        pl.col("track_id").cast(pl.Int64), (pl.col("_var") / tau_s).alias("floor_um2_s")
    )


# --- settings ---------------------------------------------------------------


@dataclass
class PathSettings:
    """How the path is found and used -- `gems_pvddendrites_workflow.py`'s knobs, with its batch run's values.
    Recorded in `path.json` and each bundle's manifest (`params.path_1d.settings`), so a batch from a template
    fits and projects every movie the same way."""

    # Meijering ridge filter scales (px), `range(sigma_min, sigma_max + 1)`.
    meijering_sigma_min: int = 1
    meijering_sigma_max: int = 9
    # Sauvola's local threshold on the ridge response.
    sauvola_window: int = 51
    sauvola_k: float = 0.1
    # Pixels must also clear this percentile of the ridge response: it keeps Sauvola off flat background.
    ridge_percentile: float = 70.0
    # Connected pieces outside this area range (px) are dropped (speckle; puncta and autofluorescence).
    min_object_px: int = 75
    max_object_px: int = 50000
    # How the dendrite is traced in each painted region: "skeleton" (`napari_gemscape2.path_trace`: a skeleton
    # graph, short gaps bridged, centred to sub-pixel accuracy) or "centerline" (`gems_pvddendrites_workflow.py`'s
    # strip centroids along each piece's longer axis and a smoothing spline through them).
    tracer: str = "skeleton"
    # skeleton: end branches shorter than this (px) are spurs, isolated pieces shorter than `min_piece_px` noise.
    spur_px: float = 25.0
    min_piece_px: float = 20.0
    # skeleton: gaps bridged only when short, straight, continuing the pieces either side, and brighter than
    # the background beside them (`path_trace.bridge_ok`). `max_bridge_px` 0 bridges nothing.
    max_bridge_px: float = 60.0
    max_bridge_tortuosity: float = 1.15
    max_bridge_angle_deg: float = 35.0
    max_side_join_angle_deg: float = 20.0
    bridge_min_snr: float = 3.0
    # skeleton: centre each point on a Gaussian fitted across the dendrite, over +/- this many px.
    refine: bool = True
    profile_half_px: float = 6.0
    # centerline: strip centroids along the piece's longer axis, then a smoothing spline through them.
    n_bins: int = 100
    spline_smoothing: float = 500.0
    n_spline_points: int = 1000
    # centerline: the spline is cut where it strays farther than this (px) from the dendrite's pixels.
    gap_threshold_px: float = 1.0
    # Segments shorter than this (px) are dropped: too short to project a track onto.
    min_segment_px: float = 3.0
    # Where the threshold finds nothing in a painted region, trace the painted pixels themselves.
    fallback_to_mask: bool = True
    # Kymographs: the band across the spline (px) whose brightest pixel each column shows.
    kymograph_band_px: int = 5
    # Arc length left between consecutive segments in the network-wide coordinate `path_s_px` (px).
    segment_gap_px: float = 100.0

    def record(self) -> dict:
        return asdict(self)

    @classmethod
    def from_record(cls, record: Optional[dict]) -> "PathSettings":
        known = {f.name for f in fields(cls)}
        return cls(**{k: v for k, v in (record or {}).items() if k in known})

    @property
    def meijering_sigmas(self) -> range:
        return range(int(self.meijering_sigma_min), int(self.meijering_sigma_max) + 1)

    # What changes the threshold, as against only the splines fitted on it.
    def enhancement_key(self) -> tuple:
        return (self.meijering_sigma_min, self.meijering_sigma_max, self.sauvola_window, self.sauvola_k,
                self.ridge_percentile, self.min_object_px, self.max_object_px)


# --- the path image -----------------------------------------------------------


def load_path_image(path: str | Path) -> np.ndarray:
    """The path image as one (H, W) float frame: the file's first channel and plane, its frames (if it has
    several) max-projected."""
    from napari_gemscape2.io_formats import load_stack

    stack, _metadata = load_stack(Path(path))
    image = np.asarray(stack, dtype=float)
    return image.max(axis=0) if image.ndim == 3 else image


def _normalize_name(stem: str) -> str:
    """`gems_pvddendrites_workflow.normalize_name`: a stem with its channel and numbering suffixes stripped."""
    s = stem.lower()
    for suffix in (".ome",):
        if s.endswith(suffix):
            s = s[: -len(suffix)]
    s = re.sub(r"_?red$", "", s)
    s = re.sub(r"_+\d{4}$", "", s)
    s = re.sub(r"_+$", "", s)
    return s


def find_matching_path_image(movie_path: str | Path, candidates: Optional[Iterable[Path]] = None) -> Optional[Path]:
    """The path image recorded beside `movie_path`, by name -- `gems_pvddendrites_workflow.find_matching_nd2`:
    a `*red*` file whose name matches the movie's once channel and numbering suffixes are stripped, else one
    that one name is a prefix of, else a close fuzzy match (similarity > 0.9). None when there is none."""
    from napari_gemscape2.io_formats import SUPPORTED_SUFFIXES

    movie_path = Path(movie_path)
    if candidates is None:
        candidates = [
            p for p in movie_path.parent.iterdir()
            if p.is_file() and not p.name.startswith(".") and p.suffix.lower() in SUPPORTED_SUFFIXES
        ]
    candidates = [Path(p) for p in candidates if Path(p) != movie_path and "red" in Path(p).stem.lower()]
    target = _normalize_name(movie_path.stem)
    names = [(p, _normalize_name(p.stem)) for p in sorted(candidates)]
    for p, name in names:
        if name == target:
            return p
    for p, name in names:
        if name and (name.startswith(target) or target.startswith(name)):
            return p
    best, best_score = None, 0.0
    for p, name in names:
        score = SequenceMatcher(None, target, name).ratio()
        if score > best_score:
            best, best_score = p, score
    return best if best_score > 0.9 else None


@dataclass
class PathEnhancement:
    """The path image, its CLAHE, ridge response and dendrite threshold: computed once per image and settings
    (the slow part), then reused for every mask painted on it."""

    image: np.ndarray       # (H, W) as loaded
    equalized: np.ndarray   # CLAHE, in [0, 1]
    binary: np.ndarray      # (H, W) bool: the thresholded dendrites
    key: tuple = ()         # `PathSettings.enhancement_key` it was made with
    ridge: Optional[np.ndarray] = None  # `path_trace.bridging_ridge(image)`, made the first time a gap is bridged

    def bridging_ridge(self) -> np.ndarray:
        if self.ridge is None:
            from napari_gemscape2.path_trace import bridging_ridge

            self.ridge = bridging_ridge(self.image)
        return self.ridge


def enhance_path_image(image: np.ndarray, settings: PathSettings = PathSettings()) -> PathEnhancement:
    """`process_single_file`'s image processing: CLAHE, the Meijering ridge filter (bright ridges), Sauvola's
    local threshold on it, also above a low percentile of the ridge response, then pieces outside the area
    range dropped."""
    from skimage import exposure
    from skimage.filters import meijering, threshold_sauvola
    from skimage.measure import label

    image = np.asarray(image, dtype=float)
    lo, hi = np.percentile(image, [0.0, 100.0])
    scaled = (image - lo) / (hi - lo) if hi > lo else np.zeros_like(image)
    equalized = exposure.equalize_adapthist(scaled, clip_limit=0.03)
    enhanced = meijering(equalized, sigmas=settings.meijering_sigmas, black_ridges=False)
    window = int(settings.sauvola_window) | 1  # odd
    binary = enhanced > threshold_sauvola(enhanced, window_size=window, k=settings.sauvola_k)
    binary &= enhanced > np.percentile(enhanced, settings.ridge_percentile)
    labeled = label(binary)
    areas = np.bincount(labeled.ravel())
    keep = (areas >= settings.min_object_px) & (areas < settings.max_object_px)
    keep[0] = False
    return PathEnhancement(image, equalized, keep[labeled], settings.enhancement_key())


# --- the network ----------------------------------------------------------------


@dataclass
class PathSegment:
    """One piece of spline: a polyline (px) in one painted region, with its arc length and unit tangents."""

    segment_id: int
    x: np.ndarray
    y: np.ndarray
    region: int = 0
    region_class: Optional[str] = None
    component: int = 0
    # Where it starts on the network-wide arc length `path_s_px`.
    s0: float = 0.0
    # Per point (skeleton tracer): on a bridged gap, and the dendrite's FWHM there (px, nan where unmeasured).
    bridged: Optional[np.ndarray] = None
    width_px: Optional[np.ndarray] = None

    def __post_init__(self) -> None:
        self.x = np.asarray(self.x, dtype=float)
        self.y = np.asarray(self.y, dtype=float)
        n = len(self.x)
        self.bridged = np.zeros(n, bool) if self.bridged is None else np.asarray(self.bridged, dtype=bool)
        self.width_px = np.full(n, np.nan) if self.width_px is None else np.asarray(self.width_px, dtype=float)
        pts = self.points
        ds = np.sqrt((np.diff(pts, axis=0) ** 2).sum(axis=1))
        self.s = np.concatenate([[0.0], np.cumsum(ds)])
        tang = np.gradient(pts, axis=0) if len(pts) > 1 else np.array([[1.0, 0.0]])
        norm = np.linalg.norm(tang, axis=1, keepdims=True)
        self.tangent = tang / np.where(norm == 0, 1.0, norm)

    @property
    def points(self) -> np.ndarray:
        """(n, 2) as (x, y)."""
        return np.column_stack([self.x, self.y])

    @property
    def length_px(self) -> float:
        return float(self.s[-1])

    @property
    def bridged_px(self) -> float:
        """How much of its length lies on bridged gaps."""
        if not self.bridged.any() or len(self.s) < 2:
            return 0.0
        step = np.diff(self.s)
        return float(step[self.bridged[1:] & self.bridged[:-1]].sum())

    def bridged_runs(self) -> list[np.ndarray]:
        """Its bridged stretches, each (n, 2) as (y, x)."""
        runs, start = [], None
        for i, on in enumerate(np.r_[self.bridged, False]):
            if on and start is None:
                start = i
            elif not on and start is not None:
                if i - start >= 2:
                    runs.append(np.column_stack([self.y[start:i], self.x[start:i]]))
                start = None
        return runs


@dataclass
class PathComponent:
    """One connected piece of dendrite inside a painted region, and the spline fitted to it (what
    `splines.h5` keeps per `component_<n>` group, as `gems_pvddendrites_workflow.py` wrote it)."""

    index: int
    region: int
    region_class: Optional[str]
    area_px: int
    axis: str
    cx: np.ndarray
    cy: np.ndarray
    x_spline: np.ndarray
    y_spline: np.ndarray
    segment_ids: list[int] = field(default_factory=list)
    # Fitted on the painted pixels, the threshold having found nothing there (`PathSettings.fallback_to_mask`).
    from_mask: bool = False


@dataclass
class PathJunction:
    """A branch point (skeleton tracer): where it is (px), and the segments that meet there."""

    x: float
    y: float
    region: int
    segment_ids: list[int] = field(default_factory=list)


@dataclass
class PathNetwork:
    """Every segment of the path, in order, each offset on the network-wide arc length."""

    segments: list[PathSegment] = field(default_factory=list)
    components: list[PathComponent] = field(default_factory=list)
    frame_shape: Optional[tuple[int, int]] = None
    settings: PathSettings = field(default_factory=PathSettings)
    source: Optional[str] = None  # the path image it was fitted on
    junctions: list[PathJunction] = field(default_factory=list)

    def __post_init__(self) -> None:
        self.place()

    def place(self) -> None:
        """Lay the segments end to end on `path_s_px`, `settings.segment_gap_px` apart."""
        s0 = 0.0
        for seg in self.segments:
            seg.s0 = s0
            s0 += seg.length_px + float(self.settings.segment_gap_px)

    def __len__(self) -> int:
        return len(self.segments)

    @property
    def total_length_px(self) -> float:
        return float(sum(seg.length_px for seg in self.segments))

    def segment(self, segment_id: int) -> PathSegment:
        for seg in self.segments:
            if seg.segment_id == segment_id:
                return seg
        raise KeyError(segment_id)

    def within(self, region_labels: Iterable[int]) -> "PathNetwork":
        """The segments in the regions `region_labels` (a bundle of one region's results keeps its own), with
        their ids, laid out from zero (`place`): a region's arc lengths depend on its own splines only, not on
        how many segments the movie's other regions have before it -- tracing another region must not move
        this one's tracks along the path, or make its saved analysis look stale."""
        keep = set(int(v) for v in region_labels)
        out = PathNetwork.__new__(PathNetwork)
        out.segments = [copy.copy(seg) for seg in self.segments if seg.region in keep]
        out.components = [c for c in self.components if c.region in keep]
        out.junctions = [j for j in self.junctions if j.region in keep]
        out.frame_shape, out.settings, out.source = self.frame_shape, self.settings, self.source
        out.place()
        return out

    @property
    def bridged_px(self) -> float:
        return float(sum(seg.bridged_px for seg in self.segments))

    @property
    def n_bridges(self) -> int:
        return sum(len(seg.bridged_runs()) for seg in self.segments)

    def record(self, pixel_size_um: Optional[float] = None) -> dict:
        """What a manifest records of it (`params.path_1d`)."""
        out = {
            "source_path_image": self.source,
            "settings": self.settings.record(),
            "n_segments": len(self.segments),
            "total_length_px": self.total_length_px,
            "bridged_px": self.bridged_px,
            "n_junctions": len(self.junctions),
            "segments": [
                {"segment_id": s.segment_id, "region": s.region, "region_class": s.region_class,
                 "length_px": s.length_px, "s0_px": s.s0, "bridged_px": s.bridged_px,
                 "median_width_px": _nanmedian(s.width_px)}
                for s in self.segments
            ],
        }
        if pixel_size_um:
            out["total_length_um"] = self.total_length_px * pixel_size_um
        return out

    def shapes(self) -> list[np.ndarray]:
        """Each segment as a napari path, (n, 2) in (y, x)."""
        return [np.column_stack([seg.y, seg.x]) for seg in self.segments]

    def bridged_shapes(self) -> list[np.ndarray]:
        """Every bridged stretch as a napari path, (n, 2) in (y, x)."""
        return [run for seg in self.segments for run in seg.bridged_runs()]


def _nanmedian(values: np.ndarray) -> Optional[float]:
    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]
    return float(np.median(values)) if values.size else None


def _centerline_from_mask(mask: np.ndarray, n_bins: int, axis: str) -> tuple[np.ndarray, np.ndarray]:
    """`gems_pvddendrites_workflow.centerline_from_mask`: centroids of strips across the sweep axis."""
    rows, cols = np.where(mask)
    if rows.size == 0:
        return np.array([]), np.array([])
    along, across = (cols, rows) if axis == "x" else (rows, cols)
    bins = np.linspace(along.min(), along.max(), n_bins)
    centers_along, centers_across = [], []
    for lo, hi in zip(bins[:-1], bins[1:]):
        inside = (along >= lo) & (along < hi)
        if inside.sum() > 3:
            centers_along.append((lo + hi) / 2)
            centers_across.append(across[inside].mean())
    a, b = np.array(centers_along), np.array(centers_across)
    return (a, b) if axis == "x" else (b, a)


def _spline_segments(x_spline, y_spline, mask: np.ndarray, gap_threshold: float):
    """`gems_pvddendrites_workflow.mask_spline_to_segments`: the runs of spline points within `gap_threshold`
    px of the mask's pixels."""
    from scipy.spatial import cKDTree

    tree = cKDTree(np.column_stack(np.where(mask))[:, ::-1])  # (x, y)
    dists, _ = tree.query(np.column_stack([x_spline, y_spline]))
    on = dists < gap_threshold
    segments, start = [], None
    for i, inside in enumerate(on):
        if inside and start is None:
            start = i
        elif not inside and start is not None:
            segments.append((x_spline[start:i], y_spline[start:i]))
            start = None
    if start is not None:
        segments.append((x_spline[start:], y_spline[start:]))
    return segments


def _fit_component(comp_mask: np.ndarray, settings: PathSettings):
    """`(axis, cx, cy, x_spline, y_spline, segments)` for one connected piece, or None if it can't be fitted."""
    from scipy.interpolate import splev, splprep

    rows, cols = np.where(comp_mask)
    axis = "x" if (cols.max() - cols.min()) >= (rows.max() - rows.min()) else "y"
    cx, cy = _centerline_from_mask(comp_mask, settings.n_bins, axis)
    if cx.size >= 2:
        keep = np.r_[True, (np.diff(cx) != 0) | (np.diff(cy) != 0)]  # splprep rejects repeated points
        cx, cy = cx[keep], cy[keep]
    if cx.size < 4:
        return None
    try:
        tck, _u = splprep([cx, cy], s=settings.spline_smoothing, k=3)
        xs, ys = splev(np.linspace(0, 1, int(settings.n_spline_points)), tck)
    except Exception:
        return None
    xs, ys = np.asarray(xs), np.asarray(ys)
    return axis, cx, cy, xs, ys, _spline_segments(xs, ys, comp_mask, settings.gap_threshold_px)


def fit_path_network(
    enhancement: PathEnhancement,
    labels: Optional[np.ndarray],
    regions: Optional[Regions],
    settings: PathSettings = PathSettings(),
    source: Optional[str] = None,
    bridge_record: Optional[list] = None,
) -> PathNetwork:
    """The path within each painted region of `labels` (all of the thresholded image without labels, and then
    no gap is bridged). `settings.tracer` "skeleton" traces each region's dendrite as strands through its
    branch points (`path_trace.trace_region`; each strand a segment); "centerline" gives every connected piece
    of the threshold inside the region its own spline, cut into segments where it leaves the dendrite.
    `regions` names them (a segment carries its region's label and name); a region it marks as analyzed in 2D
    (`Regions.two_d_labels`) is not traced. `bridge_record` collects every gap the skeleton tracer considered
    bridging, judged."""
    binary = enhancement.binary
    if labels is not None and labels.shape != binary.shape:
        raise ValueError(f"the regions are {labels.shape}, but the path image is {binary.shape}")
    if settings.tracer not in ("skeleton", "centerline"):
        raise ValueError(f"unknown tracer {settings.tracer!r}: 'skeleton' or 'centerline'")
    two_d = regions.two_d_labels() if regions is not None and labels is not None else set()
    region_labels = [0] if labels is None else [int(v) for v in np.unique(labels) if v != 0 and int(v) not in two_d]
    segments: list[PathSegment] = []
    components: list[PathComponent] = []
    junctions: list[PathJunction] = []
    for region in region_labels:
        inside = np.ones_like(binary) if labels is None else labels == region
        name = regions.table[region].class_ if regions is not None and region in regions.table else None
        if settings.tracer == "skeleton":
            _trace_skeleton_region(enhancement, inside, region, name, settings, labels is not None,
                                   segments, components, junctions, bridge_record)
        else:
            _trace_centerline_region(binary, inside, region, name, settings, labels is not None, segments, components)
    network = PathNetwork(segments, components, tuple(binary.shape), settings, source)
    network.junctions = junctions
    return network


def _trace_skeleton_region(enhancement, inside, region, name, settings, painted, segments, components, junctions,
                           bridge_record) -> None:
    from dataclasses import replace

    from napari_gemscape2 import path_trace

    region_settings = settings if painted else replace(settings, max_bridge_px=0.0)
    traced = path_trace.trace_region(enhancement.binary, inside, enhancement.image, region_settings,
                                     ridge=enhancement.bridging_ridge, record=bridge_record)
    if not traced.strands and settings.fallback_to_mask and painted and inside.sum() >= 4:
        traced = path_trace.trace_region(inside, inside, enhancement.image, region_settings, from_mask=True)
    added = []
    for strand in traced.strands:
        y, x = strand.path[:, 0], strand.path[:, 1]
        seg = PathSegment(len(segments), x, y, region, name, len(components),
                          bridged=strand.bridged, width_px=strand.width_px)
        if len(x) < 2 or seg.length_px < settings.min_segment_px:
            continue
        comp = PathComponent(len(components), region, name, int(len(strand.raw)), "skeleton",
                             strand.raw[:, 1], strand.raw[:, 0], x, y, [seg.segment_id], from_mask=strand.from_mask)
        components.append(comp)
        segments.append(seg)
        added.append(seg)
    for jy, jx in traced.junctions:
        near = [seg.segment_id for seg in added
                if np.min(np.hypot(seg.x - jx, seg.y - jy)) <= path_trace._JUNCTION_SKIP_PX + 2]
        if len(near) >= 2:
            junctions.append(PathJunction(float(jx), float(jy), region, near))


def _trace_centerline_region(binary, inside, region, name, settings, painted, segments, components) -> None:
    from skimage.measure import label, regionprops

    pieces = [(r, False) for r in regionprops(label(binary & inside))]
    if not pieces and settings.fallback_to_mask and painted and inside.sum() >= 4:
        pieces = [(r, True) for r in regionprops(label(inside))]
    for prop, from_mask in pieces:
        comp_mask = np.zeros_like(binary)
        r0, c0, r1, c1 = prop.bbox
        comp_mask[r0:r1, c0:c1] = prop.image
        fitted = _fit_component(comp_mask, settings)
        if fitted is None:
            continue
        axis, cx, cy, xs, ys, pieces_xy = fitted
        comp = PathComponent(len(components), region, name, int(prop.area), axis, cx, cy, xs, ys,
                             from_mask=from_mask)
        for sx, sy in pieces_xy:
            seg = PathSegment(len(segments), sx, sy, region, name, comp.index)
            if len(sx) >= 2 and seg.length_px >= settings.min_segment_px:
                comp.segment_ids.append(seg.segment_id)
                segments.append(seg)
        components.append(comp)


# --- splines.h5 ----------------------------------------------------------------


def write_splines(path: str | Path, network: PathNetwork) -> None:
    """`splines.h5`, in `gems_pvddendrites_workflow.py`'s layout (`component_<n>/centerline`, `/spline`,
    `/segments/segment_<i>/x,y`), so `spline_projection.py` still reads it; plus each segment's network-wide
    id and offset, each component's region, and the settings."""
    import h5py

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    # The file closes before `atomic_path` renames it into place.
    with atomic_path(path) as tmp, h5py.File(tmp, "w") as hf:
        hf.attrs["source_path_image"] = network.source or ""
        hf.attrs["settings"] = json.dumps(network.settings.record())
        hf.attrs["n_components"] = len(network.components)
        if network.frame_shape is not None:
            hf.attrs["frame_shape"] = np.asarray(network.frame_shape, dtype=np.int64)
        by_id = {seg.segment_id: seg for seg in network.segments}
        for comp in network.components:
            grp = hf.create_group(f"component_{comp.index}")
            grp.attrs.update(area=comp.area_px, axis=comp.axis, n_segments=len(comp.segment_ids),
                             region=comp.region, region_class=comp.region_class or "", from_mask=comp.from_mask)
            grp.create_dataset("centerline/cx", data=comp.cx)
            grp.create_dataset("centerline/cy", data=comp.cy)
            grp.create_dataset("spline/x", data=comp.x_spline)
            grp.create_dataset("spline/y", data=comp.y_spline)
            segs = grp.create_group("segments")
            for i, segment_id in enumerate(comp.segment_ids):
                seg = by_id[segment_id]
                g = segs.create_group(f"segment_{i}")
                g.attrs.update(segment_id=seg.segment_id, s0_px=seg.s0)
                g.create_dataset("x", data=seg.x)
                g.create_dataset("y", data=seg.y)
                g.create_dataset("bridged", data=seg.bridged.astype(np.uint8))
                g.create_dataset("width_px", data=seg.width_px)
        if network.junctions:
            j = hf.create_group("junctions")
            j.create_dataset("x", data=np.array([jn.x for jn in network.junctions]))
            j.create_dataset("y", data=np.array([jn.y for jn in network.junctions]))
            j.create_dataset("region", data=np.array([jn.region for jn in network.junctions], dtype=np.int64))
            j.attrs["segment_ids"] = json.dumps([jn.segment_ids for jn in network.junctions])


def read_splines(path: str | Path, laid_out: bool = True) -> PathNetwork:
    """`write_splines`' file back as a network, segments in id order, laid out from zero (`PathNetwork.place`):
    what a network is always written with, except a region's saved before `PathNetwork.within` laid its own
    out -- see `lay_out_tracks`. `laid_out=False` keeps the offsets it was saved at."""
    import h5py

    with h5py.File(Path(path), "r") as hf:
        settings = PathSettings.from_record(json.loads(hf.attrs.get("settings", "{}") or "{}"))
        shape = tuple(int(v) for v in hf.attrs["frame_shape"]) if "frame_shape" in hf.attrs else None
        source = str(hf.attrs.get("source_path_image", "")) or None
        segments, components = [], []
        keys = sorted((k for k in hf.keys() if k.startswith("component_")), key=lambda k: int(k.split("_")[1]))
        for key in keys:
            grp = hf[key]
            region = int(grp.attrs.get("region", 0))
            name = str(grp.attrs.get("region_class", "")) or None
            comp = PathComponent(int(key.split("_")[1]), region, name, int(grp.attrs.get("area", 0)),
                                 str(grp.attrs.get("axis", "x")), grp["centerline/cx"][:], grp["centerline/cy"][:],
                                 grp["spline/x"][:], grp["spline/y"][:], from_mask=bool(grp.attrs.get("from_mask", False)))
            for skey in sorted(grp["segments"].keys(), key=lambda k: int(k.split("_")[1])):
                g = grp["segments"][skey]
                seg = PathSegment(int(g.attrs.get("segment_id", len(segments))), g["x"][:], g["y"][:], region, name,
                                  comp.index, float(g.attrs.get("s0_px", 0.0)),
                                  bridged=g["bridged"][:].astype(bool) if "bridged" in g else None,
                                  width_px=g["width_px"][:] if "width_px" in g else None)
                comp.segment_ids.append(seg.segment_id)
                segments.append(seg)
            components.append(comp)
        junctions = []
        if "junctions" in hf:
            j = hf["junctions"]
            ids = json.loads(j.attrs.get("segment_ids", "[]"))
            junctions = [PathJunction(float(x), float(y), int(r), list(map(int, s)))
                         for x, y, r, s in zip(j["x"][:], j["y"][:], j["region"][:], ids)]
    segments.sort(key=lambda s: s.segment_id)
    network = PathNetwork.__new__(PathNetwork)
    network.segments, network.components = segments, components
    network.frame_shape, network.settings, network.source = shape, settings, source
    network.junctions = junctions
    if laid_out:
        network.place()
    return network


def lay_out_tracks(tracks_df: pl.DataFrame, network: PathNetwork) -> pl.DataFrame:
    """`tracks_df`'s network-wide arc length `path_s_px` put back at `network`'s segment offsets: each point's
    segment's `s0` plus its arc length along that segment, `path_s_local_px` -- the sum `project_tracks`
    makes, so a table already at those offsets comes back bit for bit.

    A region's bundle saved while `PathNetwork.within` kept the movie-wide offsets has its tracks tens of µm
    along from where they were when its region was first traced and analyzed alone; laid out again from zero
    they are exactly where they were, and so is the fingerprint of its saved analysis. Every track sits on
    one segment, so its steps along the path -- all a fit sees -- are the same either way."""
    if not has_path_columns(tracks_df) or "path_s_local_px" not in tracks_df.columns or not network.segments:
        return tracks_df
    offsets = pl.DataFrame(
        {"path_segment": [seg.segment_id for seg in network.segments], "_s0": [float(seg.s0) for seg in network.segments]},
        schema={"path_segment": tracks_df.schema["path_segment"], "_s0": pl.Float64},
    )
    laid = tracks_df.join(offsets, on="path_segment", how="left", maintain_order="left")
    return laid.with_columns(
        pl.when(pl.col("_s0").is_not_null())
        .then(pl.col("_s0") + pl.col("path_s_local_px").cast(pl.Float64))
        .otherwise(pl.col("path_s_px"))
        .cast(tracks_df.schema["path_s_px"])
        .alias("path_s_px")
    ).drop("_s0")


# --- a movie's path, in its mask folder -------------------------------------------


def save_movie_path(
    mask_dir: str | Path, path_image: Optional[str | Path], settings: PathSettings, enabled: bool = True
) -> None:
    """`path.json`: which image the movie's path is traced on, the settings, and whether the movie is being
    analyzed in 1D (`enabled`; "restrict to 1D" switched off keeps the image chosen, for next time)."""
    mask_dir = Path(mask_dir)
    mask_dir.mkdir(parents=True, exist_ok=True)
    record = {
        "path_image": str(Path(path_image).resolve()) if path_image else None,
        "enabled": bool(enabled),
        "settings": settings.record(),
    }
    write_json(mask_dir / PATH_FILENAME, record)


def load_movie_path(mask_dir: str | Path) -> Optional[dict]:
    """`path.json` as `{"path_image": Path | None, "enabled": bool, "settings": PathSettings}`, or None."""
    path = Path(mask_dir) / PATH_FILENAME
    if not path.exists():
        return None
    record = json.loads(path.read_text(encoding="utf-8"))
    image = record.get("path_image")
    return {
        "path_image": Path(image) if image else None,
        "enabled": bool(record.get("enabled", True)),
        "settings": PathSettings.from_record(record.get("settings")),
    }


def clear_movie_path(mask_dir: str | Path) -> None:
    for name in (PATH_FILENAME, SPLINES_FILENAME):
        (Path(mask_dir) / name).unlink(missing_ok=True)


def movie_path_image(mask_dir: str | Path, movie_path: Optional[str | Path] = None) -> Optional[Path]:
    """The movie's path image: the one `path.json` names, else one found beside the movie by name
    (`find_matching_path_image`). None when neither exists."""
    record = load_movie_path(mask_dir)
    if record is not None and record["path_image"] is not None and record["path_image"].exists():
        return record["path_image"]
    if movie_path is not None and Path(movie_path).exists():
        return find_matching_path_image(movie_path)
    return None


def movie_network(
    mask_dir: str | Path,
    labels: Optional[np.ndarray],
    regions: Optional[Regions],
    settings: PathSettings,
    movie_path: Optional[str | Path] = None,
    *,
    save: bool = True,
) -> PathNetwork:
    """The path network a run of this movie projects onto: fitted from its path image within `labels`, with
    `settings` (a template's, in a batch). Saved to the mask folder's `splines.h5` with `save`. Raises
    ValueError for a movie without a path image."""
    image_path = movie_path_image(mask_dir, movie_path)
    if image_path is None:
        raise ValueError("no path image for this movie -- choose one with \"restrict to 1D\" in the Detect tab")
    enhancement = enhance_path_image(load_path_image(image_path), settings)
    network = fit_path_network(enhancement, labels, regions, settings, source=str(image_path))
    if save:
        save_movie_path(mask_dir, image_path, settings)
        write_splines(Path(mask_dir) / SPLINES_FILENAME, network)
    return network


# --- projecting the tracks ---------------------------------------------------------


def project_tracks(
    tracks_df: pl.DataFrame, network: PathNetwork, regions: Optional[Regions] = None
) -> pl.DataFrame:
    """`tracks_df` with the `PATH_COLUMNS`, replacing any it had. Each track is put on one segment, in its own
    region when the table has `region` (tracks are linked region by region): the one most of its points are
    nearest. Each point's arc length is continuous -- the nearest spline sample's, plus the point's offset
    along the tangent there -- so a step's change in `s` is the step projected onto the path
    (`spline_projection.py`'s `d_spline`). Its offset across the path, `path_n_px`, is the same offset onto
    the normal, signed (one side of the segment positive throughout), so a step's change in it is the step
    projected across the path; `path_dist_px` is its size. Points past a segment's end run on along its end
    tangent. A track with no segment in its region gets nulls.

    A track in a region `regions` marks as analyzed in 2D (`Regions.two_d_labels`) is left off the path,
    with nulls too; when every track is, the table is returned without the path columns -- a 2D table, as
    a run in a 2D region alone is."""
    from scipy.spatial import cKDTree

    tracks_df = tracks_df.drop([c for c in (*PATH_COLUMNS, STEP_COLUMN) if c in tracks_df.columns])
    two_d = regions.two_d_labels() if regions is not None and "region" in tracks_df.columns else set()
    if two_d and tracks_df.height and tracks_df["region"].is_in(sorted(two_d)).all():
        return tracks_df
    if tracks_df.height == 0:
        return tracks_df.with_columns(pl.lit(None, dtype=dtype).alias(name) for name, dtype in PATH_SCHEMA.items())
    order = tracks_df.with_row_index("_row").sort("track_id", "frame")
    xy = order.select("x", "y").to_numpy().astype(float)
    se = order.select("se_x", "se_y").to_numpy().astype(float) if "se_x" in order.columns else np.zeros_like(xy)
    ids = order["track_id"].to_numpy()
    region = order["region"].to_numpy() if "region" in order.columns else np.zeros(len(ids), dtype=np.int64)
    n = len(ids)

    seg_trees = {seg.segment_id: cKDTree(seg.points) for seg in network.segments}
    by_region: dict = {}
    for seg in network.segments:
        by_region.setdefault(seg.region, []).append(seg)
    pools = {}

    def pool(r):
        """`(tree, segment ids)` over every sample of the segments a track in region `r` may go on."""
        if r not in pools:
            segs = by_region.get(r) if r in by_region else (network.segments if len(by_region) <= 1 or r == 0 else [])
            if not segs:
                pools[r] = None
            else:
                pts = np.vstack([seg.points for seg in segs])
                owner = np.concatenate([np.full(len(seg.x), seg.segment_id) for seg in segs])
                pools[r] = (cKDTree(pts), owner)
        return pools[r]

    out = {name: np.full(n, np.nan) for name in PATH_COLUMNS}
    out["path_segment"] = np.full(n, -1, dtype=np.int64)
    starts = np.flatnonzero(np.r_[True, ids[1:] != ids[:-1]])
    ends = np.r_[starts[1:], n]
    for a, b in zip(starts, ends):
        if region[a] is not None and int(region[a]) in two_d:
            continue
        p = pool(int(region[a]) if region[a] is not None else 0)
        if p is None:
            continue
        tree, owner = p
        _d, idx = tree.query(xy[a:b])
        votes = owner[np.atleast_1d(idx)]
        uniq, counts = np.unique(votes, return_counts=True)
        seg = network.segment(int(uniq[np.argmax(counts)]))
        _d, k = seg_trees[seg.segment_id].query(xy[a:b])
        k = np.atleast_1d(k)
        rel = xy[a:b] - seg.points[k]
        t = seg.tangent[k]
        along = (rel * t).sum(axis=1)
        s_local = seg.s[k] + along
        out["path_segment"][a:b] = seg.segment_id
        out["path_s_local_px"][a:b] = s_local
        out["path_s_px"][a:b] = seg.s0 + s_local
        across = rel[:, 1] * t[:, 0] - rel[:, 0] * t[:, 1]  # onto the normal (-t_y, t_x)
        out["path_n_px"][a:b] = across
        out["path_dist_px"][a:b] = np.abs(across)
        out["path_se_px"][a:b] = np.sqrt((t[:, 0] * se[a:b, 0]) ** 2 + (t[:, 1] * se[a:b, 1]) ** 2)
        out["path_ne_px"][a:b] = np.sqrt((t[:, 1] * se[a:b, 0]) ** 2 + (t[:, 0] * se[a:b, 1]) ** 2)
    rows = order["_row"].to_numpy()
    columns = []
    for name, dtype in PATH_SCHEMA.items():
        values = np.empty(n, dtype=out[name].dtype)
        values[rows] = out[name]
        series = pl.Series(name, values)
        series = series.replace(-1, None) if name == "path_segment" else series.fill_nan(None)
        columns.append(series.cast(dtype))
    return tracks_df.with_columns(columns)


def tracks_1d_table(tracks_df: pl.DataFrame, pixel_size_um: Optional[float] = None) -> pl.DataFrame:
    """What `tracks_1d.parquet` holds: each vertex's identity, its 2D position, the `PATH_COLUMNS` and the step
    along the path (`STEP_COLUMN`), plus the path coordinates in um when the pixel size is known."""
    keep = [c for c in ("track_id", "frame", "x", "y", "region", "region_class") if c in tracks_df.columns]
    path = [c for c in PATH_COLUMNS if c in tracks_df.columns]
    table = tracks_df.select(*keep, *path).sort("track_id", "frame").with_columns(
        pl.when(pl.col("frame").diff().over("track_id") == 1)
        .then(pl.col("path_s_px").diff().over("track_id"))
        .alias(STEP_COLUMN)
    )
    if pixel_size_um:
        table = table.with_columns(
            (pl.col(c) * pixel_size_um).alias(c.replace("_px", "_um"))
            for c in ("path_s_px", "path_s_local_px", "path_se_px", "path_dist_px", *ACROSS_COLUMNS, STEP_COLUMN)
            if c in table.columns
        )
    return table


# --- kymographs ---------------------------------------------------------------------


def segment_kymograph(image: np.ndarray, seg: PathSegment, band_px: int = 5, step_px: float = 1.0) -> np.ndarray:
    """(T, N) kymograph of the movie `image` (T, H, W) along `seg`: column j is at arc length j * `step_px`
    from the segment's start, each the brightest pixel over a band `band_px` wide across the spline (linear
    interpolation). One column per pixel of length by default."""
    from scipy import ndimage as ndi

    image = np.asarray(image)
    if image.ndim == 2:
        image = image[None]
    s_new = np.arange(0.0, max(seg.length_px, step_px) + 1e-9, step_px)
    x = np.interp(s_new, seg.s, seg.x)
    y = np.interp(s_new, seg.s, seg.y)
    tx = np.interp(s_new, seg.s, seg.tangent[:, 0])
    ty = np.interp(s_new, seg.s, seg.tangent[:, 1])
    norm = np.hypot(tx, ty)
    tx, ty = tx / np.where(norm == 0, 1, norm), ty / np.where(norm == 0, 1, norm)
    m = max(1, int(round(band_px)))
    d = np.linspace(-(m - 1) / 2, (m - 1) / 2, m)
    # Across the spline: the normal (-ty, tx).
    rows = (y[:, None] + d[None, :] * tx[:, None]).ravel()
    cols = (x[:, None] - d[None, :] * ty[:, None]).ravel()
    coords = np.vstack([rows, cols])
    out = np.empty((image.shape[0], len(s_new)), dtype=np.float32)
    for t in range(image.shape[0]):
        values = ndi.map_coordinates(image[t].astype(np.float32, copy=False), coords, order=1, mode="nearest")
        out[t] = values.reshape(len(s_new), m).max(axis=1)
    return out


def kymographs(image: np.ndarray, network: PathNetwork, band_px: Optional[int] = None) -> dict[int, np.ndarray]:
    """`segment_kymograph` of every segment, by segment id."""
    band = network.settings.kymograph_band_px if band_px is None else band_px
    return {seg.segment_id: segment_kymograph(image, seg, band) for seg in network.segments}


def kymograph_figure(
    kymo: np.ndarray,
    seg: PathSegment,
    tracks_1d: Optional[pl.DataFrame] = None,
    pixel_size_um: Optional[float] = None,
    dt_s: Optional[float] = None,
    title: Optional[str] = None,
    show_tracks: bool = True,
):
    """A kymograph as a matplotlib `Figure`: arc length across, time down, with the tracks on that segment
    drawn over it (their `path_s_local_px` against frame)."""
    from matplotlib.figure import Figure

    sx = pixel_size_um or 1.0
    st = dt_s or 1.0
    n_t, n_s = kymo.shape
    height = float(np.clip(2.0 + 4.0 * n_t / max(n_s, 1), 2.5, 9.0))
    fig = Figure(figsize=(7.0, height), layout="constrained")
    ax = fig.add_subplot()
    lo, hi = np.percentile(kymo, [1.0, 99.7])
    ax.imshow(kymo, cmap="gray", vmin=lo, vmax=hi if hi > lo else lo + 1, aspect="auto", interpolation="nearest",
              extent=(-0.5 * sx, (n_s - 0.5) * sx, (n_t - 0.5) * st, -0.5 * st))
    if show_tracks and tracks_1d is not None and tracks_1d.height:
        rows = tracks_1d.filter(pl.col("path_segment") == seg.segment_id)
        for (_tid,), track in rows.sort("frame").group_by("track_id", maintain_order=True):
            ax.plot(track["path_s_local_px"].to_numpy() * sx, track["frame"].to_numpy() * st, lw=0.8, alpha=0.8)
    ax.set_xlim(-0.5 * sx, (n_s - 0.5) * sx)
    ax.set_xlabel("distance along path (µm)" if pixel_size_um else "distance along path (px)")
    ax.set_ylabel("time (s)" if dt_s else "frame")
    region = f" · {seg.region_class}" if seg.region_class else ""
    head = f"{title} · " if title else ""
    ax.set_title(f"{head}segment {seg.segment_id}{region} · {seg.length_px * sx:.1f} "
                 f"{'µm' if pixel_size_um else 'px'}", fontsize=9, loc="left")
    return fig


def splines_figure(network: PathNetwork, enhancement: Optional[PathEnhancement] = None,
                   labels: Optional[np.ndarray] = None, title: Optional[str] = None):
    """`process_single_file`'s check plot: the CLAHE image, the thresholded dendrite within the painted
    regions, and the spline segments over it (each component its colour)."""
    from matplotlib.figure import Figure

    fig = Figure(figsize=(15, 5), layout="constrained")
    axes = fig.subplots(1, 3)
    if enhancement is not None:
        axes[0].imshow(enhancement.equalized, cmap="gray")
        masked = enhancement.binary & (labels > 0) if labels is not None else enhancement.binary
        axes[1].imshow(masked, cmap="gray")
        axes[2].imshow(masked, cmap="gray")
    axes[0].set_title("CLAHE", fontsize=9)
    axes[1].set_title("thresholded, within the painted regions", fontsize=9)
    colors = [f"C{i}" for i in range(10)]
    by_id = {seg.segment_id: seg for seg in network.segments}
    skeleton = network.settings.tracer == "skeleton"
    for comp in network.components:
        color = colors[comp.index % len(colors)]
        if not skeleton:
            axes[2].plot(comp.cx, comp.cy, ".", color=color, markersize=3)
        for j, segment_id in enumerate(comp.segment_ids):
            seg = by_id[segment_id]
            label = f"{comp.region_class or 'segment'} {seg.segment_id}" if j == 0 else None
            axes[2].plot(seg.x, seg.y, "-", color=color, lw=1.6, label=label)
            for run in seg.bridged_runs():
                axes[2].plot(run[:, 1], run[:, 0], "--", color="white", lw=1.6, dashes=(2, 2))
    if network.junctions:
        axes[2].plot([j.x for j in network.junctions], [j.y for j in network.junctions], "o", mfc="none",
                     mec="yellow", ms=8)
    if network.components and len(network.components) <= 12:
        axes[2].legend(fontsize=7)
    extra = ""
    if skeleton:
        extra = f"\n{network.n_bridges} bridged gaps (dashed) · {len(network.junctions)} junctions (circled)"
    axes[2].set_title(f"{len(network)} spline segments · {network.total_length_px:.0f} px{extra}", fontsize=9)
    for ax in axes:
        ax.set_axis_off()
    if title:
        fig.suptitle(title, fontsize=10)
    return fig


def save_figure(fig, path: str | Path, dpi: int = 150) -> None:
    from matplotlib.backends.backend_agg import FigureCanvasAgg

    FigureCanvasAgg(fig)
    with atomic_path(path) as tmp:
        fig.savefig(tmp, dpi=dpi)


def write_bundle_path_outputs(
    result_dir: str | Path,
    network: PathNetwork,
    tracks_df: Optional[pl.DataFrame],
    image: Optional[np.ndarray],
    pixel_size_um: Optional[float],
    dt_s: Optional[float],
    *,
    enhancement: Optional[PathEnhancement] = None,
    labels: Optional[np.ndarray] = None,
    title: Optional[str] = None,
) -> Optional[pl.DataFrame]:
    """What a 1D bundle keeps beside its tables: `splines.h5` (the network its tracks were projected onto),
    `splines.png`, and with the movie `image` the kymographs of every segment -- `kymographs/segment_<id>.tif`
    (T x length, float32), a `.png` of each with the tracks drawn over it, and `kymographs.csv` indexing them.
    Returns that index."""
    result_dir = Path(result_dir)
    result_dir.mkdir(parents=True, exist_ok=True)
    write_splines(result_dir / SPLINES_FILENAME, network)
    try:
        save_figure(splines_figure(network, enhancement, labels, title), result_dir / SPLINES_PLOT_FILENAME, dpi=110)
    except Exception:  # a figure is a convenience; never fail a save on it
        pass
    if image is None:
        return None
    return write_kymographs(result_dir, image, network, tracks_df, pixel_size_um, dt_s, title=title)


def write_kymographs(
    result_dir: str | Path,
    image: np.ndarray,
    network: PathNetwork,
    tracks_df: Optional[pl.DataFrame],
    pixel_size_um: Optional[float],
    dt_s: Optional[float],
    *,
    title: Optional[str] = None,
    band_px: Optional[int] = None,
) -> pl.DataFrame:
    """The kymographs of `write_bundle_path_outputs`, replacing any already there."""
    folder = Path(result_dir) / KYMOGRAPH_DIRNAME
    folder.mkdir(parents=True, exist_ok=True)
    for old in folder.glob("segment_*"):
        old.unlink()
    tracks_1d = tracks_df if tracks_df is not None and has_path_columns(tracks_df) else None
    rows = []
    for segment_id, kymo in kymographs(image, network, band_px).items():
        seg = network.segment(segment_id)
        write_tif(folder / f"segment_{segment_id}.tif", kymo, compression="zlib", metadata={"axes": "TX"})
        n_tracks = 0
        if tracks_1d is not None:
            n_tracks = tracks_1d.filter(pl.col("path_segment") == segment_id)["track_id"].n_unique()
        try:
            save_figure(kymograph_figure(kymo, seg, tracks_1d, pixel_size_um, dt_s, title),
                        folder / f"segment_{segment_id}.png", dpi=120)
        except Exception:
            pass
        rows.append({
            "segment_id": segment_id, "region": seg.region, "region_class": seg.region_class,
            "length_px": seg.length_px, "length_um": seg.length_px * pixel_size_um if pixel_size_um else None,
            "n_frames": kymo.shape[0], "n_tracks": n_tracks, "file": f"{KYMOGRAPH_DIRNAME}/segment_{segment_id}.tif",
        })
    index = pl.DataFrame(rows, schema={
        "segment_id": pl.Int64, "region": pl.Int64, "region_class": pl.String, "length_px": pl.Float64,
        "length_um": pl.Float64, "n_frames": pl.Int64, "n_tracks": pl.Int64, "file": pl.String,
    })
    write_csv(index, Path(result_dir) / KYMOGRAPH_INDEX_FILENAME)
    return index


def read_kymographs(result_dir: str | Path) -> dict[int, np.ndarray]:
    """The saved kymographs of a bundle, by segment id (empty without any)."""
    import tifffile

    folder = Path(result_dir) / KYMOGRAPH_DIRNAME
    out = {}
    for path in sorted(folder.glob("segment_*.tif")):
        out[int(path.stem.split("_")[1])] = tifffile.imread(path)
    return out


def bundle_network(result_dir: str | Path) -> Optional[PathNetwork]:
    """The network a bundle's tracks were projected onto (its `splines.h5`), or None for a 2D bundle."""
    path = Path(result_dir) / SPLINES_FILENAME
    return read_splines(path) if path.exists() else None


def class_map_along_path(s, network: PathNetwork, pixel_size_um: float, shape_px: tuple[int, int],
                         reach_px: float = 3.0, field_reach: float = 2.0) -> tuple[np.ndarray, np.ndarray]:
    """`spatial.class_map` for a 1D run, whose positions are arc lengths: each pixel within `reach_px` of the
    spline takes the class field at its nearest spline sample's arc length, blank elsewhere and where the
    nearest track is farther than `field_reach` typical spacings along the path."""
    from scipy.spatial import cKDTree

    h, w = shape_px
    n_classes = s.n_classes
    label = np.zeros((h, w), dtype=np.uint8)
    probability = np.full((n_classes, h, w), np.nan, dtype=np.float32)
    if not network.segments:
        return label, probability
    pts = np.vstack([seg.points for seg in network.segments])
    s_all = np.concatenate([seg.s0 + seg.s for seg in network.segments])
    tree = cKDTree(pts)
    rows, cols = np.mgrid[0:h, 0:w]
    pix = np.column_stack([cols.ravel(), rows.ravel()]).astype(float)
    dist, idx = tree.query(pix, distance_upper_bound=reach_px)
    near = np.isfinite(dist)
    if not near.any():
        return label, probability
    pos = np.column_stack([s_all[idx[near]] * pixel_size_um, np.zeros(near.sum())])
    p, kdist = s.field(pos)
    ok = kdist <= field_reach * s.typical_spacing_um()
    flat_label = label.ravel()
    where = np.flatnonzero(near)[ok]
    flat_label[where] = p[ok].argmax(axis=1) + 1
    flat_prob = probability.reshape(n_classes, -1)
    flat_prob[:, where] = p[ok].T
    return flat_label.reshape(h, w), flat_prob.reshape(n_classes, h, w)
