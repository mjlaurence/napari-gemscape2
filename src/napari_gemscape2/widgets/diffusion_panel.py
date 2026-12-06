"""Diffusion-analysis dock widget: pick a Tracks layer already in the
napari viewer and explore its per-track diffusion, using diffusionkit's
grid likelihoods over D and its fBm fits of alpha, the populations read
across tracks, the spatial classes, and the classic MSD fits as a
comparison.

Layout: the **region** being analyzed at the very top (`_RegionRow`: which
of the movie's regions, how many tracks, and the bundle it saves to -- a
movie saved within regions has one bundle per region, and picking another
region's opens it through the experiment list; tracks that span several
regions are analyzed one region at a time or all compared), then one
permanent **tracks pane**, a stack of **analysis tabs**
below it, and a footer, split by a drag-resizable `QSplitter`. Above the
tabs sit the run inputs both posterior tabs share, the camera exposure and
the shortest track fitted (`_AcquisitionRow`).

The tracks pane is not a tab, because everything else in the widget reads
or writes it: every fit merges its results in as new columns, the track
plots follow whatever row is selected here, and the filters here decide
what a fit runs on. Behind a tab, running a fit and
seeing its result were two different screens.

- **Tracks pane** -- one row per track (`qtkit.ColumnTableModel` in
  a `QTableView`, folded away by default behind a "Table" header), the single place all per-track numbers live (D, α · D,
  spatial classes and the MSD comparison, each in its own column group), plus a `min_track_length` spinbox and a
  `FeatureFilterPanel` over whatever columns that table currently holds.
  Those columns include per-point detection quality aggregated to the
  track (`flux_min`, `se_x_max`, ... -- see `diffusion.qc_aggregate_table`), so a
  QC cut and a fit-result cut are the same gesture on the same table
  rather than two panels at two granularities.
  Selecting a row is "the current track", kept in sync with the viewer both
  ways: clicking a track in the Tracks layer selects its row here (napari's
  own `TrackManager.get_value` -- see
  `DiffusionAnalysisWidget._make_click_callback` -- already resolves a
  click to a `track_id`, no proxy layer needed), and selecting a row here
  boxes that track in the viewer (`self._highlight_layer`, a `Shapes` layer
  holding one rectangle on the track's principal axes -- see
  `oriented_track_box` -- since Tracks layers have no selection-highlight
  of their own) and moves the time slider to the track's last frame, so
  its tail is drawn in full inside the box.
- **D** -- `diffusion.analyze_posteriors` (diffusionkit.gridpost), the
  standard quantification: per track, the Brownian posterior mean E[D]
  and its 5%/95% quantiles, with the camera exposure's blur modelled --
  and the ensemble over whatever the tracks pane passes, per region class,
  also split by track length. See `_PosteriorTab`.
- **α · D** -- `fbm.analyze_fbm` (diffusionkit.fbmpost): per track, the
  joint posterior of alpha and D_ref under fractional Brownian motion,
  drawn as a scatter with error ellipses, and the population of alpha:
  the 2D deconvolution of the tracks' joint likelihoods. D_ref is not a
  Brownian D. See `widgets.fbm_tab.FbmTab`.
- **Spatial** -- classes of D among the tracks, from the D run's
  likelihoods and each track's neighbours (`spatial`), with the figures to
  choose their number, map them and read each class's D and alpha
  populations. See `widgets.spatial_section`.
- **MSD** -- diffusionkit.classic: per-track MSD fits (D over the first
  lags, alpha by log-log over a wider window) with their own Run, and the
  selected track's and the ensemble-averaged MSD. A labelled comparison:
  no blur model, so the exposure is treated as 0. See `msd_tab.MSDTab`.
- **Map** -- a `Points` layer in the viewer (`self._spatial_map_layer`,
  one point per localization, every point of a track carrying that
  track's value) colored by any per-track value -- track length from the
  start, then any fit's result: the spatial map, and the reason this
  analysis stays inside napari next to the image. The layer is added when
  the tab is first opened. The same coloring is also drawn as a figure,
  each track a line over the regions it was linked in, in a window that
  saves it (`track_map.plot_track_map`). See `_MapTab`.

Saving writes the per-track summary (`tracks_summary.csv`), every
track's log-likelihood over D (`loglik_D.parquet`), the populations'
numbers by group (`populations.csv`) and curves (`distributions_D.csv`,
`distributions_alpha.csv`), the settings and population numbers
(`diffusion_summary.json`, with an "alpha_D" entry for an α · D run, whose
joint likelihoods are in `loglik_alpha_D.parquet` and whose profiles of
alpha are in `profile_alpha.parquet`) and the spatial classes' files into
the layer's bundle -- see `outputs.py` and `results.py`. Picking a layer
whose bundle has a saved
analysis restores it (`diffusion.restore_analysis`, `fbm.restore_fbm`,
each on its own) when the tracks it was fitted on are still the layer's,
which the summary's `tracks_sha256` decides:
the plots, per-track columns, filters and settings come back as saved,
with no fit re-run. A mismatch shows the saved numbers as text only.

Every tab holds a plain reference to this module's
`DiffusionAnalysisWidget` (`self.host`) rather than talking through Qt
signals (unlike `PipelineParamsWidget`'s stage tabs, which only fire a
one-shot "run this stage" signal at their host): these panes read and
write the *same* loaded track set, filters, and current-track selection,
so a signal round-trip would only obscure that they are one shared state.

"Restrict fits to filtered tracks" is one checkbox in the footer, not a
copy per tab. Whether a fit runs on the filtered subset or on everything
is a property of the session, not of which analysis you happen to be
looking at, and three independently-toggled copies of it could disagree
about what the last run actually covered.

Tight space is a hard constraint here, not a polish item: this dock shares
a napari window with the canvas and often with the experiment list, so
every tall region is either collapsible (`qtkit.CollapsibleSection`),
scrollable (`qtkit.scrolled`), or on a splitter, and every status
line comes from `qtkit.status_label` so a long error message can
never pin the dock's minimum width.

All fits run through `napari.qt.threading.thread_worker`, sharing one
`self._worker` slot host-wide (`start_worker`) so only one fit -- of any
kind -- runs at a time. That one slot is also why there is one progress
bar, in the footer, rather than one per tab: it shows tracks done / total
for a run, and what each deconvolution is doing while it runs.

Track/spatial-map positions used for viewer overlays are kept in
*pixels* (`self._tracks_df_px`, the same coordinate space as the image
and Tracks layer), separate from the *physical-unit* table
(`self._diffkit_tracks`) handed to diffusionkit -- conflating the two
would misplace every overlay relative to the image.

Both unit systems are therefore on screen at once, which is why nothing
here shows a bare number:

  - the tracks pane's headers carry each column's unit
    (`_UnitHeaderModel` over `napari_gemscape2.units`), since `se_x_max` (px)
    and `mean_step_um` (µm) are adjacent columns;
  - each fit readout formats through `units.fmt`;
  - the spatial map gets a written color scale (`_map_scale_label`), a
    napari Points layer colored by a feature having no legend of its own;
  - and the two conversion factors everything above depends on --
    `pixel_size_um`, `dt_s`, read off the Tracks layer's metadata -- are
    shown next to the layer name, including the case where the layer
    carries none and they are placeholders (see `_update_source_label`).
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import Optional

import numpy as np
import polars as pl
from diffusionkit import Acquisition
from napari.layers import Labels, Points, Shapes, Tracks
from napari.qt.threading import thread_worker
from qtpy.QtCore import QObject, Qt, QTimer, Signal
from qtkit import (
    CollapsibleSection,
    ColumnTableModel,
    HistogramRangeWidget,
    double_spinbox,
    flow_row,
    note_label,
    scrolled,
    status_label,
    style_status_label,
    table_view,
)
from qtkit.napari import live_layer, tabify_with_open_widget
from qtkit.plot import AxisPicker, PlotWindow
from matplotlib.colors import to_rgba
from qtpy.QtGui import QValidator
from qtpy.QtWidgets import (
    QCheckBox,
    QDoubleSpinBox,
    QComboBox,
    QFileDialog,
    QFormLayout,
    QHBoxLayout,
    QLabel,
    QMessageBox,
    QProgressBar,
    QPushButton,
    QSizePolicy,
    QSpinBox,
    QSplitter,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from napari_gemscape2 import units
from diffusionkit.gridpost import GridPostOptions

from napari_gemscape2.diffusion import (
    EXPOSURE_CLAMP_FRACTION,
    MIN_FRAMES,
    PosteriorAnalysis,
    SavedAnalysis,
    StaleAnalysisError,
    analyze_posteriors,
    base_track_table,
    ensemble,
    ensemble_panels,
    filter_record,
    LENGTH_WEIGHTS,
    floor_references,
    grid_record,
    length_composition,
    length_panels,
    MSDWindow,
    passing_track_ids,
    posterior_options,
    posterior_results_table,
    region_class_groups,
    restore_analysis,
    saved_layouts,
    summarize,
    track_posterior,
    tracks_summary_table,
    tracks_to_diffusionkit_df,
)
from napari_gemscape2.fbm import FbmAnalysis, alpha_population, population_stage, restore_fbm
from napari_gemscape2.outputs import analysis_outputs, output_groups
from napari_gemscape2.path1d import bundle_network
from napari_gemscape2.spatial import CLASS_COLORS, class_color, restore_spatial, spatial_columns
from napari_gemscape2.track_map import plot_track_map
from napari_gemscape2.results import (
    TRACKS_SUMMARY_FILENAME,
    frame_shape_px,
    load_diffusion_results,
    load_diffusion_summary,
    load_loglik_alpha_D,
    load_profile_alpha,
    load_regions,
    load_spatial_classes,
    load_tracks_summary,
    package_provenance,
    write_diffusion_results,
)
from napari_gemscape2.joint_plot import (
    DENSITY_MIN_POINTS,
    JOINT_STYLES,
    numeric_columns,
    plot_d_by_length,
    plot_d_ensemble,
    plot_property_joint,
    plot_track_posterior,
)
from napari_gemscape2.pipeline import filter_mask
from napari_gemscape2.viewer import region_bundle_provider, region_classes, set_tracks_layer_data
from napari_gemscape2.widgets.feature_filters import FeatureFilterPanel
from napari_gemscape2.widgets.msd_tab import MSDTab
from napari_gemscape2.widgets.fbm_tab import FbmTab
from napari_gemscape2.widgets.spatial_section import SpatialSection
from napari_gemscape2.widgets.kymograph_tab import KymographTab
from napari_gemscape2.widgets.msd_widgets import fit_window_to_figure
from napari_gemscape2.widgets.params_panel import _compact_form, _ispin

# Look for the two viewer overlays this widget owns -- kept visually
# distinct from DETECTED_POINTS_STYLE's magenta rings (viewer.py) so a
# highlighted/mapped track never gets mistaken for a raw detection.
#
# The selected track is one rotated rectangle (`oriented_track_box`)
# rather than a marker per vertex: at a marker's scale a selected track is
# indistinguishable from the detections around it until you're already
# zoomed onto it, whereas a box reads at any zoom, and it leaves the
# Tracks layer's own colored path -- which is what actually shows where
# the molecule went -- unobscured. Drawn on the track's principal axes, so
# its aspect ratio is a free read on whether the motion is anisotropic.
_TRACK_BOX_STYLE = dict(
    shape_type="rectangle",
    face_color="transparent",
    edge_color="yellow",
    # Data pixels, like every other size here. Thicker than the hairline
    # the detection markers use -- this one is meant to be findable in a
    # zoomed-out field, not to sit unobtrusively on top of a PSF.
    edge_width=1.0,
)
_TRACK_BOX_TEXT = dict(
    string="track {track_id}",
    size=8,
    color="yellow",
    anchor="upper_left",
    translation=[-4, 0],
)
# Padding around the track's own extent, and a floor on the half-extent so
# a confined (or single-point) track still gets a box you can see instead
# of a sub-pixel sliver -- the confined case being exactly the one worth
# looking at. Both pad the short side as much as the long one, so for a
# track only a few pixels across the box's aspect ratio understates the
# anisotropy; it's a read, not a measure.
_TRACK_BOX_PAD_PX = 2.0
# Per-track columns that are a spatial class number (`spatial.SPATIAL_COLUMNS`), drawn in the class colours.
_CLASS_COLUMNS = ("spatial_class", "spatial_class_neighbours")
_TRACK_BOX_MIN_HALF_PX = 4.0


def oriented_track_box(
    positions: np.ndarray,
    pad_px: float = _TRACK_BOX_PAD_PX,
    min_half_px: float = _TRACK_BOX_MIN_HALF_PX,
) -> np.ndarray:
    """The four corners, in order, of the padded rectangle enclosing an
    (N, 2) array of y/x track positions on its own principal axes.

    The box is built in the PCA frame and mapped back, so it is centred on
    the track's centroid and its long side follows the track's dominant
    direction: for a directed or confined-but-elongated track it hugs the
    motion instead of the much larger axis-aligned box a diagonal track
    would get. Degenerate input (one point, or every point identical) has
    no principal direction, so it falls back to the image axes, where
    `min_half_px` keeps the result visible."""
    positions = np.asarray(positions, dtype=float)
    center = positions.mean(axis=0)
    centered = positions - center

    axes = np.eye(2)
    if len(positions) > 1:
        # eigh (not eig) since a covariance matrix is symmetric: real
        # eigenvalues, orthonormal eigenvectors, ascending order -- so the
        # principal axis is the LAST column, and [::-1] puts it first.
        _, eigenvectors = np.linalg.eigh(np.cov(centered, rowvar=False))
        axes = eigenvectors.T[::-1]

    # Half-extent along each axis measured from the centroid, so the box is
    # symmetric about it -- max|projection| rather than the projections'
    # own range, which would only be centred for a symmetric track.
    half = np.abs(centered @ axes.T).max(axis=0) + pad_px
    half = np.maximum(half, min_half_px)

    signs = np.array([[-1.0, -1.0], [1.0, -1.0], [1.0, 1.0], [-1.0, 1.0]])
    return center + (signs * half) @ axes


@thread_worker(start_thread=False)
def _run_posterior_worker(
    diffkit_tracks: pl.DataFrame,
    dt_s: float,
    exposure_s: float,
    options: GridPostOptions,
    progress,
) -> PosteriorAnalysis:
    """The grid posteriors with the real exposure, on `options`' grids."""
    acquisition = Acquisition(dt_s=dt_s, exposure_s=exposure_s)
    return analyze_posteriors(diffkit_tracks, acquisition, options, progress=progress)


@thread_worker(start_thread=False)
def _ensemble_worker(analysis: PosteriorAnalysis, id_sets: list) -> None:
    """Every `diffusion.ensemble` over `id_sets` (track-id sets, None for
    all), computed off the GUI thread: each is a deconvolution of a second
    or more, and `ensemble` caches them on `analysis` for the summary and
    the figures to read."""
    for ids in id_sets:
        ensemble(analysis, ids)


@thread_worker(start_thread=False)
def _length_worker(analysis: PosteriorAnalysis, id_sets: list, weight: str) -> None:
    """Every `diffusion.length_composition` over `id_sets` at `weight`, off
    the GUI thread: each is one deconvolution per track-length group."""
    for ids in id_sets:
        length_composition(analysis, ids, weight)


@thread_worker(start_thread=False)
def _tables_worker(analysis: Optional[PosteriorAnalysis], groups: dict, fbm: Optional[FbmAnalysis] = None,
                   report=None) -> None:
    """The deconvolutions the saved tables read, over `groups` (name: track
    ids; `outputs.output_groups`), off the GUI thread: each group's D
    population, cached on `analysis`, and its α population, cached on `fbm`.
    `report(text, done, total)` says which is running (`stage_callback`)."""
    report = report or (lambda *_a: None)
    for name, ids in groups.items():
        if analysis is not None:
            report(f"{name} · D population", 0, 0)
            ensemble(analysis, ids)
        if fbm is not None:
            alpha_population(fbm, ids, progress=population_stage(f"{name} · α · D ", report))


class _UnitHeaderModel(ColumnTableModel):
    """`qtkit.ColumnTableModel` with the units in the header.

    The tracks pane's table is where this pipeline's two unit systems
    meet: `se_x_max` is in pixels,
    `mean_step_um` in µm, `flux_mean` in camera counts,
    `D_mean_um2_s` in µm²/s -- 40-odd columns whose unit is a naming
    convention at best (`_um`) and absent at worst (`flux`, `se_x`,
    `fit_sigma`). So each header shows `napari_gemscape2.units.header` (the
    name with its unit bracketed, the unit stated once) and each header's
    tooltip the exact column name, which is what the value is stored and
    filtered under.

    Headers are resolved for the table as a whole (`units.headers`), not
    column by column, so a px/µm pair of one quantity (`se_x_max`/
    `se_x_um_max`) wouldn't come out as the same word twice.

    Only the header is relabelled: `column_names`/`row_dict`/`find_row`
    and every caller that reaches for `track_id` still see the real
    names."""

    def __init__(self, *args, **kwargs) -> None:
        self._headers: dict[str, str] = {}
        super().__init__(*args, **kwargs)

    def set_columns(self, columns) -> None:
        self._headers = units.headers(columns)
        super().set_columns(columns)

    def headerData(self, section: int, orientation, role: int = Qt.ItemDataRole.DisplayRole):  # noqa: N802
        if orientation == Qt.Orientation.Horizontal:
            names = self.column_names()
            if 0 <= section < len(names):
                name = names[section]
                if role == Qt.ItemDataRole.DisplayRole:
                    return self._headers.get(name, units.header(name))
                if role == Qt.ItemDataRole.ToolTipRole:
                    return units.tooltip(name)
        return super().headerData(section, orientation, role)


class _ProgressRelay(QObject):
    """Carries diffusionkit's `progress(done, total)` callback -- which it
    calls from the worker thread -- back to the GUI thread. The relay lives
    on the GUI thread, so emitting from the worker is a queued connection
    and the progress bar is only ever touched where Qt allows it."""

    progress = Signal(int, int)
    # (what is running, done, total): total 0 when the amount of work is not known ahead -- the
    # deconvolutions' search over their smoothness (`fbm.population_stage`).
    stage = Signal(str, int, int)


# Per-track posterior results this widget broadcasts onto the viewer's
# Tracks layer as properties, so the trajectories themselves can be
# colored by them (layer controls -> color by): name -> how it is computed
# from the run's per-track columns. log10 D rather than D itself: a Tracks
# layer colormap spans min..max linearly, and D spans decades.
# `D_info_bits` is already on a log scale. Written by this widget, so
# they are dropped again whenever it reads the layer back
# (`_layer_track_table`) -- otherwise they would come back as "detection
# QC" columns.
_TRACK_COLOR_EXPRESSIONS = {
    "log10_D_mean": pl.col("D_mean_um2_s").log10(),
    "D_info_bits": pl.col("D_info_bits"),
    "alpha_hat": pl.col("alpha_hat"),
}
_TRACK_COLOR_COLUMNS = tuple(_TRACK_COLOR_EXPRESSIONS)

# "No exposure seen yet" for `DiffusionAnalysisWidget._layer_exposure_s`,
# distinct from None ("the layer records none").
_UNSEEN = object()


def _shared_tracks_unchanged(old: Optional[pl.DataFrame], new: pl.DataFrame) -> bool:
    """Whether every track_id present in both vertex tables has identical
    vertices in each -- i.e. `new` differs from `old` only by whole tracks
    added or removed (a filter), not by tracks being re-linked or
    re-localized. The localization errors count as much as the positions:
    every fit reads them, so a re-detect that moved no spot but changed
    their se_y/se_x has still made the fits stale. False when they share
    no track at all, since then nothing carries over anyway."""
    if old is None:
        return False
    columns = ["track_id", "frame", "y", "x", "se_y", "se_x"]
    shared = old.select("track_id").unique().join(new.select("track_id").unique(), on="track_id")
    if shared.height == 0:
        return False
    a = old.select(columns).join(shared, on="track_id").sort("track_id", "frame")
    b = new.select(columns).join(shared, on="track_id").sort("track_id", "frame")
    return a.equals(b)


def _analysis_packages() -> dict:
    """Provenance for saved diffusion results: the diffusionkit and
    napari_gemscape2 versions and commits that computed them (the bundle's manifest
    already records what produced the tracks)."""
    import diffusionkit
    import napari_gemscape2

    return package_provenance(diffusionkit, napari_gemscape2)


def _format_summary(summary: dict) -> str:
    """A saved `diffusion_summary.json` as lines of "key = value unit".

    The keys are already unit-suffixed (`normal_D_um2_s`), which is how
    the file stays readable on its own; `units.fmt` restates the unit
    where it can, so a loaded summary reads like a freshly-computed one
    rather than like raw JSON."""
    lines = "\n".join(
        f"{key} = {units.fmt(value, key)}"
        for key, value in summary.items()
        # Nested records (by_region_class, filters, provenance) aren't one number.
        if not isinstance(value, dict)
    )
    return lines + _format_by_group(summary.get("by_region_class"))


# Qt's "no maximum" for widget sizes; not exported by every qtpy binding.
_QWIDGETSIZE_MAX = (1 << 24) - 1


class _TracksPane(QWidget):
    """The per-track table and everything that decides which rows it shows.

    Not a tab: this is the shared context every analysis tab writes into
    and reads back, so it stays on screen while a fit runs. Three
    independent controls narrow it, ANDing together (see
    `DiffusionAnalysisWidget.combined_filtered_track_ids`): the
    `min_track_length` spinbox, the `FeatureFilterPanel`'s histogram cuts,
    and -- once a fit has added its columns -- cuts on the fit results
    themselves.

    The filter panel covers whatever columns the table currently holds.
    Before any fit that is `track_length`/`duration_s`/`mean_step_um` plus
    the per-point detection quality aggregated to the track (`flux_min`,
    `se_x_max`, ... -- see `diffusion.qc_aggregate_table`); after a posterior run
    it is also `D_mean_um2_s`, `D_low_um2_s`, `D_info_bits` and the
    rest. So "drop the tracks with a bad worst-point localization
    error, then keep the ones whose D is below 0.01 µm²/s, and look at
    where they are" is three drags in one panel, against one table, at one
    granularity. That single granularity is the point: this pane replaced
    a separate per-point "Data Explorer" whose cuts were
    "every point must pass", which is a statement about a track's min and
    max and was only ever displayed as a per-point histogram because that
    was the table it happened to hold.

    The "Joint plot" section scatters any two of those same columns
    against each other, over the rows the table is currently showing -- so
    "D against flux_mean, for the tracks with D below 0.01" is a cut and
    a plot on one table. It used to be a separate picker on each analysis
    tab, each over only that tab's own raw fit output; that
    could not put a fit result against a track property at all, and it
    offered diffusionkit's `log10_*` columns next to the physical ones they
    are the log of, duplicating the picker's own "log x"/"log y" toggles.

    Those QC aggregates come three-per-detector-field, which is the widest
    column group in the table and usually not what you are reading, so the
    "QC columns" checkbox hides them from the *view* only -- the filter
    panel keeps offering them either way, since it reads the host's
    unfiltered joined table rather than what is on screen.

    The "sync tracks display to filter" checkbox extends the filter to the
    viewer's own `tracks` layer -- off by default, since it rewrites that
    layer's data/properties (restored from
    `DiffusionAnalysisWidget._tracks_df_px`, the full unfiltered table kept
    around specifically for this) rather than something this widget
    otherwise only reads from. Without it, filtering only ever narrowed
    this table and the spatial map, while the actual trajectories drawn in
    the viewer kept showing everything -- a real inconsistency between
    "what I filtered to" and "what's on screen"."""

    def __init__(self, host: "DiffusionAnalysisWidget") -> None:
        super().__init__()
        self.host = host
        self._suppress_selection_signal = False
        self._qc_columns: list[str] = []
        self._displayed_df: Optional[pl.DataFrame] = None
        self._total = 0
        self._joint_plot_window: Optional[PlotWindow] = None

        self._min_track_length = QSpinBox()
        self._min_track_length.setRange(1, 10_000)
        self._min_track_length.setValue(1)
        self._min_track_length.setToolTip(
            "Hide tracks with fewer localizations than this — counted in POINTS, "
            "not seconds (an n-point track spans (n-1) × dt). 1 = show everything."
        )
        self._min_track_length.valueChanged.connect(lambda _v: self.host.on_filters_changed())

        self._sync_display_checkbox = QCheckBox("sync viewer")
        self._sync_display_checkbox.setToolTip(
            "When checked, the viewer's own 'tracks' layer shows only the "
            "currently filtered tracks too, not just this table."
        )
        self._sync_display_checkbox.toggled.connect(lambda _checked: self.host.on_filters_changed())

        self._qc_columns_checkbox = QCheckBox("QC columns")
        self._qc_columns_checkbox.setToolTip(
            "Show the per-point detection-quality aggregates (flux_min, "
            "se_x_max, ...) in the table. They stay available to the filters "
            "below either way -- this only controls the table's width."
        )
        self._qc_columns_checkbox.toggled.connect(lambda _checked: self.host.on_filters_changed())

        # One reflowing row rather than a stacked spinbox row + two
        # checkbox rows: three lines of chrome above a table is most of a
        # short dock's usable height, but a fixed QHBoxLayout of these
        # four controls has a 350px minimum width -- on its own wider than
        # everything else in this widget put together. A FlowLayout wraps
        # to two lines only once the dock is actually too narrow for one.
        length_label = QLabel("min length:")
        control_row = flow_row(
            length_label,
            self._min_track_length,
            self._sync_display_checkbox,
            self._qc_columns_checkbox,
        )

        self.filters = FeatureFilterPanel(
            noun="tracks",
            hint="Filter on any per-track column — detection quality, or fit results once you run one.",
        )
        # On release, not per mouse-move: a change re-joins and redraws the
        # whole table, the spatial map and (if synced) the tracks layer.
        self.filters.filtersCommitted.connect(self.host.on_filters_changed)
        self._filter_section = CollapsibleSection("Filters", self.filters, expanded=False)

        self._joint_plot_control = AxisPicker()
        self._joint_plot_control.setToolTip(
            "Any two per-track columns from the table -- track shape, detection "
            "quality, and every fit run so far -- over the tracks currently shown."
        )
        self._joint_plot_control.plotRequested.connect(self._show_joint_plot)
        # Beside the picker rather than in it: `AxisPicker` is qtkit's, and
        # holds only the axes.
        self._joint_style = QComboBox()
        self._joint_style.addItems([style.capitalize() for style in JOINT_STYLES])
        self._joint_style.setToolTip(
            f"Auto: points up to {DENSITY_MIN_POINTS - 1} tracks, a 2D histogram from "
            f"{DENSITY_MIN_POINTS} (bins with fewer than 3 tracks drawn as points).\n"
            "Points: every track as a dot over a density contour.\n"
            "Density: the 2D histogram at any count."
        )
        style_form = QFormLayout()
        style_form.setContentsMargins(0, 0, 0, 0)
        style_form.addRow("show as:", self._joint_style)
        plot_body = QWidget()
        plot_layout = QVBoxLayout(plot_body)
        plot_layout.setContentsMargins(0, 0, 0, 0)
        plot_layout.addLayout(style_form)
        plot_layout.addWidget(self._joint_plot_control)
        self._plot_section = CollapsibleSection("Joint plot", plot_body, expanded=False)

        self._model = _UnitHeaderModel()
        # Can carry 40+ columns after three fits (hence fixed-width
        # columns), and is the one thing here that should soak up spare
        # height while giving all of it back on demand.
        self.table = table_view(self._model)
        self.table.selectionModel().selectionChanged.connect(self._on_selection_changed)
        # Folded by default: the rows are for troubleshooting a run, not
        # for reading every time, and unfolded they take most of the dock.
        # Selection still works folded -- a track clicked in the viewer
        # selects its row, and the count line below names it.
        self._table_section = CollapsibleSection("Table", self.table, expanded=False)

        self._count_label = status_label("")

        layout = QVBoxLayout()
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(3)
        layout.addWidget(control_row)
        layout.addWidget(self._filter_section)
        layout.addWidget(self._plot_section)
        layout.addWidget(self._table_section, 1)
        layout.addWidget(self._count_label)
        layout.addStretch(0)
        self.setLayout(layout)

        for section in (self._table_section, self._filter_section, self._plot_section):
            section.toggled.connect(lambda _expanded: QTimer.singleShot(0, self._fit_height))
        self._fit_height()

    def _fit_height(self) -> None:
        """With the table folded, cap this pane at its natural height so the
        splitter hands everything below it to the analysis tabs, rather
        than leaving a table-sized gap; unfolded, the cap comes off and the
        splitter is draggable again. Re-run whenever a section folds, since
        the natural height changes with it."""
        # Folded, the section must not claim the stretch either, or it
        # parks a gap under its header.
        expanded = self._table_section.is_expanded()
        self.layout().setStretchFactor(self._table_section, 1 if expanded else 0)
        if expanded:
            self.setMaximumHeight(_QWIDGETSIZE_MAX)
        else:
            layout = self.layout()
            layout.activate()
            # At the width it actually has: the flow rows wrap, and a plain
            # sizeHint doesn't know by how much.
            height = (
                layout.totalHeightForWidth(self.width())
                if layout.hasHeightForWidth() and self.width() > 0
                else self.sizeHint().height()
            )
            self.setMaximumHeight(height)

    def resizeEvent(self, event) -> None:  # noqa: N802
        super().resizeEvent(event)
        if event.size().width() != event.oldSize().width() and not self._table_section.is_expanded():
            QTimer.singleShot(0, self._fit_height)

    def min_track_length(self) -> int:
        return self._min_track_length.value()

    def set_saved_filters(self, min_track_length: int, ranges: dict) -> None:
        """A saved analysis's cuts, put back silently -- the caller
        refreshes (`host.on_filters_changed`) once."""
        blocked = self._min_track_length.blockSignals(True)
        self._min_track_length.setValue(min_track_length)
        self._min_track_length.blockSignals(blocked)
        self.filters.set_filters(ranges or None)

    def sync_display_enabled(self) -> bool:
        return self._sync_display_checkbox.isChecked()

    def show_qc_columns(self) -> bool:
        return self._qc_columns_checkbox.isChecked()

    def set_qc_columns(self, columns: list[str]) -> None:
        """Which columns the "QC columns" checkbox hides, and whether there
        are any to hide at all."""
        self._qc_columns = list(columns)
        self._qc_columns_checkbox.setEnabled(bool(columns))

    def hidden_columns(self) -> list[str]:
        return [] if self.show_qc_columns() else self._qc_columns

    def filtered_track_ids(self) -> Optional[set]:
        """Track ids passing this pane's histogram cuts, or `None` for no
        cut. Read against the unfiltered joined table the host keeps
        (`DiffusionAnalysisWidget._joined_track_df`) rather than the
        displayed one, which has already had the other filters applied --
        filtering a filtered table would make each cut depend on the order
        the others were dragged in."""
        df = self.host.joined_track_df
        filters = self.filters.filters()
        if not filters or df is None or df.height == 0:
            return None
        return set(df.filter(filter_mask(df, filters))["track_id"].to_list())

    def set_filter_source(self, df: Optional[pl.DataFrame]) -> None:
        """Point the histograms at the current joined table. Silent, so
        re-running a fit (which adds columns) doesn't re-emit a filter
        change while `_rebuild_track_table` is midway through one."""
        self.filters.set_source(df)

    def reset(self) -> None:
        self._min_track_length.blockSignals(True)
        self._min_track_length.setValue(1)
        self._min_track_length.blockSignals(False)
        self._sync_display_checkbox.blockSignals(True)
        self._sync_display_checkbox.setChecked(False)
        self._sync_display_checkbox.blockSignals(False)
        self._qc_columns_checkbox.blockSignals(True)
        self._qc_columns_checkbox.setChecked(False)
        self._qc_columns_checkbox.blockSignals(False)
        self._qc_columns = []
        self.filters.set_filters(None)
        self.filters.set_source(None)
        self._model.clear()
        self._displayed_df = None
        self._joint_plot_control.clear()
        self._count_label.setText("")

    def set_dataframe(self, df: pl.DataFrame, total: int) -> None:
        current = self.host.selected_track_id
        hidden = set(self.hidden_columns())
        self._displayed_df = df
        self._model.set_frame(df.select([c for c in df.columns if c not in hidden]))
        self._total = total
        style_status_label(
            self._count_label, "ok" if df.height else "caution" if total else "neutral"
        )
        if current is not None:
            self.select_track_id(current)
        self._update_count_label()
        QTimer.singleShot(0, self._fit_height)

    def _update_count_label(self) -> None:
        """"n of N tracks", plus the selected track when there is one --
        with the table folded, this line is the only place the selection
        the track plots act on is written down."""
        if self._displayed_df is None:
            return
        text = f"{self._displayed_df.height} of {self._total} tracks"
        rows = self.table.selectionModel().selectedRows()
        if rows:
            track_id = self._model.row_dict(rows[0].row()).get("track_id")
            if track_id is not None:
                text += f" · track {int(track_id)} selected"
        self._count_label.setText(text)

    def set_plot_columns(
        self, df: pl.DataFrame, prefer_x: Optional[str] = None, prefer_y: Optional[str] = None
    ) -> None:
        """Offer every numeric column of the joined table (hidden QC columns
        included) as a joint-plot axis, keeping the current choice unless a
        fit that just finished names a better default."""
        columns = [c for c in numeric_columns(df) if c not in ("y_px", "x_px")]
        self._joint_plot_control.set_columns(
            columns,
            prefer_x=prefer_x if prefer_x in columns else None,
            prefer_y=prefer_y if prefer_y in columns else None,
        )

    def _show_joint_plot(self) -> None:
        df = self._displayed_df
        x_col, y_col, log_x, log_y = self._joint_plot_control.selection()
        if df is None or not x_col or not y_col:
            return
        usable = df.select(x_col, y_col).drop_nulls()
        if log_x:
            usable = usable.filter(pl.col(x_col) > 0)
        if log_y:
            usable = usable.filter(pl.col(y_col) > 0)
        if usable.height < 2:
            self._count_label.setText(
                f"not enough tracks with both {x_col} and {y_col}"
                + (" (> 0 for log)" if log_x or log_y else "")
                + " to plot"
            )
            style_status_label(self._count_label, "caution")
            return
        # No `title=`: `plot_property_joint` then titles the panel with
        # both axes' own labels (quantity + unit), which says more than
        # "Tracks" does when the axes are picked at runtime.
        figure = plot_property_joint(
            df, x_col, y_col, log_x=log_x, log_y=log_y, style=self._joint_style.currentText().lower(),
            references=floor_references(df, (x_col, y_col)),
        )
        if self._joint_plot_window is None:
            self._joint_plot_window = PlotWindow("Tracks: joint plot", parent=self)
        self._joint_plot_window.show_figure(figure)

    def _on_selection_changed(self, *_args) -> None:
        self._update_count_label()
        if self._suppress_selection_signal:
            return
        indexes = self.table.selectionModel().selectedRows()
        if not indexes:
            return
        track_id = self._model.row_dict(indexes[0].row()).get("track_id")
        if track_id is not None:
            self.host.on_table_row_selected(int(track_id))

    def select_track_id(self, track_id: int) -> None:
        row = self._model.find_row("track_id", track_id)
        if row is None:
            return
        self._suppress_selection_signal = True
        self.table.selectRow(row)
        self.table.scrollTo(self._model.index(row, 0))
        self._suppress_selection_signal = False


_POSTERIOR_HELP = (
    "<b>Brownian D, the standard quantification.</b> The motion's shape (&alpha;) is on "
    "the <b>α · D</b> tab, a separate likelihood."
    "<br><br><b>Per track</b>: the track's likelihood over D. Normalized over the grid it is "
    "also the track's posterior under a flat prior in ln D, so <i>D_mean</i> is E[D] under "
    "that prior and <b>low/high</b> are its 5% and 95% quantiles: a 90% credible interval. The "
    "likelihood is exact: each frame's localization error and the motion blur of "
    "the exposure are both modelled. A short track has a wide interval, and that "
    "width is the honest answer, not a failure."
    "<br><br><b>Grid</b>: each likelihood is evaluated on a grid in ln D, and the flat "
    "prior is zero outside its range &mdash; so <i>D min</i>/<i>D max</i> are part of "
    "the analysis, not a numerical detail. A track whose likelihood is cut by an edge is "
    "marked in <i>D_grid_edge</i> with the edge that cuts it: <i>low</i> means read its "
    "numbers as upper bounds, <i>high</i> as lower bounds. Near-immobile tracks reach "
    "<i>D min</i> this way, since localization error only lets the data bound D from "
    "above. Each track's one point estimate is its flat-prior mean <i>D_mean</i>, the "
    "summary a grid edge barely moves; under the flat prior it reads high for short "
    "tracks, so don't average it &mdash; the Ensemble is the average. These are diffusionkit's <tt>GridPostOptions</tt> "
    "fields, saved with the analysis, so a script can repeat the run exactly."
    "<br><br><b>Ensemble</b>: the population is the tracks' log-likelihoods added up "
    "under a model of how D is spread across them &mdash; never a histogram of their "
    "medians (a short track's median sits where the prior puts it) or an average of "
    "their normalized likelihoods. <i>Log-normal</i>: ln D is normal across tracks; its median D "
    "and spread σ (in ln D) come with intervals, and each track's own measurement "
    "noise is taken out by the model, not counted as spread. σ near 0 means one "
    "shared D describes the tracks. <i>Shared D</i>: one D for every track. When the "
    "tracks differ it lands near their mean D with an interval far too narrow, so read "
    "it with σ. <i>Deconvolved</i>: a smooth density of any shape whose smoothness the "
    "data choose (Laplace evidence), with its pointwise 90% band &mdash; the check on "
    "the log-normal's shape: two modes there mean the log-normal's numbers describe the "
    "wrong shape. A peak narrower than the tracks can resolve comes out as wide as that "
    "resolution, and below the localization floor the band widens because the tracks "
    "cannot tell those D apart. It takes a second or two per group, so the summary and "
    "figures update shortly after a filter change."
    "<br><br><b>By length</b>: the population deconvolved within each track-length group "
    "(3&ndash;4, 5&ndash;9, 10&ndash;19, 20+ frames), stacked by the groups' shares. A group "
    "with few tracks is mostly the deconvolution's smoothness prior. Fast particles leave the focal depth within a few frames, "
    "so short tracks come mostly from fast particles and long ones from slow particles. "
    "Its window shares the groups by <i>tracks</i> (the default, the usual per-trajectory "
    "reading) or by <i>detections</i> (a track once per frame, so long tracks weigh more: "
    "the make-up of the spots seen in focus at a moment); within a group each track counts once. Neither is the share of particles: a fast particle "
    "leaves the focus and may come back as another track, a slow one stays as one long "
    "track. Tracks shorter than <i>min points</i> are in neither."
    "<br><br><b>Localization floor</b> (<i>D_floor_um2_s</i>): the D at which a track's "
    "motion per frame equals its localization noise, &lt;σ²&gt; / (dt &minus; exposure/3) "
    "from its own SDs. Every D axis shows it as a thin dotted line at the tracks' median. "
    "It is not a resolution limit: information on D accumulates over a track's steps, "
    "and over the tracks a population pools, so D below it is still resolved. What it "
    "marks is accuracy: below it most of each step's variance is localization noise "
    "being subtracted, so D leans on the SDs being right &mdash; it moves with the "
    "square of any error in them, a bias that more frames do not average away."
    "<br><br>The classic MSD analysis is on the <b>MSD</b> tab."

)


class _LogSpinBox(QDoubleSpinBox):
    """A positive value spanning decades (a D grid edge): shown as `%g`
    (1e-04, 10), typed in any float notation, and stepped by a factor of
    10 -- a linear spinbox's fixed decimals and additive steps suit
    neither end of 1e-4 to 10."""

    def __init__(self, value: float, minimum: float, maximum: float, tooltip: str = "") -> None:
        super().__init__()
        self.setDecimals(12)  # the stored precision; the text is `%g`
        self.setRange(minimum, maximum)
        self.setValue(value)
        self.setToolTip(tooltip)
        # Its size hint comes from the range ends' short text (1e-09),
        # which clips a value like 0.0001.
        self.setFixedWidth(_LOG_SPIN_WIDTH)

    def textFromValue(self, value: float) -> str:  # noqa: N802
        return f"{value:g}"

    def valueFromText(self, text: str) -> float:  # noqa: N802
        return float(text)

    def validate(self, text: str, pos: int):
        try:
            value = float(text)
        except ValueError:
            return QValidator.State.Intermediate, text, pos
        if self.minimum() <= value <= self.maximum():
            return QValidator.State.Acceptable, text, pos
        return QValidator.State.Intermediate, text, pos

    def stepBy(self, steps: int) -> None:  # noqa: N802
        self.setValue(self.value() * 10.0**steps)


_LOG_SPIN_WIDTH = 104


class _AcquisitionRow(QWidget):
    """The run inputs both posterior tabs share, above the tabs: the camera
    **exposure** and the shortest track a fit takes (`min points`).

    The exposure is the one input not already on the layer -- separate
    from the frame interval, and one every posterior depends on: both model
    the blur of a continuous exposure, so treating 20 ms as instantaneous
    biases D low. It is pre-filled from the layer's metadata and otherwise
    has to be typed -- the box starts at "not set", never at 0, and the
    Run buttons stay off until it has a value. `changed` fires on any edit."""

    changed = Signal()

    # The exposure box's "not set" value -- one step below 0, which is a
    # legitimate (stroboscopic) exposure and must not double as "unknown".
    _EXPOSURE_UNSET = -0.0001

    def __init__(self, host: "DiffusionAnalysisWidget") -> None:
        super().__init__()
        self.host = host
        # What the layer said, so the exposure note can say where the box's
        # value came from.
        self._layer_exposure_s: Optional[float] = None

        self._exposure = double_spinbox(
            self._EXPOSURE_UNSET, self._EXPOSURE_UNSET, 3600.0, 0.001, decimals=4, suffix=" s",
            tooltip="Camera exposure per frame -- how long the sensor integrates, not\n"
            "the frame interval. Both runs (D and α · D) model the blur of a\n"
            "continuous exposure; entering 0 when the camera exposed for 20 ms\n"
            "biases D low.\n\n"
            "Pre-filled from the layer when the file (or the image panel's\n"
            "override) recorded it.",
        )
        self._exposure.setSpecialValueText("not set")
        self._exposure.valueChanged.connect(lambda _v: self.refresh())
        self._exposure_note = status_label("")

        # A fit requirement, not a display filter: shorter tracks come back
        # `excluded`, and are counted. Distinct from the tracks pane's
        # `min length`, which only decides what the table shows.
        self._min_frames = QSpinBox()
        self._min_frames.setRange(MIN_FRAMES, 10_000)
        self._min_frames.setValue(MIN_FRAMES)
        self._min_frames.setToolTip(
            "Tracks with fewer localizations than this are excluded from a fit\n"
            f"(and counted as such). {MIN_FRAMES} is diffusionkit's own minimum; a short\n"
            "track just gets a wide likelihood, so there is no need to raise it for accuracy."
        )
        self._min_frames.valueChanged.connect(lambda _v: self.changed.emit())

        # A flow row rather than a form: a form's field column is too narrow
        # in a dock for these controls, and clipped them.
        row = flow_row(QLabel("exposure"), self._exposure, QLabel("min points"), self._min_frames)
        layout = QVBoxLayout()
        layout.setContentsMargins(6, 4, 6, 0)
        layout.setSpacing(2)
        layout.addWidget(row)
        layout.addWidget(self._exposure_note)
        self.setLayout(layout)
        self.refresh()

    @property
    def min_frames(self) -> int:
        """The shortest track a fit takes, as the control stands."""
        return self._min_frames.value()

    def set_min_frames(self, value: int) -> None:
        self._min_frames.setValue(value)

    def set_layer_exposure(self, exposure_s: Optional[float]) -> None:
        """What the newly loaded layer records -- pre-fills the box, or
        parks it on "not set" so the last layer's value can't carry over
        to an acquisition it doesn't describe."""
        self._layer_exposure_s = exposure_s
        blocked = self._exposure.blockSignals(True)
        self._exposure.setValue(exposure_s if exposure_s is not None else self._EXPOSURE_UNSET)
        self._exposure.blockSignals(blocked)
        self.refresh()

    def exposure_s(self) -> Optional[float]:
        value = self._exposure.value()
        return value if value >= 0 else None

    def run_exposure_s(self) -> Optional[float]:
        """`exposure_s` as a run uses it (clamped to the frame interval), or
        None when a run is not possible."""
        return self._exposure_for_run()[0]

    def _exposure_for_run(self) -> tuple[Optional[float], str, str]:
        """`(exposure to run with, note, level)`. None when the run can't
        go ahead, with the note saying why."""
        exposure = self.exposure_s()
        dt = self.host.dt_s
        if exposure is None:
            return None, "exposure not recorded on this layer — enter the camera exposure to run", "error"
        if exposure > dt * (1 + EXPOSURE_CLAMP_FRACTION):
            return (
                None,
                f"exposure longer than the frame interval ({units.fmt_unit(dt, 's/frame')}) — check both",
                "error",
            )
        if exposure > dt:
            return (
                dt,
                f"{units.fmt_unit(exposure, units.SECONDS)} is within 1% over the frame "
                f"interval — run with exposure = interval ({units.fmt_unit(dt, units.SECONDS)})",
                "caution",
            )
        if self._layer_exposure_s is not None and exposure == self._layer_exposure_s:
            note = "exposure from the layer's metadata"
        elif exposure == 0:
            return exposure, "exposure 0 = instantaneous (stroboscopic) — no blur modelled", "caution"
        else:
            note = "exposure entered here — not recorded on the layer"
        return exposure, note, "neutral"

    def refresh(self) -> None:
        """Restate the exposure note, and tell the tabs their Run may have changed."""
        _exposure, note, level = self._exposure_for_run()
        self._exposure_note.setText(note)
        style_status_label(self._exposure_note, level)
        self.changed.emit()


class _PosteriorTab(QWidget):
    """diffusionkit's grid posteriors (`diffusion.analyze_posteriors`):
    per-track Brownian D with its 90% interval, and the ensemble read
    across tracks -- the standard quantification. Its exposure and min
    points are the shared `_AcquisitionRow`'s.

    The summary and the Ensemble figure are read over the
    tracks the tracks pane currently passes (and grouped by region class
    when there are several), so a filter change updates them without a
    re-run: the per-track posteriors don't depend on which other tracks
    are in view. The ensembles behind them are deconvolved on a worker
    thread (`_ensemble_worker`), a second or more each."""

    def __init__(self, host: "DiffusionAnalysisWidget") -> None:
        super().__init__()
        self.host = host
        self._analysis: Optional[PosteriorAnalysis] = None
        self._summary_values: Optional[dict] = None
        self._summary_by_group: Optional[dict] = None
        self._ensemble_window: Optional[PlotWindow] = None
        self._length_window: Optional[PlotWindow] = None
        # The by-length split's worker (one at a time), and whether the
        # filters or the weight changed while it ran.
        self._length_worker = None
        self._length_stale = False
        self._track_window: Optional[PlotWindow] = None
        # The summary's ensembles, computed off the GUI thread: the running
        # worker, and whether the filters changed while it ran.
        self._summary_worker = None
        self._summary_stale = False

        # The likelihood grid -- diffusionkit's `GridPostOptions` fields,
        # read when Run is pressed. D's range is the flat prior's support,
        # so it stays in view.
        grid_default = GridPostOptions()
        d_range_tip = (
            "The range of D (µm²/s) the likelihood is evaluated over -- the flat\n"
            "prior's support, so it is part of the analysis: a track whose\n"
            "likelihood reaches an edge is cut there (and flagged in D_grid_edge).\n"
            f"diffusionkit's default: {grid_default.D_min_um2_s:g} to {grid_default.D_max_um2_s:g}."
        )
        self._grid_D_min = _LogSpinBox(grid_default.D_min_um2_s, 1e-9, 1e4, tooltip=d_range_tip)
        self._grid_D_max = _LogSpinBox(grid_default.D_max_um2_s, 1e-9, 1e4, tooltip=d_range_tip)
        self._grid_n_D = _ispin(
            grid_default.n_D, 2, 100_000,
            tooltip="Grid points in ln D, spaced evenly between D min and D max.\n"
            f"diffusionkit's default {grid_default.n_D} gives ~2.3% steps over its default range.",
        )
        grid_form = _compact_form(QFormLayout())
        grid_form.setLabelAlignment(Qt.AlignmentFlag.AlignRight)
        grid_form.addRow("D min (µm²/s)", self._grid_D_min)
        grid_form.addRow("D max (µm²/s)", self._grid_D_max)
        grid_form.addRow("D points", self._grid_n_D)
        self._grid_reset = QPushButton("default grid")
        self._grid_reset.setToolTip("diffusionkit's default grid (GridPostOptions()).")
        self._grid_reset.clicked.connect(lambda: self.set_grid(GridPostOptions()))
        self._grid_status = status_label("")
        for box in self._grid_boxes():
            box.valueChanged.connect(lambda _v: self._on_grid_changed())

        self._run_button = QPushButton("Run likelihoods")
        self._run_button.clicked.connect(self._run)
        self._status = status_label("")
        self._summary = status_label("")
        self._summary.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)

        self._ensemble_button = QPushButton("Ensemble")
        self._ensemble_button.setToolTip(
            "The log-normal population (median D and spread), the deconvolved\n"
            "distribution and the shared D, with the localization floor,\n"
            "over the tracks the filters pass, one row per region class."
        )
        self._ensemble_button.clicked.connect(self._show_ensemble)
        self._track_button = QPushButton("Track")
        self._track_button.setToolTip(
            "The selected track's likelihood over D. Stays open and follows the selection."
        )
        self._track_button.clicked.connect(self._show_track)
        self._length_button = QPushButton("By length")
        self._length_button.setToolTip(
            "The tracks' own likelihoods stacked by track length, and each\n"
            "length's own distribution -- which tracks each part of the\n"
            "distribution comes from -- over the tracks the filters pass, one\n"
            "row per region class."
        )
        self._length_button.clicked.connect(self._show_by_length)
        # Lives in the by-length window, the only figure it changes.
        self._length_weight = QComboBox()
        for weight, label in zip(LENGTH_WEIGHTS, _LENGTH_WEIGHT_LABELS):
            self._length_weight.addItem(label, weight)
        self._length_weight.setToolTip(
            "Each track once: every particle track is one sample, and the stack\n"
            "is the sum of the tracks' own likelihoods -- the usual\n"
            "per-trajectory reading. Each detection: a track counts once per\n"
            "frame, so long tracks weigh more -- the make-up of the spots seen in\n"
            "focus at a moment, where fast particles (short tracks, out of focus\n"
            "sooner) weigh less."
        )
        self._length_weight.currentIndexChanged.connect(lambda _i: self._refresh_length_window())
        plot_row = flow_row(
            QLabel("plot:"),
            self._ensemble_button,
            self._length_button,
            self._track_button,
        )

        help_text = note_label(_POSTERIOR_HELP)
        help_text.setTextFormat(Qt.TextFormat.RichText)
        self._help = CollapsibleSection("Reading the likelihoods", help_text, expanded=False)

        layout = QVBoxLayout()
        layout.setContentsMargins(6, 6, 6, 6)
        layout.setSpacing(4)
        layout.addLayout(grid_form)
        layout.addWidget(self._grid_reset, alignment=Qt.AlignmentFlag.AlignLeft)
        layout.addWidget(self._grid_status)
        layout.addWidget(self._run_button)
        layout.addWidget(self._status)
        layout.addWidget(self._summary)
        layout.addWidget(plot_row)
        layout.addWidget(self._help)
        layout.addStretch()
        self.setLayout(layout)
        self._refresh_plot_buttons()
        self.refresh_inputs()

    def showEvent(self, event) -> None:  # noqa: N802
        # The image panel's exposure box writes into the layer's metadata,
        # which napari doesn't announce -- so look again whenever this tab
        # comes into view.
        super().showEvent(event)
        self.host.sync_layer_exposure()

    @property
    def analysis(self) -> Optional[PosteriorAnalysis]:
        return self._analysis

    @property
    def summary_values(self) -> Optional[dict]:
        return self._summary_values

    @property
    def summary_by_group(self) -> Optional[dict]:
        return self._summary_by_group

    def _grid_boxes(self) -> tuple:
        return (self._grid_D_min, self._grid_D_max, self._grid_n_D)

    def options(self) -> GridPostOptions:
        """The next run's `GridPostOptions`, from the controls. Raises
        ValueError for an invalid grid (see `_on_grid_changed`)."""
        grid = dict(
            D_min_um2_s=self._grid_D_min.value(),
            D_max_um2_s=self._grid_D_max.value(),
            n_D=self._grid_n_D.value(),
        )
        return posterior_options(self.host.min_frames, grid)

    def set_grid(self, options: GridPostOptions) -> None:
        values = (options.D_min_um2_s, options.D_max_um2_s, options.n_D)
        for box, value in zip(self._grid_boxes(), values):
            blocked = box.blockSignals(True)
            box.setValue(value)
            box.blockSignals(blocked)
        self._on_grid_changed()

    def _on_grid_changed(self) -> None:
        """Say whether the grid is valid, and whether the analysis shown
        was run on a different one (its numbers are that grid's)."""
        try:
            options = self.options()
        except ValueError as exc:
            self._grid_status.setText(str(exc))
            style_status_label(self._grid_status, "error")
            self.refresh_inputs()
            return
        ran = self._analysis.options if self._analysis is not None else None
        if ran is not None and grid_record(ran) != grid_record(options):
            self._grid_status.setText(
                f"shown: run on D {ran.D_min_um2_s:g}–{ran.D_max_um2_s:g} µm²/s, {ran.n_D} points — Run to use this grid"
            )
            style_status_label(self._grid_status, "caution")
        else:
            self._grid_status.setText("")
            style_status_label(self._grid_status)
        self.refresh_inputs()

    def reset(self) -> None:
        self._analysis = None
        self._summary_values = None
        self._summary_by_group = None
        self._status.setText("")
        style_status_label(self._status)
        self._summary.setText("")
        self._refresh_plot_buttons()
        self._on_grid_changed()

    def refresh_inputs(self) -> None:
        exposure = self.host.run_exposure_s()
        try:
            self.options()
            grid_ok = True
        except ValueError:
            grid_ok = False
        self._run_button.setEnabled(exposure is not None and grid_ok and self.host.has_tracks)

    def _refresh_plot_buttons(self) -> None:
        has_run = self._analysis is not None and len(self._analysis.fitted_ids) > 0
        self._ensemble_button.setEnabled(has_run)
        self._length_button.setEnabled(has_run)
        self._track_button.setEnabled(has_run)

    def report_saved(self, text: str) -> None:
        self._status.setText(text)
        style_status_label(self._status, "ok")

    def report_error(self, text: str) -> None:
        self._status.setText(text)
        style_status_label(self._status, "error")

    def report_caution(self, text: str) -> None:
        self._status.setText(text)
        style_status_label(self._status, "caution")

    def show_loaded_summary(self, text: str) -> None:
        self._summary.setText(text)

    def _run(self) -> None:
        tracks = self.host.diffkit_tracks_for_fit()
        exposure = self.host.run_exposure_s()
        if tracks is None or exposure is None:
            return
        try:
            options = self.options()
        except ValueError as exc:
            self.report_error(f"grid: {exc}")
            return
        self._status.setText("running…")
        style_status_label(self._status)
        worker = _run_posterior_worker(
            tracks,
            self.host.dt_s,
            exposure,
            options,
            self.host.progress_callback,
        )
        self.host.start_worker(worker, self._on_finished, self._on_error, [self._run_button], "likelihoods")

    def _on_finished(self, analysis: PosteriorAnalysis) -> None:
        n_ok = self._adopt(analysis)
        self._status.setText(f"{n_ok} of {analysis.fits.height} tracks fitted")
        style_status_label(self._status, "ok" if n_ok else "caution")
        self.refresh_summary()
        if n_ok:
            self._show_ensemble()

    def _adopt(self, analysis: PosteriorAnalysis) -> int:
        """Make `analysis` this tab's, and hand its per-track columns to
        the host. Returns how many tracks were fitted."""
        self._analysis = analysis
        self._refresh_plot_buttons()
        self._on_grid_changed()
        self.host.set_posterior_results(analysis, posterior_results_table(analysis, None))
        return len(analysis.fitted_ids)

    def restore(self, saved: SavedAnalysis) -> None:
        """A bundle's saved analysis, reopened (see the module docstring):
        as if its run had just finished here, with the controls set to what
        it was run and summarized with, so Run re-fits the same way. The
        caller refreshes the summary once the filters are back too."""
        analysis = saved.analysis
        self.host.acquisition.set_min_frames(analysis.min_frames)
        n_ok = self._adopt(analysis)
        self.set_grid(analysis.options)
        self._status.setText(
            f"saved analysis loaded: {n_ok} of {analysis.fits.height} tracks fitted, "
            f"exposure {units.fmt_unit(analysis.acquisition.exposure_s, units.SECONDS)} — Run to re-fit"
        )
        style_status_label(self._status, "ok")

    def refresh_summary(self) -> None:
        """Recompute the population summary over the tracks the pane passes
        -- called after a run and whenever the filters change. Their
        ensembles are deconvolved on a worker first (`_ensemble_worker`);
        changes while it runs coalesce into one more pass."""
        if self._analysis is None:
            return
        if self._summary_worker is not None:
            self._summary_stale = True
            return
        analysis = self._analysis
        ids = self.host.combined_filtered_track_ids()
        groups = self.host.group_track_ids(ids) or {}
        shown = self._summary.text().removesuffix(_UPDATING)
        self._summary.setText(shown + _UPDATING if shown else _UPDATING.strip())
        worker = _ensemble_worker(analysis, [ids, *groups.values()])
        worker.returned.connect(lambda _r: self._ensembles_ready(analysis))
        worker.errored.connect(self._ensembles_failed)
        self._summary_worker = worker
        worker.start()

    def _ensembles_failed(self, exc: Exception) -> None:
        self._summary_worker = None
        self._summary_stale = False
        self._status.setText(f"ensemble failed: {exc}")
        style_status_label(self._status, "error")

    def _ensembles_ready(self, analysis: PosteriorAnalysis) -> None:
        self._summary_worker = None
        if self._summary_stale or analysis is not self._analysis:
            self._summary_stale = False
            self.refresh_summary()
            return
        ids = self.host.combined_filtered_track_ids()
        self._summary_values = summarize(self._analysis, ids)
        groups = self.host.group_track_ids(ids)
        self._summary_by_group = (
            {name: summarize(self._analysis, group_ids) for name, group_ids in groups.items()}
            if groups
            else None
        )
        self._summary.setText(
            _format_posterior_summary(self._summary_values, self._analysis)
            + _format_by_group(self._summary_by_group)
        )
        if self._ensemble_window is not None and self._ensemble_window.isVisible():
            self._show_ensemble()
        self._refresh_length_window()

    def _panels(self) -> list[dict]:
        """`ensemble_panels` over the tracks the filters pass, one per
        region class when there are several -- or [] (and says so)."""
        if self._analysis is None:
            return []
        ids = self.host.combined_filtered_track_ids()
        groups = self.host.plot_groups(ids)
        panels = ensemble_panels(self._analysis, groups)
        if not panels:
            self._status.setText("no fitted tracks pass the current filters")
            style_status_label(self._status, "caution")
        return panels

    def _show_ensemble(self) -> None:
        panels = self._panels()
        if not panels:
            return
        figure = plot_d_ensemble(self._analysis.D_grid_um2_s, panels)
        if self._ensemble_window is None:
            self._ensemble_window = PlotWindow("D: ensemble", parent=self)
        fit_window_to_figure(self._ensemble_window, figure)
        self._ensemble_window.show_figure(figure)

    def _show_by_length(self) -> None:
        """The by-length figure: its compositions are computed on a worker
        first (`_length_worker`), then drawn."""
        if self._analysis is None:
            return
        if self._length_worker is not None:
            self._length_stale = True
            return
        analysis = self._analysis
        weight = self._length_weight.currentData()
        ids = self.host.combined_filtered_track_ids()
        groups = self.host.plot_groups(ids)
        self._status.setText("splitting by track length…")
        style_status_label(self._status)
        worker = _length_worker(analysis, list(groups.values()), weight)
        worker.returned.connect(lambda _r: self._length_ready(analysis, weight))
        worker.errored.connect(self._length_failed)
        self._length_worker = worker
        worker.start()

    def _length_failed(self, exc: Exception) -> None:
        self._length_worker = None
        self._length_stale = False
        self._status.setText(f"by-length split failed: {exc}")
        style_status_label(self._status, "error")

    def _length_ready(self, analysis: PosteriorAnalysis, weight: str) -> None:
        self._length_worker = None
        if self._length_stale or analysis is not self._analysis or weight != self._length_weight.currentData():
            self._length_stale = False
            self._show_by_length()
            return
        self._status.setText("")
        style_status_label(self._status)
        ids = self.host.combined_filtered_track_ids()
        groups = self.host.plot_groups(ids)
        panels = length_panels(analysis, groups, weight)
        if not panels:
            self._status.setText("no fitted tracks pass the current filters")
            style_status_label(self._status, "caution")
            return
        figure = plot_d_by_length(panels)
        if self._length_window is None:
            self._length_window = PlotWindow("D: by track length", parent=self)
            self._length_window.layout().insertWidget(0, flow_row(QLabel("count"), self._length_weight))
        fit_window_to_figure(self._length_window, figure)
        self._length_window.show_figure(figure)

    def _refresh_length_window(self) -> None:
        """Redraw the by-length figure when it is open (filters or weight changed)."""
        if self._length_window is not None and self._length_window.isVisible():
            self._show_by_length()

    def _show_track(self) -> None:
        track_id = self.host.selected_track_id
        if self._analysis is None:
            return
        if track_id is None:
            self._status.setText("select a track (table or viewer) first")
            style_status_label(self._status, "caution")
            return
        data = track_posterior(self._analysis, track_id)
        if data is None:
            self._status.setText(f"track {track_id} was not fitted (see its posterior_status)")
            style_status_label(self._status, "caution")
            return
        if self._track_window is None:
            self._track_window = PlotWindow("D: selected track", parent=self)
        self._track_window.show_figure(plot_track_posterior(**data))

    def on_track_selected(self) -> None:
        """Follow the selection while the track window is open."""
        if self._track_window is not None and self._track_window.isVisible():
            self._show_track()

    def _on_error(self, exc: Exception) -> None:
        self._status.setText(f"error: {exc}")
        style_status_label(self._status, "error")


def _format_by_group(by_group: Optional[dict]) -> str:
    """One line per region class under the overall summary: each region was
    linked on its own, and whether its motion differs is why it was drawn."""
    if not by_group:
        return ""
    lines = ["", "by region class:"]
    for name, summary in by_group.items():
        line = (
            f"  {name}: {summary['n_tracks']} · median D "
            f"{units.fmt(summary.get('lognormal_D_median_um2_s'), 'D_um2_s')}"
        )
        if summary.get("lognormal_sigma_ln_D") is not None:
            line += f" · σ {summary['lognormal_sigma_ln_D']:.2f}"
        if summary.get("shared_D_median_um2_s") is not None:
            line += f" · shared {summary['shared_D_median_um2_s']:.3g}"
        if summary.get("D_floor_median_um2_s") is not None:
            line += f" · floor {summary['D_floor_median_um2_s']:.2g}"
        lines.append(line)
    return "\n".join(lines)


def _format_posterior_summary(summary: dict, analysis: Optional[PosteriorAnalysis] = None) -> str:
    """The population summary as a few short lines -- counts by
    diffusionkit status first, since excluded/invalid tracks are part of
    the result, not noise to drop."""
    others = {
        key[2:]: value
        for key, value in summary.items()
        if key.startswith("n_")
        and key not in ("n_tracks", "n_ok", "n_detections")
        and not key.startswith("n_D_grid_edge")
        and not key.startswith("n_frames")
    }
    counts = f"{summary.get('n_ok', 0)} fitted"
    if others:
        counts += " · " + " · ".join(f"{count} {status}" for status, count in sorted(others.items()))
    lines = [f"{summary['n_tracks']} tracks: {counts}"]
    if summary.get("n_detections") is not None:
        lines[0] += f" ({summary['n_detections']} detections)"
    if summary.get("n_frames_median") is not None:
        lines.append(
            f"length {summary['n_frames_min']:.0f} / {summary['n_frames_median']:.0f} / "
            f"{summary['n_frames_max']:.0f} {units.POINTS} (min / median / max)"
        )
    edges = {
        "low": "at the low edge (upper bounds)",
        "high": "at the high edge (lower bounds)",
        "both": "at both edges (no information)",
    }
    cut = [f"{summary[f'n_D_grid_edge_{e}']} {what}" for e, what in edges.items() if summary.get(f"n_D_grid_edge_{e}")]
    if cut:
        lines.append(f"cut by the D grid (D_grid_edge): {', '.join(cut)} — their numbers depend on the grid range")
    if summary.get("lognormal_D_median_um2_s") is not None:
        lines.append(
            f"population (log-normal): median D {units.fmt(summary['lognormal_D_median_um2_s'], 'D_um2_s')} "
            f"[{summary['lognormal_D_median_low_um2_s']:.3g}, {summary['lognormal_D_median_high_um2_s']:.3g}] · "
            f"σ(ln D) {summary['lognormal_sigma_ln_D']:.2f} "
            f"[{summary['lognormal_sigma_ln_D_low']:.2f}, {summary['lognormal_sigma_ln_D_high']:.2f}]"
        )
        if summary.get("lognormal_problem"):
            lines.append(f"log-normal: {summary['lognormal_problem']}")
    if summary.get("shared_D_median_um2_s") is not None:
        lines.append(
            f"shared D {summary['shared_D_median_um2_s']:.3g} "
            f"[{summary['shared_D_low_um2_s']:.3g}, {summary['shared_D_high_um2_s']:.3g}] "
            "(one D for every track)"
        )
    if summary.get("D_floor_median_um2_s") is not None:
        lines.append(
            f"localization floor {units.fmt(summary['D_floor_median_um2_s'], 'D_um2_s')} "
            f"(10–90% {summary['D_floor_q10_um2_s']:.2g}–{summary['D_floor_q90_um2_s']:.2g})"
        )
    if analysis is not None:
        acquisition = analysis.acquisition
        lines.append(
            f"dt {units.fmt_unit(acquisition.dt_s, 's/frame')} · exposure "
            f"{units.fmt_unit(acquisition.exposure_s, units.SECONDS)}"
        )
    return "\n".join(lines)


# The by-length window's weights, as its picker reads them (`LENGTH_WEIGHTS`).
_LENGTH_WEIGHT_LABELS = ("each track once", "each detection (long tracks weigh more)")

# Appended to the summary while its ensembles are being deconvolved.
_UPDATING = "\n(updating the ensemble…)"


class _MapTab(QWidget):
    """The spatial map: one point per localization, each carrying its
    track's value of any per-track number a run produced
    (`DiffusionAnalysisWidget.register_spatial_source`) -- the reason this analysis stays inside
    napari next to the image. Nothing to run here; the color range is set
    by dragging the histogram, and a written scale says what the colors
    mean, since a napari Points layer colored by a feature has no legend.

    "Show figure" draws the same coloring in matplotlib
    (`track_map.plot_track_map`): each track a line rather than dots,
    with a colorbar, optionally over the regions, in a window that saves
    it. While that window is open it follows the color-by, range, log and
    filters, after a short pause so a histogram drag redraws once."""

    def __init__(self, host: "DiffusionAnalysisWidget") -> None:
        super().__init__()
        self.host = host
        self._hint = note_label("Pick a Tracks layer — the map colors each track's points by a per-track value.")
        self._color_by_picker = QComboBox()
        self._color_by_picker.setEnabled(False)
        self._color_by_picker.currentTextChanged.connect(self._on_color_by_changed)
        # D spans orders of magnitude across a field of tracks, so a linear
        # histogram is one tall spike at the low end.
        self._map_log_scale_check = QCheckBox("log")
        self._map_log_scale_check.setEnabled(False)
        self._map_log_scale_check.toggled.connect(self._on_map_log_scale_toggled)
        color_form = QFormLayout()
        color_form.setContentsMargins(0, 0, 0, 0)
        color_form.setLabelAlignment(Qt.AlignmentFlag.AlignRight)
        color_form.addRow("color by", flow_row(self._color_by_picker, self._map_log_scale_check))
        self._map_scale_label = status_label("")
        self._map_histogram = HistogramRangeWidget()
        self._map_histogram.setEnabled(False)
        self._map_histogram.rangeChanged.connect(self._on_map_range_changed)
        self._figure_button = QPushButton("Show figure")
        self._figure_button.setEnabled(False)
        self._figure_button.setToolTip(
            "Each track as a line in this color range, with a colorbar,\n"
            "in a window whose toolbar saves it (PNG, PDF, SVG)."
        )
        self._figure_button.clicked.connect(self._show_figure)
        self._regions_check = QCheckBox("regions")
        self._regions_check.setChecked(True)
        self._regions_check.setEnabled(False)
        self._regions_check.setToolTip("Draw the regions the tracks were linked in, from the layer's bundle.")
        self._regions_check.toggled.connect(self._schedule_figure)
        self._figure_window: Optional[PlotWindow] = None
        self._figure_timer = QTimer(self)
        self._figure_timer.setSingleShot(True)
        self._figure_timer.setInterval(250)
        self._figure_timer.timeout.connect(self._refresh_figure)

        layout = QVBoxLayout()
        layout.setContentsMargins(6, 6, 6, 6)
        layout.setSpacing(4)
        layout.addWidget(self._hint)
        layout.addLayout(color_form)
        layout.addWidget(self._map_scale_label)
        layout.addWidget(self._map_histogram)
        layout.addWidget(flow_row(self._figure_button, self._regions_check))
        layout.addStretch()
        self.setLayout(layout)

    def showEvent(self, event) -> None:  # noqa: N802
        # The map layer is drawn once this tab is first looked at, not as
        # soon as there is something to color by (track length, at load).
        super().showEvent(event)
        self.host.show_spatial_map()

    def reset(self) -> None:
        self._color_by_picker.blockSignals(True)
        self._color_by_picker.clear()
        self._color_by_picker.blockSignals(False)
        self._color_by_picker.setEnabled(False)
        self._map_histogram.setEnabled(False)
        self._map_log_scale_check.setEnabled(False)
        self._map_scale_label.setText("")
        self._hint.setVisible(True)
        self._figure_button.setEnabled(False)
        self._regions_check.setEnabled(False)
        if self._figure_window is not None:
            self._figure_window.hide()

    def _on_color_by_changed(self, column: str) -> None:
        if not column:
            return
        self.host.set_map_color_by(column)
        self._refresh_map_histogram(reset_range=True)
        self._schedule_figure()

    def _on_map_range_changed(self, vmin: float, vmax: float) -> None:
        self.host.set_map_contrast_limits(vmin, vmax)
        self._update_map_scale_label(vmin, vmax)
        self._schedule_figure()

    def _on_map_log_scale_toggled(self, enabled: bool) -> None:
        """Re-bin the histogram on a log10 axis. `set_log_scale` is silent
        and may clamp the range off zero/negative values, so the host's
        contrast limits are re-synced from it explicitly."""
        self._map_histogram.set_log_scale(enabled)
        vmin, vmax = self._map_histogram.range()
        self.host.set_map_contrast_limits(vmin, vmax)
        self._update_map_scale_label(vmin, vmax)
        self._schedule_figure()

    def _update_map_scale_label(self, vmin: Optional[float] = None, vmax: Optional[float] = None) -> None:
        column = self._color_by_picker.currentText()
        if not column:
            self._map_scale_label.setText("")
            return
        if vmin is None or vmax is None:
            vmin, vmax = self._map_histogram.range()
        unit = units.unit_of(column)
        self._map_scale_label.setText(
            f"{units.header(column)}: {vmin:.4g} → {vmax:.4g}{' ' + unit if unit else ''}"
        )
        self._map_scale_label.setToolTip(units.tooltip(column))

    def on_spatial_source_registered(self, preferred_color_by: Optional[str] = None) -> None:
        """A run added color choices: repopulate the picker with the union
        of every registered source's columns."""
        self.refresh_color_by_choices(prefer=preferred_color_by)
        self._refresh_map_histogram(reset_range=True)

    def refresh_color_by_choices(self, prefer: Optional[str] = None) -> None:
        columns = self.host.spatial_color_by_columns()
        current = prefer or self._color_by_picker.currentText()
        self._color_by_picker.blockSignals(True)
        self._color_by_picker.clear()
        self._color_by_picker.addItems(columns)
        if current in columns:
            self._color_by_picker.setCurrentText(current)
        elif columns:
            self._color_by_picker.setCurrentText(columns[0])
        self._color_by_picker.blockSignals(False)
        enabled = bool(columns)
        self._hint.setVisible(not enabled)
        self._color_by_picker.setEnabled(enabled)
        self._map_histogram.setEnabled(enabled)
        self._map_log_scale_check.setEnabled(enabled)
        self._figure_button.setEnabled(enabled)
        self._regions_check.setEnabled(enabled and self.host.map_regions() is not None)
        if enabled:
            self.host.set_map_color_by(self._color_by_picker.currentText())

    def refresh_map_histogram(self) -> None:
        """After a filter change: the color range stays as set, only the
        histogram's data follows the new filtered set."""
        self._refresh_map_histogram(reset_range=False)
        self._schedule_figure()

    def _refresh_map_histogram(self, reset_range: bool) -> None:
        values = self.host.map_values_for_histogram()
        if values is None or values.size == 0:
            return
        self._map_histogram.blockSignals(True)
        self._map_histogram.set_data(values)
        if reset_range:
            lo, hi = np.percentile(values, [2, 98])
            if lo >= hi:
                lo, hi = self._map_histogram.data_range()
            self._map_histogram.set_range(float(lo), float(hi))
            self.host.set_map_contrast_limits(float(lo), float(hi))
        self._map_histogram.blockSignals(False)
        self._update_map_scale_label()

    def _schedule_figure(self, *_args) -> None:
        """Redraw the figure once things settle, if its window is open."""
        if self._figure_window is not None and self._figure_window.isVisible():
            self._figure_timer.start()

    def _refresh_figure(self) -> None:
        if self._figure_window is not None and self._figure_window.isVisible():
            self._show_figure()

    def _show_figure(self) -> None:
        vmin, vmax = self._map_histogram.range()
        figure = self.host.track_map_figure(
            vmin, vmax, log=self._map_log_scale_check.isChecked(),
            regions=self._regions_check.isEnabled() and self._regions_check.isChecked(),
        )
        if figure is None:
            return
        if self._figure_window is None:
            self._figure_window = PlotWindow("Map: tracks", parent=self)
            fit_window_to_figure(self._figure_window, figure)
        self._figure_window.show_figure(figure)


def _same_folder(a: Optional[Path], b: Optional[Path]) -> bool:
    if a is None or b is None:
        return False
    a, b = Path(a), Path(b)
    try:
        return a == b or a.resolve() == b.resolve()
    except OSError:
        return a == b


class _RegionRow(QWidget):
    """Which region the analysis is of, at the top of the widget where every
    tab sits under it: `Region: [anterior proximal primary dendrite]`, and a
    line saying how many tracks that is and where its analysis is saved.

    Two kinds of choice share the menu:

    - **Regions in the loaded tracks.** Tracks that span several region
      classes (a session not saved yet, or a bundle of all regions
      together) can be analyzed one region at a time: picking one restricts
      every fit, plot, table row and saved population to its tracks (the
      footer's "restrict to filtered" is about the filters, not this), or
      all of them compared, one row per region in each figure.
    - **The movie's other saved regions.** A movie saved within regions has
      one bundle per region (`results/<region>/<movie>/`), each with its own
      tracks and its own analysis. Picking another region's bundle asks the
      experiment list to show it (`viewer.region_bundle_provider`) -- as its
      "Results shown" does, out of sight behind this dock -- after asking
      whether to drop an analysis that is not saved.

    Hidden when there is nothing to say: a whole-field run with no regions."""

    def __init__(self, host: "DiffusionAnalysisWidget") -> None:
        super().__init__()
        self.host = host
        self._picked: Optional[str] = None
        self._provider = None
        self.combo = QComboBox()
        self.combo.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Fixed)
        font = self.combo.font()
        font.setBold(True)
        self.combo.setFont(font)
        self.combo.setToolTip(
            "The region being analyzed: every fit, plot and saved number below is of\n"
            "its tracks. Regions in the loaded tracks restrict the analysis to one of\n"
            "them (or compare them all); the movie's other saved regions open that\n"
            "region's own results bundle, with its own tracks and analysis."
        )
        self.combo.activated.connect(self._on_activated)
        self.note = status_label("")
        row = QHBoxLayout()
        row.setContentsMargins(0, 0, 0, 0)
        label = QLabel("Region:")
        label.setFont(font)
        row.addWidget(label)
        row.addWidget(self.combo, 1)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(1)
        layout.addLayout(row)
        layout.addWidget(self.note)
        self.setVisible(False)

    def picked_class(self) -> Optional[str]:
        """The region class the analysis is restricted to, among several loaded; None for all of them."""
        return self._picked

    def reset(self) -> None:
        """New tracks: analyze all of them until a region is picked."""
        self._picked = None
        self.refresh()

    def _bundles(self) -> list[tuple[str, Path]]:
        """The saved region bundles of the movie on screen, when the loaded tracks are that movie's."""
        provider = region_bundle_provider(self.host.viewer)
        if provider is not self._provider:
            self._provider = provider
            if provider is not None:
                provider.region_bundles_changed.connect(self.refresh)
        if provider is None or self.host._tracks_layer is None:
            return []
        bundles = provider.region_bundles()
        result_dir = self.host.result_dir
        if result_dir is not None and not any(_same_folder(folder, result_dir) for _name, folder in bundles):
            return []  # tracks from another movie, or from outside the list
        return bundles

    def refresh(self) -> None:
        host = self.host
        classes = host.region_classes_loaded() if host.has_tracks else []
        bundles = self._bundles() if host.has_tracks else []
        result_dir = host.result_dir
        if self._picked not in classes or len(classes) < 2:
            self._picked = None
        entries: list[tuple[str, tuple]] = []
        if len(classes) > 1:
            entries.append((f"all {len(classes)} regions, compared", ("all", None)))
            entries += [(name, ("class", name)) for name in classes]
            current = ("class", self._picked) if self._picked is not None else ("all", None)
            others = [(name, folder) for name, folder in bundles if not _same_folder(folder, result_dir)]
        else:
            shown = next((name for name, folder in bundles if _same_folder(folder, result_dir)), None)
            name = classes[0] if classes else shown
            if name is None and not bundles:
                self.setVisible(False)
                return
            entries.append((name or "whole field", ("here", None)))
            current = ("here", None)
            others = [(n, folder) for n, folder in bundles if not _same_folder(folder, result_dir)]
        entries += [(f"{name} — its saved results", ("bundle", folder)) for name, folder in others]

        blocked = self.combo.blockSignals(True)
        self.combo.clear()
        for text, data in entries:
            self.combo.addItem(text, data)
            if data[0] == "bundle":
                self.combo.setItemData(self.combo.count() - 1, str(data[1]), Qt.ItemDataRole.ToolTipRole)
        self.combo.setCurrentIndex([data for _text, data in entries].index(current))
        self.combo.blockSignals(blocked)
        self.setVisible(True)
        self._update_note(classes, result_dir)

    def _update_note(self, classes: list[str], result_dir: Optional[Path]) -> None:
        base = self.host.base_track_df
        n_all = base.height if base is not None else 0
        ids = self.host.region_track_ids()
        n = len(ids) if ids is not None else n_all
        if len(classes) > 1 and self._picked is not None:
            text = f"{n} of {n_all} tracks — the other regions are left out of every fit, plot and save"
        elif len(classes) > 1:
            text = f"{n_all} tracks from {len(classes)} regions — each figure has one row per region"
        else:
            text = f"{n_all} tracks"
        if result_dir is not None:
            text += f" · saved in {result_dir.parent.name}/{result_dir.name}"
        elif len(classes) > 1:
            text += (" · not saved yet: \"Save results\" in the experiment list writes one bundle per region,"
                     " each then analyzed and saved on its own")
        else:
            text += " · not saved yet"
        self.note.setText(text)
        self.note.setToolTip(str(result_dir) if result_dir is not None else "")
        style_status_label(self.note, "neutral" if result_dir is not None or len(classes) < 2 else "caution")

    def _on_activated(self, index: int) -> None:
        kind, value = self.combo.itemData(index)
        if kind in ("all", "class"):
            picked = value if kind == "class" else None
            if picked != self._picked:
                self._picked = picked
                self.host.on_filters_changed()
            self.refresh()
            return
        if kind != "bundle":
            return
        provider = region_bundle_provider(self.host.viewer)
        name = self.combo.itemText(index).split(" — ")[0]
        if self.host.analysis_unsaved and not self._confirm_drop(name):
            self.refresh()
            return
        if provider is None or not provider.show_region_bundle(value):
            self.refresh()  # stayed where it was

    def _confirm_drop(self, name: str) -> bool:
        answer = QMessageBox.question(
            self,
            "Analysis not saved",
            f"The analysis on screen is not saved. Open {name!r} and drop it?\n\n"
            "\"Save analysis\" first keeps it in this region's bundle.",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
            QMessageBox.StandardButton.No,
        )
        return answer == QMessageBox.StandardButton.Yes


class DiffusionAnalysisWidget(QWidget):
    def __init__(self, napari_viewer) -> None:
        super().__init__()
        self.viewer = napari_viewer

        self._result_dir: Optional[Path] = None
        self._analysis_unsaved = False
        self.pixel_size_um = 1.0
        self.dt_s = 1.0
        # Whether the two above came from a real calibration or are the
        # placeholders that let the conversion run at all -- set from the
        # layer's metadata in `_adopt_track_table`.
        self.units_known = False
        self._diffkit_tracks: Optional[pl.DataFrame] = None
        self._tracks_df_px: Optional[pl.DataFrame] = None
        self._base_track_df: Optional[pl.DataFrame] = None
        # Names of the aggregate detection-quality columns in
        # `_base_track_df` -- the group the tracks pane can hide from its
        # table (see `diffusion.qc_aggregate_table`).
        self._qc_columns: list[str] = []
        self._joined_track_df: Optional[pl.DataFrame] = None
        # The last posterior run, and the per-track columns the tracks
        # pane shows from it; the MSD tab's per-track fits likewise, with
        # the window they ran on.
        self._posterior: Optional[PosteriorAnalysis] = None
        self._posterior_df: Optional[pl.DataFrame] = None
        # The save's deconvolutions, while they run (`_save_results`).
        self._save_worker = None
        # The last alpha-D (fBm) run, and its per-track columns.
        self._fbm: Optional[FbmAnalysis] = None
        # The spatial classes read off `self._posterior` (`spatial`); a new D
        # run drops them.
        self._spatial = None
        self._msd_df: Optional[pl.DataFrame] = None
        self._msd_window: Optional[MSDWindow] = None
        self._map_color_by: Optional[str] = None
        # name -> per-track df (track_id + one or more value columns) --
        # every tab that produces a per-track number registers here, and
        # the spatial map / its color-by picker draw from the union of
        # whatever's currently registered (see register_spatial_source).
        self._spatial_sources: dict[str, pl.DataFrame] = {}
        self._current_track_id: Optional[int] = None
        self._worker = None
        # The Tracks layer's recorded exposure as last seen, to tell a
        # changed record from a re-read of the same one (`_adopt_track_table`).
        self._layer_exposure_s = _UNSEEN
        self._progress_label = ""
        self._progress_text = ""
        self._progress_active = False
        self._progress_started = 0.0
        self._progress_relay = _ProgressRelay(self)
        self._progress_relay.progress.connect(self._on_worker_progress)
        self._progress_relay.stage.connect(self._on_worker_stage)
        # Ticks the elapsed seconds on the bar, so work whose length is not
        # known ahead still visibly moves.
        self._progress_clock = QTimer(self)
        self._progress_clock.setInterval(1000)
        self._progress_clock.timeout.connect(self._refresh_progress_text)

        self._tracks_layer: Optional[Tracks] = None
        self._highlight_layer: Optional[Shapes] = None
        self._spatial_map_layer: Optional[Points] = None
        # (result_dir, regions found there) -- see `map_regions`.
        self._map_regions_cache: Optional[tuple] = None
        self._mouse_callback = None
        # True while this widget is itself rewriting the tracks layer
        # ("sync viewer"), so that write isn't mistaken for someone else
        # changing the tracks under us.
        self._writing_tracks_layer = False
        # The tracks layer's data and properties are set in two steps (and
        # its data setter empties the properties in between), so a change
        # from outside is picked up once, on the next event-loop pass,
        # after both have landed.
        self._external_change_timer = QTimer(self)
        self._external_change_timer.setSingleShot(True)
        self._external_change_timer.setInterval(0)
        self._external_change_timer.timeout.connect(self._on_tracks_layer_changed_externally)

        self._layer_combo = QComboBox()
        self._layer_combo.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Fixed)
        self._layer_combo.currentIndexChanged.connect(self._on_layer_combo_changed)
        layer_row = QHBoxLayout()
        layer_row.setContentsMargins(0, 0, 0, 0)
        layer_row.addWidget(QLabel("Tracks layer:"))
        layer_row.addWidget(self._layer_combo, 1)

        self._source_label = status_label("no Tracks layer in this viewer")
        self._region_row = _RegionRow(self)

        self._tracks_pane = _TracksPane(self)
        # Before the tabs: their Run buttons read the exposure it holds.
        self._acquisition = _AcquisitionRow(self)
        self._posterior_tab = _PosteriorTab(self)
        self._fbm_tab = FbmTab(self)
        self._acquisition.changed.connect(self._posterior_tab.refresh_inputs)
        self._acquisition.changed.connect(self._fbm_tab.refresh_inputs)
        self._spatial_tab = SpatialSection(self)
        self._msd_tab = MSDTab(self)
        self._map_tab = _MapTab(self)
        # Tracks along a path (a 1D run): the movie along each spline segment.
        self._kymograph_tab = KymographTab(self)

        # Each page scrolls independently rather than the whole tab widget
        # scrolling: wrapping the QTabWidget itself would carry the tab bar
        # off the top as soon as you scrolled down inside a page, which is
        # exactly when you want to be able to switch away from it.
        tabs = QTabWidget()
        tabs.setDocumentMode(True)
        tabs.addTab(scrolled(self._kymograph_tab), "Kymograph")
        tabs.addTab(scrolled(self._posterior_tab), "D")
        tabs.addTab(scrolled(self._fbm_tab), "α · D")
        tabs.addTab(scrolled(self._spatial_tab), "Spatial")
        tabs.addTab(scrolled(self._msd_tab), "MSD")
        tabs.addTab(scrolled(self._map_tab), "Map")
        # In the order of the analysis: D, then alpha, then where the classes of D sit, with the classic MSD
        # as the comparison and the map to look at any per-track number.
        tabs.setTabToolTip(0, "Tracks along a path (restrict to 1D): the particle movie along each spline "
                              "segment, time down, with the tracks over it -- the first look at a 1D run")
        tabs.setTabToolTip(
            1, "Per-track Brownian D likelihoods and the population of D (diffusionkit.gridpost) -- the standard"
        )
        tabs.setTabToolTip(2, "Per-track α and D_ref under fBm (diffusionkit.fbmpost); D_ref is not a Brownian D")
        tabs.setTabToolTip(3, "Classes of D among the tracks and where they sit (diffusionkit.spatial), "
                              "from the D run's likelihoods")
        tabs.setTabToolTip(4, "Classic MSD analysis, per track and ensemble-averaged (diffusionkit.classic) "
                              "-- a comparison, exposure treated as 0")
        tabs.setTabToolTip(5, "Color each track's points in the viewer by a per-track value")
        # D is where a 2D analysis starts; the Kymograph tab is there for a 1D one.
        tabs.setCurrentIndex(1)
        # The run inputs the posterior tabs share sit above all the tabs.
        analysis_area = QWidget()
        analysis_layout = QVBoxLayout(analysis_area)
        analysis_layout.setContentsMargins(0, 0, 0, 0)
        analysis_layout.setSpacing(2)
        analysis_layout.addWidget(self._acquisition)
        analysis_layout.addWidget(tabs, 1)

        # One session-wide switch, not a copy on each tab -- see this
        # module's docstring.
        self._restrict_checkbox = QCheckBox("restrict to filtered")
        self._restrict_checkbox.setToolTip(
            "When checked, every fit runs only on the tracks currently "
            "passing the filters above, instead of on all of them."
        )

        # Not "Save results": that is the experiment list's button, which
        # writes the tracks themselves -- this one writes the analysis of
        # them into the same bundle.
        self._save_button = QPushButton("Save analysis")
        self._save_button.setToolTip(
            "Write the analysis into this layer's bundle, over the tracks the\n"
            "filters pass, by region class and spatial class:\n"
            f"  {TRACKS_SUMMARY_FILENAME}: one row per track, every run's columns\n"
            "  populations.csv: one row per group, the D and α populations' numbers\n"
            "  distributions_D.csv, distributions_alpha.csv: the populations' curves\n"
            "  diffusion_summary.json: the settings and the same numbers\n"
            "and the likelihoods the analysis reopens from (loglik_D.parquet,\n"
            "loglik_alpha_D.parquet, profile_alpha.parquet, spatial_classes.parquet)."
        )
        self._save_button.clicked.connect(self._save_results)
        self._save_button.setEnabled(False)

        self._export_csv_button = QPushButton("Export CSV…")
        self._export_csv_button.setToolTip(
            "Write the per-track summary (the same table Save writes as\n"
            f"{TRACKS_SUMMARY_FILENAME}) as CSV, for a spreadsheet or Prism."
        )
        self._export_csv_button.clicked.connect(self._export_tracks_csv)
        self._export_csv_button.setEnabled(False)

        footer = flow_row(self._restrict_checkbox, self._save_button, self._export_csv_button)

        self._progress_bar = QProgressBar()
        self._progress_bar.setTextVisible(True)
        self._progress_bar.hide()

        # The tracks table and the analysis tabs both want more height than
        # a docked panel has, and which one deserves it changes by the
        # minute (scanning rows vs. reading a fit's output), so it is a
        # drag, not a fixed ratio. Neither pane is collapsible: dragging
        # either to zero would hide the selection the other one acts on.
        # The table itself folds instead (`_TracksPane._fit_height`), and
        # while it is folded the tracks pane is capped at its own height.
        splitter = QSplitter(Qt.Orientation.Vertical)
        splitter.addWidget(self._tracks_pane)
        splitter.addWidget(analysis_area)
        splitter.setCollapsible(0, False)
        splitter.setCollapsible(1, False)
        splitter.setStretchFactor(0, 3)
        splitter.setStretchFactor(1, 2)
        splitter.setSizes([320, 260])

        layout = QVBoxLayout()
        layout.setContentsMargins(6, 6, 6, 6)
        layout.setSpacing(4)
        layout.addLayout(layer_row)
        layout.addWidget(self._region_row)
        layout.addWidget(self._source_label)
        layout.addWidget(splitter, 1)
        layout.addWidget(self._progress_bar)
        layout.addWidget(footer)
        self.setLayout(layout)

        self.viewer.layers.events.inserted.connect(self._refresh_layer_combo)
        self.viewer.layers.events.removed.connect(self._refresh_layer_combo)
        self.viewer.layers.events.reordered.connect(self._refresh_layer_combo)
        self._refresh_layer_combo()
        tabify_with_open_widget(napari_viewer, self, "ExperimentListWidget")

    # -- shared read accessors used by the tabs --

    @property
    def posterior(self) -> Optional[PosteriorAnalysis]:
        """The posterior run on screen (fitted or restored), or None."""
        return self._posterior

    @property
    def fbm(self) -> Optional[FbmAnalysis]:
        """The α · D run on screen, or None."""
        return self._fbm

    @property
    def base_track_df(self) -> Optional[pl.DataFrame]:
        """One row per loaded track (`diffusion.base_track_table`): centroids in px."""
        return self._base_track_df

    @property
    def selected_track_id(self) -> Optional[int]:
        return self._current_track_id

    @property
    def has_tracks(self) -> bool:
        return self._diffkit_tracks is not None and self._diffkit_tracks.height > 0

    @property
    def acquisition(self) -> "_AcquisitionRow":
        """The exposure and min points every posterior run reads."""
        return self._acquisition

    @property
    def min_frames(self) -> int:
        """The shortest track any fit takes (the shared min points)."""
        return self._acquisition.min_frames

    def diffkit_track(self, track_id: int) -> Optional[pl.DataFrame]:
        if self._diffkit_tracks is None:
            return None
        return self._diffkit_tracks.filter(pl.col("track_id") == track_id)

    @property
    def joined_track_df(self) -> Optional[pl.DataFrame]:
        """The per-track table with every computed result joined in, BEFORE
        any filter -- what the tracks pane's own histogram cuts are read
        against (see `_TracksPane.filtered_track_ids`)."""
        return self._joined_track_df

    def combined_filtered_track_ids(self) -> Optional[set]:
        """The tracks pane's min-track-length spinbox ANDed with its
        per-track histogram cuts (which now cover the aggregated per-point
        quality columns too) -- `None` means "no restriction from any
        source". This is both what the table displays
        (`_rebuild_track_table`) and what a fit run optionally restricts to
        (`diffkit_tracks_for_fit`)."""
        ids = self._passing_track_ids()
        region = self.selected_region_class()
        if region is not None and self._base_track_df is not None and "region_class" in self._base_track_df.columns:
            region_ids = set(self._base_track_df.filter(pl.col("region_class") == region)["track_id"].to_list())
            ids = region_ids if ids is None else (ids & region_ids)
        return ids

    def selected_region_class(self) -> Optional[str]:
        """The one region class the analysis is restricted to within tracks
        that span several (`_RegionRow`), or None for all of them."""
        return self._region_row.picked_class()

    def region_track_ids(self) -> Optional[set]:
        """The tracks of the region picked, or None when none is (all of them)."""
        region = self.selected_region_class()
        base = self._base_track_df
        if region is None or base is None or "region_class" not in base.columns:
            return None
        return set(base.filter(pl.col("region_class") == region)["track_id"].to_list())

    def region_classes_loaded(self) -> list[str]:
        """The region classes the loaded tracks were linked in."""
        return self._region_classes_loaded()

    @property
    def result_dir(self) -> Optional[Path]:
        """The bundle the loaded tracks were read from (and the analysis saves to), or None."""
        return self._result_dir

    @property
    def analysis_unsaved(self) -> bool:
        """Whether a fit on screen ran since the bundle's analysis was last saved or reopened."""
        return self._analysis_unsaved

    def plot_groups(self, ids: Optional[set]) -> dict[str, Optional[set]]:
        """The rows a figure draws for the tracks `ids` (None = all): one per
        region class when they span several, else one named after the region
        being analyzed -- so a single region's figures say which it is -- or
        "all" when the tracks carry no region."""
        groups = self.group_track_ids(ids)
        if groups:
            return groups
        names = self.analyzed_region_names()
        return {names[0] if len(names) == 1 else "all": ids}

    def group_track_ids(self, ids: Optional[set]) -> Optional[dict[str, set]]:
        """`{region class: its track ids}` restricted to `ids` (None = all),
        or None when the loaded tracks don't span more than one class."""
        if self._base_track_df is None:
            return None
        return region_class_groups(self._base_track_df, ids)

    def track_groups(self) -> Optional[pl.DataFrame]:
        """`(track_id, group)` naming each loaded track's region class, or
        None when the tracks don't span more than one -- what per-class
        summaries and plot colors are keyed on."""
        base = self._base_track_df
        if (
            base is None
            or "region_class" not in base.columns
            or base["region_class"].drop_nulls().n_unique() < 2
        ):
            return None
        return base.select("track_id", pl.col("region_class").alias("group"))

    def on_filters_changed(self) -> None:
        self._rebuild_track_table()
        self._update_spatial_map_layer()
        self._map_tab.refresh_map_histogram()
        self._posterior_tab.refresh_summary()
        self._fbm_tab.refresh()
        self._msd_tab.refresh()

    def run_exposure_s(self) -> Optional[float]:
        """The exposure a fit runs with (the shared box's, clamped as a Run
        uses it), or None when there is none to run with."""
        return self._acquisition.run_exposure_s()

    def diffkit_tracks_for_fit(self) -> Optional[pl.DataFrame]:
        """The tracks a fit should run on: the region picked above the tabs
        (`_RegionRow`), and, with the footer's one "restrict fits to
        filtered tracks" switch, the filters' cuts too."""
        if self._diffkit_tracks is None:
            return None
        # The region picked is what is being analyzed, switch or no switch.
        ids = self.combined_filtered_track_ids() if self._restrict_checkbox.isChecked() else self.region_track_ids()
        if ids is None:
            return self._diffkit_tracks
        return self._diffkit_tracks.filter(pl.col("track_id").is_in(list(ids)))

    @property
    def progress_callback(self):
        """What to hand diffusionkit as `progress=`: safe to call from the
        worker thread (see `_ProgressRelay`)."""
        return self._progress_relay.progress.emit

    @property
    def stage_callback(self):
        """`report(text, done, total)` from a worker thread: what is running
        now, on the bar, with its count when `total` is known (else a busy
        bar). See `fbm.population_stage`."""
        return self._progress_relay.stage.emit

    def begin_progress(self, label: str, unit: str = "tracks") -> bool:
        """Show the bar for one piece of work, with its elapsed time; False
        when it is already showing another's."""
        if self._progress_active:
            return False
        self._progress_active = True
        self._progress_label = label
        self._progress_unit = unit
        self._progress_text = ""
        self._progress_started = time.monotonic()
        self._progress_bar.setRange(0, 0)
        self._refresh_progress_text()
        self._progress_bar.show()
        self._progress_clock.start()
        return True

    def end_progress(self) -> None:
        self._progress_active = False
        self._progress_clock.stop()
        self._progress_bar.hide()

    def _refresh_progress_text(self) -> None:
        elapsed = int(time.monotonic() - self._progress_started)
        head = f"{self._progress_label}: {self._progress_text}" if self._progress_text else f"{self._progress_label}…"
        self._progress_bar.setFormat(f"{head} · {elapsed} s")

    def start_worker(
        self,
        worker,
        on_finished,
        on_error,
        busy_widgets: list,
        label: str,
        unit: str = "tracks",
    ) -> None:
        """Run `worker` in the one host-wide slot. Until the worker's first
        report through `progress_callback` arrives (and throughout, for one
        that never reports) the bar is a busy indicator; `unit` is what it
        counts. Returns False, starting nothing, while another worker has
        the slot."""
        if self._worker is not None:
            return False
        for widget in busy_widgets:
            widget.setEnabled(False)
        if self._progress_active:  # a save's deconvolutions: the run in the slot takes the bar
            self.end_progress()
        self.begin_progress(label, unit)

        def _done(_widgets=busy_widgets) -> None:
            self._worker = None
            self.end_progress()
            for w in _widgets:
                w.setEnabled(True)

        def _finished(result) -> None:
            _done()
            on_finished(result)

        def _errored(exc) -> None:
            _done()
            on_error(exc)

        worker.returned.connect(_finished)
        worker.errored.connect(_errored)
        self._worker = worker
        worker.start()
        return True

    def _on_worker_progress(self, done: int, total: int) -> None:
        if not self._progress_active or total <= 0 or done <= 0:
            # Stay a busy indicator until there is progress to show; a
            # determinate bar parked at 0% reads as hung.
            return
        self._progress_bar.setRange(0, total)
        self._progress_bar.setValue(done)
        self._progress_text = f"{done}/{total} {self._progress_unit}"
        self._refresh_progress_text()

    def _on_worker_stage(self, text: str, done: int, total: int) -> None:
        if not self._progress_active:
            return
        if total > 0:
            self._progress_bar.setRange(0, total)
            self._progress_bar.setValue(done)
        else:
            self._progress_bar.setRange(0, 0)
        self._progress_text = text
        self._refresh_progress_text()

    # -- tracks-layer selection --

    def _tracks_layers(self) -> list[Tracks]:
        return [layer for layer in self.viewer.layers if isinstance(layer, Tracks)]

    def _refresh_layer_combo(self, event=None) -> None:
        current = self._layer_combo.currentData()
        layers = self._tracks_layers()
        for layer in layers:
            # A rename is an event on the layer, not the list. napari's
            # emitters ignore a duplicate connect, so this can run freely.
            layer.events.name.connect(self._on_tracks_layer_renamed)
        self._layer_combo.blockSignals(True)
        self._layer_combo.clear()
        for layer in layers:
            self._layer_combo.addItem(layer.name, layer)
        if layers:
            idx = next((i for i, layer in enumerate(layers) if layer is current), 0)
            self._layer_combo.setCurrentIndex(idx)
        self._layer_combo.blockSignals(False)

        if not layers:
            self._clear_loaded_state()
        elif current not in layers:
            self._on_layer_combo_changed(self._layer_combo.currentIndex())

    def _on_layer_combo_changed(self, index: int) -> None:
        layer = self._layer_combo.itemData(index)
        if layer is None:
            self._clear_loaded_state()
        else:
            self._load_from_layer(layer)

    def _on_tracks_layer_renamed(self, event=None) -> None:
        for index in range(self._layer_combo.count()):
            layer = self._layer_combo.itemData(index)
            if layer is not None:
                self._layer_combo.setItemText(index, layer.name)
        if self._tracks_layer is not None:
            self._update_source_label()

    def _detach_mouse_callback(self) -> None:
        if self._tracks_layer is not None:
            if self._mouse_callback is not None:
                try:
                    self._tracks_layer.mouse_drag_callbacks.remove(self._mouse_callback)
                except ValueError:
                    pass
            self._tracks_layer.events.data.disconnect(self._on_tracks_layer_event)
            self._tracks_layer.events.properties.disconnect(self._on_tracks_layer_event)
        self._external_change_timer.stop()
        self._mouse_callback = None

    def _on_tracks_layer_event(self, event=None) -> None:
        if not self._writing_tracks_layer:
            self._external_change_timer.start()

    def _make_click_callback(self):
        def _on_click(layer, event):
            if event.type != "mouse_press":
                return
            track_id = layer.get_value(
                event.position,
                view_direction=event.view_direction,
                dims_displayed=event.dims_displayed,
                world=True,
            )
            if track_id is not None:
                self.on_viewer_track_clicked(int(track_id))

        return _on_click

    def _restore_previous_tracks_layer_if_synced(self) -> None:
        """If "sync tracks display to filter" left the *previous*
        tracks layer showing a filtered subset, put it back to its full
        set before this widget stops tracking it -- otherwise switching
        away (a different Tracks layer, or no layer at all) leaves that
        old layer silently stuck filtered in the viewer."""
        if (
            self._tracks_layer is not None
            and self._tracks_df_px is not None
            and self._tracks_pane.sync_display_enabled()
        ):
            self._set_tracks_layer_data(self._tracks_df_px)

    def _reset_analysis_state(self) -> None:
        """Forget every fit and the current track -- they belonged to the
        track set that was loaded, not to the one about to be."""
        self._posterior = None
        self._posterior_df = None
        self._fbm = None
        self._spatial = None
        self._msd_df = None
        self._msd_window = None
        self._map_color_by = None
        self._spatial_sources = {}
        self._current_track_id = None
        self._analysis_unsaved = False

    def _clear_loaded_state(self) -> None:
        self._restore_previous_tracks_layer_if_synced()
        self._detach_mouse_callback()
        self._result_dir = None
        self._tracks_layer = None
        self._layer_exposure_s = _UNSEEN
        self._diffkit_tracks = None
        self._track_points = None
        self._tracks_df_px = None
        self._base_track_df = None
        self._qc_columns = []
        self._joined_track_df = None
        self._kymograph_tab.reset()
        self._reset_analysis_state()
        self.pixel_size_um = 1.0
        self.dt_s = 1.0
        self.units_known = False
        self._source_label.setText("no Tracks layer in this viewer")
        style_status_label(self._source_label)
        self._region_row.reset()
        self._tracks_pane.reset()
        self._posterior_tab.reset()
        self._fbm_tab.reset()
        self._acquisition.set_layer_exposure(None)
        self._msd_tab.reset()
        self._map_tab.reset()
        self._save_button.setEnabled(False)
        self._export_csv_button.setEnabled(False)
        self._clear_overlay_layers()

    @staticmethod
    def _layer_track_table(layer: Tracks) -> Optional[pl.DataFrame]:
        """The layer's vertices plus every per-vertex property (se_y/se_x
        and whatever QC/derived columns viewer.py put there -- flux, bg,
        fit_sigma, track_length, ...), aligned with track_id: one table
        serves both the diffusionkit conversion (needs
        track_id/frame/y/x/se_y/se_x) and the per-track QC aggregates.

        None when the layer has no `se_y`/`se_x` (spotsolve's per-detection
        CRLB, renamed for diffusionkit in napari_gemscape2.diffusion). Requiring
        them is how a Tracks layer from this pipeline is told apart from
        any other: without a position error there is no noise term to fit,
        so the check is load-bearing, not cosmetic."""
        props = layer.properties
        if "se_x" not in props or "se_y" not in props:
            return None
        data = layer.data
        base_cols = {
            "track_id": data[:, 0].astype(np.int64),
            "frame": data[:, 1].astype(np.int64),
            "y": data[:, 2],
            "x": data[:, 3],
        }
        extra_cols = {
            name: np.asarray(values)
            for name, values in props.items()
            if name != "track_id" and name not in _TRACK_COLOR_COLUMNS
        }
        table = pl.DataFrame({**base_cols, **extra_cols})
        # A missing value (a NaN `se_flux`, say) crossed into
        # the layer as NaN; back to null, or every per-track mean over the
        # column is NaN too (`diffusion.qc_aggregate_table`).
        table = table.with_columns(
            pl.col(c).fill_nan(None) for c, dtype in table.schema.items() if dtype.is_float()
        )
        # The layer carries the region as its label (Tracks properties are
        # numeric); its class comes from the layer's `region_classes`
        # metadata ({label: class}).
        classes = dict(layer.metadata.get("region_classes") or {})
        if "region" in table.columns and classes:
            lookup = pl.DataFrame(
                {"region": [int(k) for k in classes], "region_class": list(classes.values())},
                schema={"region": table.schema["region"], "region_class": pl.Utf8},
            )
            table = table.join(lookup, on="region", how="left", maintain_order="left")
        return table

    def _adopt_track_table(self, layer: Tracks, track_points_df: pl.DataFrame) -> None:
        """Take `track_points_df` (read off `layer`) as the loaded track set:
        the pixel-space table, its diffusionkit conversion, the per-track
        base table and the layer's units/bundle metadata. Leaves every fit
        result alone -- callers decide whether those still apply."""
        self._tracks_df_px = track_points_df
        raw_result_dir = layer.metadata.get("result_dir")
        self._result_dir = Path(raw_result_dir) if raw_result_dir else None
        self.pixel_size_um = layer.metadata.get("pixel_size_um") or 1.0
        self.dt_s = layer.metadata.get("dt_s") or 1.0
        # Layers this app builds say whether those two are real
        # (`viewer.layer_units_metadata`); a Tracks layer from anywhere
        # else doesn't, and the 1.0s above are then placeholders rather
        # than a calibration -- see `_update_source_label`.
        self.units_known = bool(
            layer.metadata.get(
                "units_known",
                layer.metadata.get("pixel_size_um") is not None
                and layer.metadata.get("dt_s") is not None,
            )
        )
        self._diffkit_tracks = tracks_to_diffusionkit_df(track_points_df, self.pixel_size_um, self.dt_s)
        self._track_points = track_points_df  # for `saved_layouts` when a saved analysis is restored
        self._base_track_df, self._qc_columns = base_track_table(
            self._diffkit_tracks, track_points_df
        )
        self._update_source_label()
        self._kymograph_tab.refresh(layer)
        # The exposure box follows the layer's record only when that record
        # changed (a new layer, or the image panel's override edited): a
        # filter redraw re-adopts the same layer, and must not wipe an
        # exposure typed into the tab.
        self.sync_layer_exposure()

    def sync_layer_exposure(self) -> None:
        """Hand the loaded layer's recorded exposure to the shared exposure
        box if it changed since last looked at -- see `_adopt_track_table`."""
        layer = self._tracks_layer
        layer_exposure = layer.metadata.get("exposure_s") if layer is not None else None
        if self._layer_exposure_s is _UNSEEN or layer_exposure != self._layer_exposure_s:
            self._layer_exposure_s = layer_exposure
            self._acquisition.set_layer_exposure(layer_exposure)
        else:
            self._acquisition.refresh()

    def _update_source_label(self) -> None:
        """Name the loaded layer, its bundle, and -- the part that is not
        cosmetic -- the two conversion factors every physical column in
        this widget is computed with.

        `tracks_to_diffusionkit_df` multiplies pixel positions by
        `pixel_size_um` and frame indices by `dt_s`, so every `_um`/`_s`
        column here, and every D and K fitted from them, is those two
        numbers. A layer that carries neither still gets 1.0 for both
        (see `viewer.layer_units_metadata`) because the conversion has to
        run on something -- and then `D_mean_um2_s` is really px²/frame
        under a µm²/s name. That case gets said out loud rather than
        rendered identically to a calibrated one."""
        layer = self._tracks_layer
        if layer is None:
            return
        # The bundle by name: its full path runs to several lines in a
        # dock, so it lives in the tooltip.
        # A bundle saved within regions is `results/<region>/<movie>/`: the
        # movie's name alone is the same for each of its regions.
        where = (
            f"→ {self._result_dir.parent.name}/{self._result_dir.name}"
            if self._result_dir is not None
            else "(no results bundle — can't save)"
        )
        self._source_label.setToolTip(str(self._result_dir) if self._result_dir is not None else "")
        scale = (
            f"{units.fmt_unit(self.pixel_size_um, units.UM + '/px')} · "
            f"{units.fmt_unit(self.dt_s, 's/frame')}"
        )
        if self.units_known:
            self._source_label.setText(f"'{layer.name}' {where} · {scale}")
            style_status_label(self._source_label, "neutral")
        else:
            self._source_label.setText(
                f"'{layer.name}' {where}\nno pixel size / frame interval on this layer — "
                "every µm and s column below is really px and frames"
            )
            style_status_label(self._source_label, "caution")

    def _load_from_layer(self, layer: Tracks) -> None:
        track_points_df = self._layer_track_table(layer)
        if track_points_df is None:
            self._clear_loaded_state()
            self._source_label.setText(
                f"'{layer.name}' has no se_x/se_y properties -- only Tracks "
                "layers produced by this project's pipeline can be analyzed here."
            )
            return

        if layer is not self._tracks_layer:
            # Not when re-reading the same layer after an outside change:
            # "restoring" it would write the old tracks back over the new.
            self._restore_previous_tracks_layer_if_synced()
        self._detach_mouse_callback()
        self._tracks_layer = layer
        # A full (re)load is a new data set: the exposure box follows this
        # layer's record, whatever was typed for the last one.
        self._layer_exposure_s = _UNSEEN
        self._adopt_track_table(layer, track_points_df)

        self._reset_analysis_state()

        self._tracks_pane.reset()
        self._tracks_pane.set_qc_columns(self._qc_columns)
        self._region_row.reset()
        self._posterior_tab.reset()
        self._fbm_tab.reset()
        self._msd_tab.reset()
        self._map_tab.reset()
        self._rebuild_track_table()
        self._tracks_pane.set_plot_columns(
            self._joined_track_df, prefer_x="mean_step_um", prefer_y="flux_mean"
        )
        self._clear_overlay_layers()
        # Track length is a color before any fit: the late lags of an
        # ensemble MSD, and the by-length split, are about which tracks are long.
        self.register_spatial_source("tracks", self._base_track_df.select("track_id", "track_length"))
        self._map_tab.on_spatial_source_registered()

        self._mouse_callback = self._make_click_callback()
        layer.mouse_drag_callbacks.append(self._mouse_callback)
        layer.events.data.connect(self._on_tracks_layer_event)
        layer.events.properties.connect(self._on_tracks_layer_event)

        self._restore_saved_analysis()
        self._analysis_unsaved = False  # what was just reopened is what is saved
        self._update_save_enabled()

    def _restore_saved_analysis(self) -> None:
        """Reopen the bundle's saved analyses when they were fitted on the
        tracks now loaded -- see the module docstring. The D posterior and
        the α · D posteriors are restored independently, each only if its
        tracks fingerprint matches. When the D one wasn't fitted on these
        tracks (or can't be read), its numbers are shown as text only, and
        Run is the way to plots."""
        if self._result_dir is None or self._diffkit_tracks is None:
            return
        summary = load_diffusion_summary(self._result_dir)
        if summary is None:
            return
        restored = None
        errors = (StaleAnalysisError, OSError, ValueError, KeyError, pl.exceptions.PolarsError)
        try:
            tables = load_diffusion_results(self._result_dir)
            if tables is None:
                if "grid" in summary:  # a D posterior was saved, but not its likelihoods
                    self._show_saved_summary_only(None)
            else:
                saved = restore_analysis(self._diffkit_tracks, **tables, layouts=self._saved_layouts())
                self._posterior_tab.restore(saved)
                if saved.msd is not None:
                    self._msd_tab.restore(saved.msd, MSDWindow.from_settings(saved.summary["msd"]))
                restored = summary
                if summary.get("spatial"):
                    try:
                        probabilities = load_spatial_classes(self._result_dir)
                        if probabilities is None:
                            raise StaleAnalysisError("its spatial_classes.parquet is missing")
                        s = restore_spatial(saved.analysis, summary["spatial"], probabilities)
                        self.set_spatial_results(s)
                        self._spatial_tab.adopt(s, f"saved: {s.n_classes} classes")
                    except errors as exc:
                        self._spatial_tab.reset()
                        self._spatial_tab.report_error(f"saved spatial classes not loaded: {exc} — Run to redo them")
        except errors as exc:
            self._show_saved_summary_only(exc)
        if summary.get("alpha_D"):
            try:
                table = load_tracks_summary(self._result_dir)
                if table is None:
                    raise StaleAnalysisError("its per-track table is missing")
                self._fbm_tab.restore(restore_fbm(self._diffkit_tracks, summary["alpha_D"], table,
                                                  load_loglik_alpha_D(self._result_dir),
                                                  load_profile_alpha(self._result_dir),
                                                  layouts=self._saved_layouts()))
                restored = summary
            except errors as exc:
                self._fbm_tab.report_error(f"saved α · D fits not loaded: {exc} — Run to re-fit")
        if restored is None:
            return
        # The tracks pane's cuts it was summarized under -- after the
        # results are joined in, since a cut may be on a result column.
        record = restored.get("tracks_summary_filters") or {}
        self._tracks_pane.set_saved_filters(
            record.get("min_track_length", 1),
            {col: tuple(bounds) for col, bounds in (record.get("ranges") or {}).items()},
        )
        self.on_filters_changed()

    def _saved_layouts(self) -> list[pl.DataFrame]:
        """The tracks at the arc-length offsets their bundle's spline was saved at, if not those it is read
        back at (`diffusion.saved_layouts`): an analysis fitted on either is restored."""
        points = getattr(self, "_track_points", None)
        if points is None:
            return []
        try:
            return saved_layouts(points, self._result_dir, self.pixel_size_um, self.dt_s)
        except (OSError, KeyError, ValueError):
            return []

    def _show_saved_summary_only(self, reason: Optional[Exception]) -> None:
        summary = load_diffusion_summary(self._result_dir)
        if summary is None:
            return
        self._posterior_tab.show_loaded_summary("Saved analysis:\n" + _format_summary(summary))
        if reason is None:
            self._posterior_tab.report_saved("this bundle has a saved summary — Run to redo it")
        else:
            self._posterior_tab.report_caution(f"saved analysis not loaded: {reason} — Run to re-fit")

    def _on_tracks_layer_changed_externally(self) -> None:
        """The loaded Tracks layer was redrawn in place by someone else --
        the experiment list narrowing it to its Track-tab filters, or
        replacing it with a re-linked result.

        Fit results are keyed by track_id, so they stay valid for as long
        as the tracks they were fitted on are the same tracks. A filter
        change only adds or removes whole tracks and leaves every shared
        one vertex-for-vertex identical, so the fits are kept and the table
        is re-joined over the new track set. A re-link renumbers and
        re-shapes tracks, so a shared track_id no longer means the same
        track: that is a new data set, and everything resets as if the
        layer had just been picked."""
        layer = self._tracks_layer
        if layer is None or layer not in self.viewer.layers:
            return
        track_points_df = self._layer_track_table(layer)
        if track_points_df is None or not _shared_tracks_unchanged(self._tracks_df_px, track_points_df):
            self._load_from_layer(layer)
            return
        self._adopt_track_table(layer, track_points_df)
        self._tracks_pane.set_qc_columns(self._qc_columns)
        self._region_row.refresh()
        self._rebuild_track_table()
        self._update_spatial_map_layer()
        self._map_tab.refresh_map_histogram()
        self._posterior_tab.refresh_summary()
        self._fbm_tab.refresh()
        self._msd_tab.refresh()
        self._update_save_enabled()

    def analyzed_region_names(self) -> list[str]:
        """The region classes the analysis covers: the one picked, else every one loaded."""
        picked = self.selected_region_class()
        return [picked] if picked is not None else self._region_classes_loaded()

    def _region_classes_loaded(self) -> list[str]:
        """The region classes the loaded tracks were linked in."""
        base = self._base_track_df
        if base is None or "region_class" not in base.columns:
            return []
        return sorted(set(base["region_class"].drop_nulls().to_list()))

    def _update_save_enabled(self) -> None:
        has_results = self._posterior is not None or self._fbm is not None or self._spatial is not None
        self._save_button.setEnabled(has_results and self._result_dir is not None and self._save_worker is None)
        self._export_csv_button.setEnabled(self._base_track_df is not None)

    # -- track table + selection --

    def _rebuild_track_table(self) -> None:
        if self._base_track_df is None:
            return
        df = self._base_track_df
        results = self._per_track_results()
        if results is not None:
            df = df.join(results, on="track_id", how="left")

        # Keep the unfiltered join around and hand it to the Track
        # Explorer's histograms BEFORE narrowing: a filter has to be drawn
        # against the whole population, or each cut would reshape the
        # distribution the next one is chosen on.
        self._joined_track_df = df
        self._tracks_pane.set_filter_source(df)
        self._tracks_pane.set_plot_columns(df)

        total = df.height
        ids = self.combined_filtered_track_ids()
        if ids is not None:
            df = df.filter(pl.col("track_id").is_in(list(ids)))
        self._tracks_pane.set_dataframe(df, total)

        if self._current_track_id is not None and self._current_track_id not in set(df["track_id"].to_list()):
            # The selected track just got filtered out -- clear it rather
            # than leave a stale highlight in the viewer pointing at a
            # track that isn't even in the table anymore.
            self._current_track_id = None
            self._clear_highlight_layer()

        self._sync_tracks_layer_display(ids)

    def _per_track_results(self) -> Optional[pl.DataFrame]:
        """Every analysis column, one row per track: the D run's, the α · D
        run's, the MSD fits' and the spatial classes'."""
        df = self._posterior_df
        if self._fbm is not None:
            fbm = self._fbm.columns()
            df = fbm if df is None else df.join(fbm, on="track_id", how="full", coalesce=True)
        if self._msd_df is not None:
            msd = self._msd_df
            df = msd if df is None else df.join(msd, on="track_id", how="full", coalesce=True)
        if self._spatial is not None:
            sp = spatial_columns(self._spatial)
            df = sp if df is None else df.join(sp, on="track_id", how="full", coalesce=True)
        return df

    def set_posterior_results(self, analysis: PosteriorAnalysis, display_df: pl.DataFrame) -> None:
        """A posterior run finished: keep it for Save, join its per-track
        columns into the tracks pane, offer them as spatial-map colors, and
        put `_TRACK_COLOR_COLUMNS` on the Tracks layer itself."""
        self._posterior = analysis
        self._posterior_df = display_df
        if self._spatial is not None:  # read off the D run this one replaces
            self._spatial = None
            self._spatial_sources.pop("spatial", None)
        self._spatial_tab.reset()  # and Run is ready now
        numeric = [c for c, dtype in zip(display_df.columns, display_df.dtypes) if dtype.is_numeric()]
        self.register_spatial_source("posterior", display_df.select(numeric))
        self._rebuild_track_table()
        self._tracks_pane.set_plot_columns(
            self._joined_track_df,
            prefer_x="D_mean_um2_s",
            prefer_y="track_length",
        )
        self._map_tab.on_spatial_source_registered("D_mean_um2_s")
        self._analysis_unsaved = True
        self._update_save_enabled()

    def set_msd_results(self, msd_df: pl.DataFrame, window: MSDWindow) -> None:
        """The MSD tab's per-track fits finished (or were restored): keep
        them for Save, join their columns into the tracks pane, and offer
        them as spatial-map colors."""
        self._msd_df = msd_df
        self._msd_window = window
        self.register_spatial_source("msd", msd_df)
        self._rebuild_track_table()
        self._map_tab.on_spatial_source_registered()
        self._analysis_unsaved = True
        self._update_save_enabled()

    def set_fbm_results(self, analysis: FbmAnalysis) -> None:
        """An α · D run finished (or was restored): keep it for Save, join its
        columns into the tracks pane, and offer them as spatial-map colors."""
        self._fbm = analysis
        columns = analysis.columns()
        numeric = [c for c, dtype in zip(columns.columns, columns.dtypes) if dtype.is_numeric()]
        self.register_spatial_source("fbm", columns.select(numeric))
        self._rebuild_track_table()
        self._map_tab.on_spatial_source_registered("alpha_hat")
        self._analysis_unsaved = True
        self._update_save_enabled()

    def set_spatial_results(self, s) -> None:
        """A spatial-classes run finished (or was restored): keep it for Save,
        join its columns into the tracks pane, and offer them as map colors."""
        self._spatial = s
        self.register_spatial_source("spatial", spatial_columns(s))
        self._rebuild_track_table()
        self._map_tab.on_spatial_source_registered("spatial_class")
        self._analysis_unsaved = True
        self._update_save_enabled()

    def register_spatial_source(self, name: str, df: pl.DataFrame) -> None:
        """`df` must have `track_id` plus one or more value columns --
        registers it as a spatial-map color choice (`spatial_color_by_columns`),
        available to whichever tab produced it and every other one."""
        self._spatial_sources[name] = df

    def spatial_color_by_columns(self) -> list[str]:
        columns: list[str] = []
        for df in self._spatial_sources.values():
            columns.extend(c for c in df.columns if c != "track_id" and c not in columns)
        return columns

    def _table_for_column(self, column: str) -> Optional[pl.DataFrame]:
        for df in self._spatial_sources.values():
            if column in df.columns:
                return df.select("track_id", column)
        return None

    def set_map_color_by(self, color_by: str) -> None:
        self._map_color_by = color_by
        self._update_spatial_map_layer()

    def set_map_contrast_limits(self, vmin: float, vmax: float) -> None:
        if self._map_color_by in _CLASS_COLUMNS:  # drawn in the class colours, not on a range
            return
        if self._live(self._spatial_map_layer) is not None and vmin < vmax:
            self._spatial_map_layer.face_contrast_limits = (vmin, vmax)
            self._spatial_map_layer.border_contrast_limits = (vmin, vmax)

    def on_table_row_selected(self, track_id: int) -> None:
        self._current_track_id = track_id
        self._update_highlight_layer(track_id)
        self._jump_to_track_end(track_id)
        self._posterior_tab.on_track_selected()
        self._fbm_tab.on_track_selected()
        self._msd_tab.on_track_selected()

    def on_viewer_track_clicked(self, track_id: int) -> None:
        self._current_track_id = track_id
        self._update_highlight_layer(track_id)
        self._tracks_pane.select_track_id(track_id)
        self._posterior_tab.on_track_selected()
        self._fbm_tab.on_track_selected()
        self._msd_tab.on_track_selected()

    # -- viewer overlays --

    def _live(self, layer):
        """`layer` if it is still in the viewer (`qtkit.napari.live_layer`).
        The overlay layers this widget adds can be deleted by anyone -- the
        user, or the experiment list clearing the viewer for the next
        image."""
        return live_layer(self.viewer, layer)

    def _clear_overlay_layers(self) -> None:
        self._clear_highlight_layer()
        if self._live(self._spatial_map_layer) is not None:
            self._spatial_map_layer.data = np.empty((0, 2))

    def _clear_highlight_layer(self) -> None:
        if self._live(self._highlight_layer) is not None:
            self._highlight_layer.data = []

    def _update_highlight_layer(self, track_id: Optional[int]) -> None:
        """Box the selected track (see `oriented_track_box`). The box is
        2D, so napari shows it on every frame rather than only the ones
        the track is alive for -- "where is the track I just selected" is
        a question asked while scrubbing through the stack."""
        if self._tracks_df_px is None or track_id is None:
            return
        track = self._tracks_df_px.filter(pl.col("track_id") == track_id)
        if track.height == 0:
            self._clear_highlight_layer()
            return
        corners = oriented_track_box(track.select("y", "x").to_numpy())
        features = {"track_id": np.array([track_id])}
        if self._live(self._highlight_layer) is None:
            self._highlight_layer = self.viewer.add_shapes(
                [corners],
                name="selected track",
                features=features,
                text=dict(_TRACK_BOX_TEXT),
                **_TRACK_BOX_STYLE,
            )
        else:
            # Data first, then features: assigning `data` resizes the
            # feature table (filling new rows with defaults), so writing
            # the label before the box would leave the text showing the
            # default track_id of 0 whenever the box had been cleared.
            self._highlight_layer.data = [corners]
            self._highlight_layer.features = features

    def _jump_to_track_end(self, track_id: int) -> None:
        """Move the time slider to the track's last frame, where the Tracks
        layer draws its tail in full, ending inside the box. Only for
        table selections -- a track clicked in the viewer is already on
        screen, and yanking the slider away from it would be jarring."""
        layer = self._live(self._tracks_layer)
        if layer is None or self._tracks_df_px is None:
            return
        last = self._tracks_df_px.filter(pl.col("track_id") == track_id)["frame"].max()
        if last is None:
            return
        # Tracks data is [id, t, y, x]: time is the layer's first axis.
        world_axis = self.viewer.dims.ndim - layer.ndim
        self.viewer.dims.set_point(world_axis, last * layer.scale[0] + layer.translate[0])

    def _sync_tracks_layer_display(self, filtered_ids: Optional[set]) -> None:
        """When the tracks pane's "sync viewer" checkbox is on,
        rewrite the viewer's own `tracks` layer to the filtered subset
        (restored from `self._tracks_df_px`, the full unfiltered table
        this widget keeps around specifically for this) -- otherwise
        restore it to the full set, in case it was left filtered from a
        moment ago when the checkbox was on."""
        if self._tracks_layer is None or self._tracks_df_px is None:
            return
        if self._tracks_pane.sync_display_enabled() and filtered_ids is not None:
            df = self._tracks_df_px.filter(pl.col("track_id").is_in(list(filtered_ids)))
        else:
            df = self._tracks_df_px
        self._set_tracks_layer_data(self._with_track_colors(df))

    def _with_track_colors(self, df: pl.DataFrame) -> pl.DataFrame:
        """`df` with the posterior run's per-track `_TRACK_COLOR_COLUMNS`
        broadcast onto its vertices, when there is a run. Tracks without a
        value (excluded) get NaN, which napari leaves uncolored rather than
        pinning to one end of the colormap."""
        results = self._per_track_results()
        if results is None:
            return df
        # Only the colors the runs so far have the columns for.
        available = set(results.columns)
        present = {
            name: expression
            for name, expression in _TRACK_COLOR_EXPRESSIONS.items()
            if set(expression.meta.root_names()) <= available
        }
        if not present:
            return df
        colors = results.select("track_id", *(e.alias(name) for name, e in present.items()))
        return df.join(colors, on="track_id", how="left").with_columns(
            pl.col(c).cast(pl.Float64).fill_null(float("nan")) for c in present
        )

    def _set_tracks_layer_data(self, df: pl.DataFrame) -> None:
        layer = self._tracks_layer
        if layer is None or layer not in self.viewer.layers:
            return
        self._writing_tracks_layer = True
        try:
            set_tracks_layer_data(layer, df)
        finally:
            self._writing_tracks_layer = False

    def _filtered_map_df(self) -> Optional[pl.DataFrame]:
        """Whichever registered spatial source has the current color-by
        column, one row per track with its pixel-space centroid, restricted to
        `combined_filtered_track_ids()` -- the *display* subset for both
        the spatial map layer and its remap histogram. The underlying fit
        results (`self._spatial_sources`) are untouched by this -- filters
        only change what's shown, not what was already computed."""
        if self._map_color_by is None or self._base_track_df is None:
            return None
        source = self._table_for_column(self._map_color_by)
        if source is None:
            return None
        merged = self._base_track_df.select("track_id", "y_px", "x_px").join(source, on="track_id", how="inner")
        ids = self.combined_filtered_track_ids()
        if ids is not None:
            merged = merged.filter(pl.col("track_id").is_in(list(ids)))
        return merged

    def map_values_for_histogram(self) -> Optional[np.ndarray]:
        merged = self._filtered_map_df()
        if merged is None or self._map_color_by is None or self._map_color_by not in merged.columns:
            return None
        return merged[self._map_color_by].drop_nulls().to_numpy()

    def map_regions(self) -> Optional[tuple[np.ndarray, dict[int, str]]]:
        """`(labels, {label: class})` the loaded tracks were made with, read
        from the layer's bundle once per bundle, or None without one. The
        names are the regions layer's when it still holds those labels: a
        region renamed since the save is drawn under its new name."""
        if self._result_dir is None:
            return None
        cached = self._map_regions_cache
        if cached is None or cached[0] != self._result_dir:
            labels, regions = load_regions(self._result_dir)
            found = None if labels is None or not regions.table else (labels, region_classes(regions))
            self._map_regions_cache = cached = (self._result_dir, found)
        if cached[1] is None:
            return None
        labels, classes = cached[1]
        live = self._live_region_classes(labels)
        return labels, {label: live.get(label, name) for label, name in classes.items()}

    def _live_region_classes(self, labels: np.ndarray) -> dict[int, str]:
        """`{label: class}` of a regions layer in the viewer painted exactly
        as `labels` (the bundle's), or {} when there is none."""
        for layer in self.viewer.layers:
            if not isinstance(layer, Labels) or layer.metadata.get("regions") is None:
                continue
            data = np.asarray(layer.data)
            if data.shape == labels.shape and np.array_equal(data, labels):
                return region_classes(layer.metadata["regions"])
        return {}

    def track_map_figure(self, vmin: float, vmax: float, log: bool, regions: bool):
        """The Map tab's coloring as a matplotlib figure
        (`track_map.plot_track_map`), over the filtered tracks; None when
        there is nothing to draw."""
        merged = self._filtered_map_df()
        color_by = self._map_color_by
        if merged is None or color_by is None or self._tracks_df_px is None or not vmin < vmax:
            return None
        found = self.map_regions() if regions else None
        labels, classes = found if found is not None else (None, None)
        if color_by in _CLASS_COLUMNS:
            return plot_track_map(
                self._tracks_df_px, merged.select("track_id", color_by), color_by, vmin, vmax,
                pixel_size_um=self.pixel_size_um if self.units_known else None, labels=labels,
                region_classes=classes, title=self._map_title(), class_colors=class_color,
            )
        return plot_track_map(
            self._tracks_df_px,
            merged.select("track_id", color_by),
            color_by,
            vmin,
            vmax,
            log=log,
            pixel_size_um=self.pixel_size_um if self.units_known else None,
            labels=labels,
            region_classes=classes,
            title=self._map_title(),
        )

    def map_title(self) -> Optional[str]:
        """The movie's name, for figure titles."""
        return self._map_title()

    def _map_title(self) -> Optional[str]:
        """The bundle's name (the movie), else the layer's."""
        if self._result_dir is not None:
            return self._result_dir.name
        return self._tracks_layer.name if self._tracks_layer is not None else None

    def show_spatial_map(self) -> None:
        """Draw the spatial map now (the Map tab came into view)."""
        self._update_spatial_map_layer(create=True)

    def _update_spatial_map_layer(self, create: bool = False) -> None:
        """Redraw the map layer. It is only created by `create` (the Map
        tab in view): there is a color as soon as tracks load, and a layer
        nobody asked for would sit over the image."""
        if self._live(self._spatial_map_layer) is None and not (create or self._map_tab.isVisible()):
            return
        merged = self._filtered_map_df()
        if merged is None or self._map_color_by is None or self._tracks_df_px is None:
            return
        color_by = self._map_color_by
        merged = merged.filter(pl.col(color_by).is_not_null())
        if merged.height == 0:
            if self._live(self._spatial_map_layer) is not None:
                self._spatial_map_layer.data = np.empty((0, 2))
            return
        # One point per localization, not per track centroid: a centroid
        # misplaces where a track explored. The tracks layer underneath
        # supplies the connectivity; this carries the track's value.
        vertices = self._tracks_df_px.select("track_id", "y", "x").join(
            merged.select("track_id", color_by), on="track_id", how="inner"
        )
        positions = vertices.select("y", "x").to_numpy()
        values = vertices[color_by].to_numpy()
        track_ids = vertices["track_id"].to_numpy()
        if color_by in _CLASS_COLUMNS:
            # A class is a number with no order to read off a colormap: each
            # in its colour, the same as in the spatial classes' figures.
            palette = np.array([to_rgba(c) for c in CLASS_COLORS])
            colors = palette[(values.astype(int) - 1) % len(CLASS_COLORS)]
            if self._live(self._spatial_map_layer) is None:
                self._spatial_map_layer = self.viewer.add_points(
                    positions, name="diffusion map", features={color_by: values, "track_id": track_ids},
                    face_color=colors, symbol="disc", size=2.5, border_width=0.0, border_color=colors,
                    canvas_size_limits=(4, 10000),
                )
                self._spatial_map_layer.mouse_drag_callbacks.append(self._make_spatial_map_click_callback())
            else:
                self._spatial_map_layer.data = positions
                self._spatial_map_layer.features = {color_by: values, "track_id": track_ids}
                self._spatial_map_layer.face_color = colors
                self._spatial_map_layer.border_color = colors
            return
        if self._live(self._spatial_map_layer) is None:
            self._spatial_map_layer = self.viewer.add_points(
                positions,
                name="diffusion map",
                features={color_by: values, "track_id": track_ids},
                face_color=color_by,
                face_colormap="viridis",
                symbol="disc",
                # Small on purpose: this sits directly on top of the
                # tracks layer, and a size-6 marker was obscuring the
                # trajectory it's meant to annotate.
                size=2.5,
                border_width=0.0,
                # Zoomed out, vispy clamps each marker up to the minimum
                # canvas size and widens its border to half that -- so the
                # border, not the face, is what shows. Colored by the same
                # feature and colormap as the face (and kept on the same
                # contrast limits, `set_map_contrast_limits`), so a
                # clamped dot keeps its color instead of turning into
                # napari's default gray.
                border_color=color_by,
                border_colormap="viridis",
                canvas_size_limits=(4, 10000),
            )
            callback = self._make_spatial_map_click_callback()
            self._spatial_map_layer.mouse_drag_callbacks.append(callback)
        else:
            self._spatial_map_layer.data = positions
            self._spatial_map_layer.features = {color_by: values, "track_id": track_ids}
            self._spatial_map_layer.face_color = color_by
            self._spatial_map_layer.face_colormap = "viridis"
            self._spatial_map_layer.border_color = color_by
            self._spatial_map_layer.border_colormap = "viridis"

    def _make_spatial_map_click_callback(self):
        """Click a point on the spatial map -> select its track --
        `Points.get_value` returns an *index* into `.data` (unlike
        `Tracks.get_value`, which returns a `track_id` directly), so this
        looks the id up via the layer's own `track_id` feature."""

        def _on_click(layer, event):
            if event.type != "mouse_press":
                return
            index = layer.get_value(
                event.position,
                view_direction=event.view_direction,
                dims_displayed=event.dims_displayed,
                world=True,
            )
            if index is not None:
                track_id = int(layer.features["track_id"].iloc[index])
                self.on_viewer_track_clicked(track_id)

        return _on_click

    # -- persistence --

    def _passing_track_ids(self) -> Optional[set]:
        """Tracks passing the pane's length and histogram cuts -- the
        quality filters, as opposed to its region picker, which is a view
        (every row carries its `region_class`). None when no cut is set.
        Read against the unfiltered joined table (see
        `_TracksPane.filtered_track_ids`)."""
        if self._joined_track_df is None:
            return None
        return passing_track_ids(
            self._joined_track_df,
            self._tracks_pane.min_track_length(),
            self._tracks_pane.filters.filters(),
        )

    def _summary_filter_record(self) -> dict:
        """What `passes_filters` in the saved summary means, for the JSON
        beside it."""
        return filter_record(self._tracks_pane.min_track_length(), self._tracks_pane.filters.filters())

    def tracks_summary(self) -> Optional[pl.DataFrame]:
        """The per-track summary (`diffusion.tracks_summary_table`) for the
        loaded layer and the current results, if any."""
        if self._base_track_df is None:
            return None
        result_id = self._result_dir.name if self._result_dir is not None else None
        if result_id is None and self._tracks_layer is not None:
            result_id = self._tracks_layer.name
        results = self._per_track_results()
        return tracks_summary_table(
            self._base_track_df,
            results,
            result_id=result_id,
            pixel_size_um=self.pixel_size_um,
            passing_ids=self._passing_track_ids(),
        )

    def _export_tracks_csv(self) -> None:
        table = self.tracks_summary()
        if table is None:
            return
        stem = Path(TRACKS_SUMMARY_FILENAME).stem
        default_dir = self._result_dir if self._result_dir is not None else Path.home()
        default_name = f"{table['result_id'][0]}_{stem}.csv" if table.height else f"{stem}.csv"
        path, _filter = QFileDialog.getSaveFileName(
            self, "Export per-track summary", str(default_dir / default_name), "CSV (*.csv)"
        )
        if not path:
            return
        try:
            table.write_csv(path)
        except OSError as exc:
            self._posterior_tab.report_error(f"could not write {path}: {exc}")
            return
        self._posterior_tab.report_saved(f"exported {table.height} tracks to {path}")

    def _save_results(self) -> None:
        """Save what the widget shows now (`outputs.analysis_outputs`). The
        deconvolutions the tables need (each group's D and α populations)
        are computed on a worker first (`_tables_worker`); the rest is
        written when it returns."""
        if self._result_dir is None or self._save_worker is not None:
            return
        table = self.tracks_summary()
        if table is None:
            return
        # The populations are over the tracks the filters pass -- the same
        # set `passes_filters` marks in the summary table -- split by region
        # class when there are several, and by spatial class.
        ids = self.combined_filtered_track_ids()
        by_class = self.group_track_ids(ids)
        extra = {
            "tracks_summary_filters": self._summary_filter_record(),
            "packages": _analysis_packages(),
            # Which region(s) this is the analysis of: a bundle saved within regions holds one.
            "regions_analyzed": self.analyzed_region_names(),
        }
        analysis, fbm, spatial = self._posterior, self._fbm, self._spatial
        msd = self._msd_window if self._msd_df is not None else None
        result_dir = self._result_dir

        def write(_result=None) -> None:
            self._save_worker = None
            self._update_save_enabled()
            summary, tables = analysis_outputs(
                analysis, fbm, spatial, ids, by_class, msd=msd, result_id=result_dir.name,
                pixel_size_um=self.pixel_size_um, frame_shape_px=frame_shape_px(result_dir),
                path_network=bundle_network(result_dir),
            )
            summary.update(extra)
            write_diffusion_results(result_dir, tracks_summary=table, summary=summary, **tables)
            self._analysis_unsaved = False
            self._posterior_tab.report_saved(f"saved {table.height} tracks' analysis to {result_dir.name}/")
            if fbm is not None:
                self._fbm_tab.refresh()  # the α populations it shows may have just been computed

        if analysis is None and (fbm is None or fbm.likelihoods is None):
            write()
            return
        self._posterior_tab.report_caution("saving: deconvolving the populations…")
        on_bar = self._worker is None and self.begin_progress("saving")
        worker = _tables_worker(analysis, output_groups(ids, by_class, spatial), fbm,
                                self.stage_callback if on_bar else None)
        if on_bar:
            # Unless a run took the bar meanwhile (`start_worker`).
            worker.returned.connect(lambda _r: self._worker is None and self.end_progress())
            worker.errored.connect(lambda _e: self._worker is None and self.end_progress())
        worker.returned.connect(write)
        worker.errored.connect(self._save_failed)
        self._save_worker = worker
        self._save_button.setEnabled(False)
        worker.start()

    def _save_failed(self, exc: Exception) -> None:
        self._save_worker = None
        self._update_save_enabled()
        self._posterior_tab.report_error(f"could not save: {exc}")
