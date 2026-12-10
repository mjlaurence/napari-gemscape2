"""Experiment-list napari dock widget: browse a folder of raw timelapses,
see per-file processing status at a glance, load a bundle's layers on
selection, and run detect+track on the current selection in the background.

Rewritten from scratch rather than ported from napari-gemscape's
`InputFileList`/`FilepathItem` (see that repo's `widgets/file_input_widgets.py`):
status is painted as a colored dot via a real `QStyledItemDelegate` instead
of a text-glyph prefix, keybindings are explicit and shown in the header
instead of a few ad hoc (partly broken -- its Up/Down handlers were
no-ops) `keyPressEvent` branches, and there's exactly one execution path
(threaded, in-process) instead of gemscape's separate interactive-handler
and subprocess-batch-script implementations of the same pipeline.

Deliberately excluded (see the project plan): an in-app code-exec tab and
the diffusion-analysis step -- this widget's job is browse/load/run-
detect-track, nothing else. Pipeline parameter tuning (including the
Detect tab's PSF width and frame-range/regions scope controls)
lives in
`widgets/params_panel.py::PipelineParamsWidget`, which stays viewer-
agnostic; this module is what actually resolves the regions controls
into a boolean mask and a labels image, by reading the Labels layer
picked in that panel (`_build_regions`). "New layer" adds one and
`_on_region_layers_changed` keeps the picker in step with the viewer
(renames included), so which regions a run covers is a deliberate pick
rather than a side-effect of which layer was last clicked. Each label is
one region: detections are stamped with it (`regions.label_points`) and
tracking links each region on its own.

A row with a saved bundle is also a live session as soon as it's shown
(`_adopt_bundle_session`): its detections can be linked, and its tracks
re-filtered and re-saved, without re-running detect.

This widget always runs `run_detect_step` with a `progress_callback`
(for the live frame-count/cancel UI): the whole range is still one
`localize_stack` call, watched through a `spotsolve.Progress` (see
`pipeline.run_detect_step`'s docstring), so what the widget finds is what
the headless runner finds. The Detect tab's "cores" spinbox
(`get_n_threads`) is that call's `n_threads`.

Drag-and-drop accepts a dropped folder anywhere on this dock widget (not
just precisely on the list rows) -- both `_ExperimentListView` and the
outer `ExperimentListWidget` implement it, since the list no longer fills
the whole panel now that the params form sits below it.

The pipeline runs one image at a time, on the current row, from the
params-panel tabs' own buttons. Detect and track run
independently, in the background through one `self._worker` slot, against
a `pipeline.PipelineSession` held in `self._session`, so changing one
stage's knobs and re-running it doesn't force redoing the earlier stages.
The session resets on selection change (see `_on_selection_changed`) --
it's scoped to "the image currently being worked on", not persisted across
items. Detect can be cancelled from its own button (`_cancel_active_run`)
-- cooperatively, see `pipeline.PipelineCancelled`'s docstring for what
that actually guarantees per stage.

Multi-file runs start from a finished movie: "Batch from this movie…"
(`widgets/batch_dialog.py`) takes the current row's *saved* bundle as the
template and runs its settings -- detect+track from its manifest, the
diffusion analysis from its saved `diffusion_summary.json` -- over the
other movies ticked in the dialog. That keeps the filter histograms'
role: the cuts are chosen by looking at one movie, then reused, never
set blind. The batch goes through the same `batch.detect_track_bundle`
and `diffusion_batch.analyze_bundle` as the `gemscape2` CLI, and writes
the CLI config that re-runs it.

Regions are painted per movie, and each movie's mask is saved to its
result dir as it is painted (`_autosave_regions`, a second after the last
edit, and again on leaving the row or opening the batch) -- before or
after it has results. So a folder can be masked first and batched after,
or batched, then masked where needed and batched again: the batch
restricts each movie to its own saved mask (whole field without one), the
row shows a mask glyph while it has one (`ExperimentEntry.has_regions`),
and the glyph turns amber when the mask was edited after the results were
saved (`ExperimentEntry.mask_stale`) -- those are the movies to re-run.
A template analyzed within regions narrows that: only movies with a
region of each of its region names are run, within those regions alone
(`batch.movie_mask`), and movies already analyzed with the template's
settings are left alone (see `widgets/batch_dialog.py`). Those runs
write to a results folder per region (`results/<region>/<movie>/`), not
to the rows' own bundles.

A movie run here with "restrict to regions" on is saved the same way
(`_session_outputs`): one bundle per region name, each in that region's
folder, where a batch within that region would put it -- so a region's
results sit together however they were made. A row without a bundle of
its own follows them (`ExperimentEntry.region_results`): its dot is
green once every region painted on the movie has been analyzed, orange
while only some have, and its tooltip lists each region. Selecting it
shows one region's bundle; "Results shown" (`bundle_picker`) picks
which, and that bundle is what the diffusion widget saves to and what
"Batch from this movie…" takes as its template.

"restrict to 1D" (the regions panel's second switch) analyzes diffusion
along a path (`napari_gemscape2.path1d`). It asks for the path image --
a second file, picked in the movie's folder, its `*red*` namesake
pre-selected -- shown as a red layer under the regions; the dendrite is
painted over on the regions layer as any region is. The path image is
thresholded once, in the background (`_start_path`), and the spline is
traced within the painted regions when "Fit" is pressed, before Detect,
and when a movie with a mask is opened (`_refit_path`) -- not while
painting: an edit only dims it as out of date (`_mark_path_stale`). It is
saved as `splines.h5` beside the mask and drawn as a "splines" layer. Detection is restricted to the regions; after
linking, every track is projected onto the spline (`path1d.project_tracks`,
in the track worker), so the Tracks layer carries the path columns and
the diffusion widget's analysis is 1D. Saving writes the raw 2D tracks,
the 1D projection, the spline and the kymographs into each bundle.
A region set to 2D in the regions table (`Regions.two_d_classes`) is
left out of all that: no spline is traced in it, its tracks are not
projected, and its bundle is saved as a 2D one -- so one movie can hold
dendrites analyzed along their path beside a cell body analyzed in 2D.

Runs write **nothing** until "Save results" is pressed
(`_save_result`). The filter histograms on both tabs are the reason:
the cuts they set are chosen by looking at a finished stage's output, so
committing the bundle the instant linking returned would mean saving
before the decision that shapes it had been made. `has_unsaved_session`
on the list row is what marks the gap in between.

Filters also drive the viewer live: `_update_points_layer` and
`_update_tracks_layer` redraw the "points (preview)"/"tracks (preview)"
layers through the current cuts on every handle move, so a spot that
fails a cut leaves the image as the cut is made. That immediacy is the
point of keeping the histogram next to the viewer instead of in a
report. Saving then hands those same layers their final names
(`_promote_preview_layers`) without touching the image layer or the regions
layers, so the view doesn't reset out from under the user at the moment
the work is committed. Every layer here is built by
`viewer.py`'s `add_image_layer`/`add_points_layer`/`add_tracks_layer`,
which is what makes preview and final look identical.
"""

from __future__ import annotations

import copy
import threading
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Callable, Optional

import numpy as np
import polars as pl
from napari.layers import Image, Labels
from napari.qt.threading import thread_worker
from natsort import natsorted
from qtkit.napari import live_layer
from qtpy.QtCore import QModelIndex, QObject, QRect, QSize, Qt, QTimer, Signal
from qtpy.QtGui import QColor, QFontMetrics, QPainter, QPen
from qtpy.QtWidgets import (
    QAbstractItemView,
    QComboBox,
    QFileDialog,
    QLabel,
    QListWidget,
    QFrame,
    QHBoxLayout,
    QListWidgetItem,
    QMessageBox,
    QProgressBar,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QSplitter,
    QStyle,
    QStyledItemDelegate,
    QStyleOptionViewItem,
    QVBoxLayout,
    QWidget,
)

from napari_gemscape2 import path1d, units
from napari_gemscape2.batch import (
    RegionResult,
    bundle_holds,
    region_folders,
    region_params,
    region_results,
    split_by_region,
    clear_bundle_path_outputs,
    write_batch_config,
)
from napari_gemscape2.results import (
    DIFFUSION_SUMMARY_FILENAME,
    TRACKS_FILENAME,
    build_manifest,
    result_dir_for,
    has_mask,
    has_result,
    load_mask,
    mask_is_stale,
    package_provenance,
    load_manifest,
    result_class_names,
    save_mask,
    write_detection_result,
    write_result,
)
from napari_gemscape2.io_formats import SUPPORTED_SUFFIXES as SUPPORTED_FORMATS
from napari_gemscape2.pipeline import (
    PipelineCancelled,
    PipelineSession,
    apply_filters,
    apply_track_filters,
    estimate_gain,
    filter_mask,
    load_session,
    run_detect_step,
    run_track_step,
    session_from_bundle,
    session_manifest_extra,
    track_features_df,
    track_metrics_df,
)
from napari_gemscape2.regions import Regions, label_points, present_labels
from napari_gemscape2.viewer import (
    ImageDisplay,
    ResultDisplay,
    add_image_layer,
    REGIONS_LAYER_NAME,
    add_regions_layer,
    region_classes,
    add_points_layer,
    add_tracks_layer,
    layer_units_metadata,
    load_image_display,
    load_result_display,
    set_points_layer_data,
    set_region_bundle_provider,
    set_tracks_layer_data,
    show_image,
    show_result,
)
from napari_gemscape2.widgets.batch_dialog import (
    BatchDialog,
    BatchEmitter,
    BatchPlan,
    batch_config_path,
    run_batch_worker,
)
from napari_gemscape2.widgets.params_panel import PipelineParamsWidget


def _package_provenance() -> dict:
    """Provenance for a bundle's manifest: the versions and commits of the
    packages that produced it."""
    import spotsolve
    import napari_gemscape2

    return package_provenance(spotsolve, napari_gemscape2)


def _stale_analyses(written: list) -> str:
    """What to add to a save's status line when it left a saved diffusion analysis behind that no longer
    matches the bundle's tracks (`pooling.analysis_problem`), or "": a save of new tracks, or of the
    detections alone (which removes the tracks), doesn't touch the analysis made from the old ones."""
    from napari_gemscape2.pooling import analysis_problem

    stale = [result_dir for _region, result_dir, *_counts in written
             if (result_dir / DIFFUSION_SUMMARY_FILENAME).exists() and analysis_problem(result_dir)]
    if not stale:
        return ""
    if len(written) == 1:
        return " — its saved diffusion analysis no longer matches: Run and Save analysis again"
    names = ", ".join(repr(d.parent.name) for d in stale)
    return f" — the saved diffusion analysis of {names} no longer matches: Run and Save analysis again"


def _dropped_folder(event) -> Optional[Path]:
    """First local directory among an event's dropped URLs, if any."""
    for url in event.mimeData().urls():
        path = Path(url.toLocalFile())
        if path.is_dir():
            return path
    return None


class Status(str, Enum):
    UNTOUCHED = "untouched"
    COMPLETE = "complete"
    SKIP = "skip"


STATUS_COLORS = {
    Status.UNTOUCHED: QColor("#9a9a9a"),
    Status.COMPLETE: QColor("#22c55e"),
    Status.SKIP: QColor("#5a5a5a"),
}
# A movie some of whose painted regions a batch has analyzed, and some not
# (`ExperimentEntry.regions_analyzed`).
PARTIAL_COLOR = QColor("#f97316")


@dataclass
class ExperimentEntry:
    image_path: Path
    result_dir: Path
    status: Status = Status.UNTOUCHED
    n_tracks: Optional[int] = None
    # True while this item's session holds results (a detect or link run,
    # or filters moved since the last save) that aren't in its bundle --
    # painted as an amber ring by ExperimentItemDelegate. Leaving the item
    # while it is set asks first (`_confirm_leave_session`). Cleared by a
    # save, or by choosing to discard.
    has_unsaved_session: bool = False
    # True while its result dir holds a regions mask (`results.has_mask`)
    # -- painted as a mask glyph, since it decides what a batch analyzes.
    has_regions: bool = False
    # True while its results were made with a mask other than the one
    # saved now (`results.mask_is_stale`) -- the glyph turns amber.
    mask_stale: bool = False
    # What runs within regions (this movie's own, or a batch's) have
    # written for each region painted in its mask
    # (`batch.region_results`): those bundles are in the regions' own
    # results folders, not in `result_dir`, so `status` knows nothing of
    # them.
    region_results: list[RegionResult] = field(default_factory=list)

    def refresh_mask_state(self) -> None:
        self.has_regions = has_mask(self.result_dir)
        self.region_results = region_results(self.result_dir)
        self.mask_stale = mask_is_stale(self.result_dir) or any(r.stale for r in self.region_results)

    def bundles(self) -> list[tuple[str, Path]]:
        """The movie's saved bundles as `(name, folder)`, the one its row
        shows first first: one per region analyzed, in that region's
        results folder, then the row's own -- a run over the whole field,
        or one saved before results within regions went to the regions'
        folders."""
        found = [(r.region, r.result_dir) for r in self.region_results if r.analyzed]
        if has_result(self.result_dir):
            name = "all regions together" if result_class_names(self.result_dir) else "whole field"
            found.append((name, self.result_dir))
        return found

    def bundle_is_stale(self, bundle_dir: Path) -> bool:
        """Whether the mask was edited since the results in `bundle_dir`
        (one of `bundles`) were made."""
        for r in self.region_results:
            if r.result_dir == bundle_dir:
                return r.stale
        return mask_is_stale(bundle_dir)

    @property
    def regions_analyzed(self) -> Optional[bool]:
        """True when every region painted in the mask has been analyzed,
        False when some of them have, None when none has (or nothing is
        painted)."""
        done = [r.analyzed for r in self.region_results]
        return all(done) if any(done) else None

    def dot_color(self) -> QColor:
        """The row's status dot. A movie with a bundle of its own is
        complete; one without, but with regions analyzed, is complete
        when every painted region is, and partial otherwise."""
        if self.status is Status.UNTOUCHED and self.regions_analyzed is not None:
            return STATUS_COLORS[Status.COMPLETE] if self.regions_analyzed else PARTIAL_COLOR
        return STATUS_COLORS[self.status]

    def count_text(self) -> str:
        """What follows the file name: the tracks saved, or how many of
        its regions have been analyzed."""
        if self.status is Status.COMPLETE:
            return f"{self.n_tracks} tracks" if self.n_tracks is not None else ""
        if self.status is Status.SKIP or self.regions_analyzed is None:
            return ""
        done = [r for r in self.region_results if r.analyzed]
        if not self.regions_analyzed:
            return f"{len(done)} of {len(self.region_results)} regions analyzed"
        n_tracks = sum(r.n_tracks or 0 for r in done)
        return f"{n_tracks} tracks in {len(done)} region{'s' if len(done) != 1 else ''}"

    def region_lines(self) -> list[str]:
        """One line per painted region for the row's tooltip, once any has been analyzed."""
        if self.regions_analyzed is None:
            return []

        def line(r: RegionResult) -> str:
            if not r.analyzed:
                return f"{r.region}: not analyzed"
            tracks = f"{r.n_tracks} tracks" if r.n_tracks is not None else "analyzed"
            changed = ", repainted since" if r.stale else ""
            return f"{r.region}: {tracks}{changed}  ({r.result_dir.parent.name}/{r.result_dir.name})"

        return [line(r) for r in self.region_results]


class ExperimentItem(QListWidgetItem):
    def __init__(self, entry: ExperimentEntry):
        super().__init__()
        self.entry = entry
        self.setToolTip(str(entry.image_path))

    def data(self, role):
        if role != Qt.ItemDataRole.ToolTipRole:
            return super().data(role)
        lines = [str(self.entry.image_path)]
        if self.entry.mask_stale:
            lines.append("mask changed since the results were saved: run it again (or batch it) to apply it")
        elif self.entry.has_regions:
            lines.append("regions mask saved: runs are restricted to it")
        return "\n".join(lines + self.entry.region_lines())

    def set_status(self, status: Status, **extra) -> None:
        self.entry.status = status
        for key, value in extra.items():
            setattr(self.entry, key, value)


class ExperimentItemDelegate(QStyledItemDelegate):
    """Paints a status dot + filename (+ track count once known), and a
    mask glyph at the right edge for a movie with saved regions -- amber,
    and hollow if the mask was erased, when its results are out of date.

    The dot is green for a movie with a saved bundle. A movie analyzed
    within its regions has no bundle of its own
    (`ExperimentEntry.region_results`): its dot is green once every
    region painted on it is analyzed, and orange while only some are."""

    DOT_DIAMETER = 8
    PADDING = 8
    ROW_HEIGHT = 26
    MASK_SIZE = 10
    MASK_COLOR = QColor("#38bdf8")
    STALE_MASK_COLOR = QColor("#f59e0b")

    def paint(self, painter: QPainter, option: QStyleOptionViewItem, index: QModelIndex) -> None:
        list_widget = self.parent()
        item = list_widget.item(index.row())
        entry = item.entry

        painter.save()
        selected = option.state & QStyle.StateFlag.State_Selected
        if selected:
            painter.fillRect(option.rect, option.palette.highlight())
            text_color = option.palette.highlightedText().color()
        else:
            text_color = option.palette.text().color()

        dot_rect = QRect(
            option.rect.left() + self.PADDING,
            option.rect.center().y() - self.DOT_DIAMETER // 2,
            self.DOT_DIAMETER,
            self.DOT_DIAMETER,
        )
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(entry.dot_color())
        painter.drawEllipse(dot_rect)

        if entry.has_unsaved_session:
            painter.setPen(QPen(QColor("#f59e0b"), 1.5))
            painter.setBrush(Qt.BrushStyle.NoBrush)
            painter.drawEllipse(dot_rect.adjusted(-3, -3, 3, 3))

        right = self.PADDING
        if entry.has_regions or entry.mask_stale:
            # A framed patch: an outline with a translucent fill.
            mask_rect = QRect(
                option.rect.right() - self.PADDING - self.MASK_SIZE,
                option.rect.center().y() - self.MASK_SIZE // 2,
                self.MASK_SIZE,
                self.MASK_SIZE,
            )
            color = self.STALE_MASK_COLOR if entry.mask_stale else self.MASK_COLOR
            fill = QColor(color)
            fill.setAlpha(90 if entry.has_regions else 0)
            painter.setPen(QPen(color, 1.5))
            painter.setBrush(fill)
            painter.drawRoundedRect(mask_rect, 2, 2)
            right += self.MASK_SIZE + self.PADDING
        text_rect = option.rect.adjusted(self.PADDING * 2 + self.DOT_DIAMETER, 0, -right, 0)
        label = entry.image_path.name
        if entry.count_text():
            label += f"   ({entry.count_text()})"
        painter.setPen(text_color)
        # Plain drawText into a rect this narrow just hard-clips a long
        # filename mid-character with no visual cue there's more --
        # elide it instead (full path is still available via the
        # item's tooltip, set in `ExperimentItem.__init__`).
        metrics = QFontMetrics(painter.font())
        elided = metrics.elidedText(label, Qt.TextElideMode.ElideRight, text_rect.width())
        painter.drawText(text_rect, int(Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignLeft), elided)
        painter.restore()

    def sizeHint(self, option: QStyleOptionViewItem, index: QModelIndex) -> QSize:
        return QSize(option.rect.width(), self.ROW_HEIGHT)


class _ExperimentListView(QListWidget):
    """The list itself: folder scanning + keybindings. Composed inside
    `ExperimentListWidget`, which owns the run/progress machinery."""

    KEYBINDINGS = "Enter: load · X: skip · U: unmark · F5: rescan"

    def __init__(self) -> None:
        super().__init__()
        self.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        self.setDragEnabled(True)
        self.setAcceptDrops(True)
        # QAbstractItemView delivers drag/drop events to its internal
        # viewport() widget, not to `self` -- setAcceptDrops(True) above
        # only sets the Qt::WA_AcceptDrops flag on `self`, so without this
        # the OS/Qt platform layer never delivers a real (non-synthetic)
        # drop over the visible list rows, only over `self`'s own margins.
        self.viewport().setAcceptDrops(True)
        self.setDropIndicatorShown(True)
        self.setItemDelegate(ExperimentItemDelegate(self))
        self.folder_path: Optional[Path] = None
        self.results_root: Optional[Path] = None
        # Set by the owning ExperimentListWidget so a folder reload can be
        # refused while a run is in flight (see load_folder) -- a fresh
        # QListWidgetItem per row would otherwise silently detach the
        # in-flight run's own item from the reloaded list (Finding 4).
        self.is_busy: Callable[[], bool] = lambda: False
        self.on_busy_blocked: Callable[[], None] = lambda: None
        # Asked before a reload replaces every row (and with them the
        # in-memory session of whichever row was being worked on); False
        # keeps the current list.
        self.confirm_reload: Callable[[], bool] = lambda: True

    def keyPressEvent(self, event) -> None:
        key = event.key()
        if key in (Qt.Key.Key_X, Qt.Key.Key_Delete, Qt.Key.Key_Backspace):
            for item in self.selectedItems():
                item.set_status(Status.SKIP)
            self.viewport().update()
            return
        if key == Qt.Key.Key_U:
            for item in self.selectedItems():
                item.set_status(Status.UNTOUCHED)
            self.viewport().update()
            return
        if key == Qt.Key.Key_F5:
            if self.folder_path is not None:
                self.load_folder(self.folder_path)
            return
        super().keyPressEvent(event)

    def dragEnterEvent(self, event) -> None:
        if event.mimeData().hasUrls():
            event.accept()
        else:
            event.ignore()

    def dragMoveEvent(self, event) -> None:
        # QAbstractItemView's own default dragMoveEvent re-validates every
        # move tick against the model's canDropMimeData -- QListModel only
        # understands its own internal "application/x-qabstractitemmodeldatalist"
        # mime type, not an OS file drag's "text/uri-list", so without this
        # override the drop indicator shows "forbidden" for the whole drag
        # even though dragEnterEvent above already accepted it.
        if event.mimeData().hasUrls():
            event.accept()
        else:
            event.ignore()

    def dropEvent(self, event) -> None:
        folder = _dropped_folder(event)
        if folder is not None:
            self.load_folder(folder)

    def load_folder(self, folder_path: Path) -> None:
        """List the movies in `folder_path`, with their bundles in its own
        `results/`. Always that folder's: a results root carried over from the
        previously loaded folder once saved one experiment's bundles among
        another's."""
        if self.is_busy():
            self.on_busy_blocked()
            return
        if not self.confirm_reload():
            return
        self.clear()
        self.folder_path = Path(folder_path)
        self.results_root = self.folder_path / "results"

        files = [
            p for p in natsorted(self.folder_path.iterdir())
            if not p.name.startswith(".") and p.suffix.lower() in SUPPORTED_FORMATS
        ]
        # Path images ("restrict to 1D") sit beside their movies: a `*red*`
        # file that is another file's namesake is listed skipped (U unmarks it).
        path_images = {
            match for p in files if "red" not in p.stem.lower()
            for match in [path1d.find_matching_path_image(p, files)] if match is not None
        }
        for file_path in files:

            result_dir = result_dir_for(self.results_root, file_path)
            entry = ExperimentEntry(image_path=file_path, result_dir=result_dir)
            entry.refresh_mask_state()
            item = ExperimentItem(entry)

            if has_result(result_dir):
                n_tracks = load_manifest(result_dir)["params"]["n_tracks"]
                item.set_status(Status.COMPLETE, n_tracks=n_tracks)
            elif file_path in path_images and not entry.has_regions:
                item.set_status(Status.SKIP)

            self.addItem(item)

    def items(self) -> list[ExperimentItem]:
        return [self.item(i) for i in range(self.count())]


class _ProgressEmitter(QObject):
    updated = Signal(int, int, str)


class ExperimentListWidget(QWidget):
    """Dock widget: folder-scan list + params tabs + progress bar."""

    # The current row's saved bundles (`region_bundles`) changed, or which one is on screen.
    region_bundles_changed = Signal()

    def __init__(self, napari_viewer) -> None:
        super().__init__()
        self.viewer = napari_viewer
        # The diffusion widget lists this movie's region bundles and switches between them through this.
        set_region_bundle_provider(napari_viewer, self)
        # The one Detect/Track worker, while it runs against
        # `self._session_item`. Also what guards `_on_selection_changed`,
        # so clicking a different row mid-run can't rug the viewer layers
        # out from under it (Finding: napari's layer list going blank on a
        # mid-detect selection change).
        self._worker = None
        self._cancel_event: Optional[threading.Event] = None
        self._session: Optional[PipelineSession] = None
        self._session_item: Optional[ExperimentItem] = None
        # Re-entrancy guard for the `setCurrentItem` call `_on_selection_changed`
        # makes to revert a blocked switch -- without it, that call's own
        # `currentItemChanged` re-entry would run the "leaving this row"
        # cleanup against the row we're refusing to leave.
        self._reverting_selection = False
        # The Labels layer the regions picker has chosen, held as the layer
        # itself rather than its name, so a rename doesn't lose it (see
        # `_on_region_layers_changed`).
        self._regions_layer: Optional[Labels] = None

        # The session's own detections/tracks layers, held as layers rather
        # than looked up by name: a filter drag redraws them in place, Save
        # renames them, and the user may rename them too. Checked for still
        # being in the viewer before each use (`_live`), since anything can
        # remove a layer.
        self._points_layer = None
        self._tracks_layer = None
        # Per-track metrics and per-vertex features for the session's
        # current `tracks_df`, computed once per link run rather than on
        # every handle move: `(tracks_df, metrics, features)`.
        self._track_cache: Optional[tuple] = None
        # Filter drags redraw the viewer through these rather than on every
        # mouse-move event: a Tracks layer rebuild is far slower than the
        # rate a handle emits, and queuing one per event made dragging lag.
        self._points_redraw = _debounce_timer(self, self._update_points_layer)
        self._tracks_redraw = _debounce_timer(self, self._update_tracks_layer)
        # A scale spinbox emits per arrow-click and per keystroke, and
        # applying one re-aggregates every track metric and redraws the
        # tracks layer -- so it lands once the typing stops, on a longer
        # fuse than a filter drag (which is a gesture, not an edit).
        self._scale_change = _debounce_timer(self, self._apply_image_scale_change, msec=300)
        # The movie's mask is saved a second after the last edit to it --
        # a brush stroke is a burst of paint events, and each save rewrites
        # the whole image.
        self._mask_save = _debounce_timer(
            self, lambda: self._autosave_regions(self.list_view.currentItem()), msec=1000
        )

        # Showing a row's image (or bundle) runs in a worker, started after
        # a short pause in row changes so that arrowing down the list does
        # not queue a full stack read per row passed over. The generation
        # counter is how a load that finishes after the user moved on (or
        # started working on the row) knows to discard its result.
        self._load_generation = 0
        self._pending_load_item: Optional[ExperimentItem] = None
        self._load_timer = QTimer(self)
        self._load_timer.setSingleShot(True)
        self._load_timer.setInterval(150)
        self._load_timer.timeout.connect(self._start_item_load)
        self._loading_text = ""
        # The last row load that landed, kept so the session for that row
        # reuses the stack already in memory instead of reading it again.
        self._loaded: Optional[tuple[ExperimentItem, ImageDisplay]] = None
        # The saved bundle on screen (one of the row's
        # `ExperimentEntry.bundles`), None for a row showing its raw
        # image; the one a load was asked to show, if any; and a line for
        # the save status once that load lands (`_show_bundle`).
        self._shown_bundle: Optional[Path] = None
        self._pending_bundle: Optional[Path] = None
        self._load_note: Optional[str] = None
        self.setAcceptDrops(True)

        header = QLabel(_ExperimentListView.KEYBINDINGS)
        header.setStyleSheet("color: gray; font-size: 11px;")

        self.list_view = _ExperimentListView()
        self.list_view.currentItemChanged.connect(self._on_selection_changed)
        self.list_view.is_busy = lambda: self._worker is not None
        self.list_view.on_busy_blocked = lambda: self.progress_label.setText(
            "a run is in progress — finishing before loading a new folder"
        )
        self.list_view.confirm_reload = self._confirm_reload

        self.open_button = QPushButton("Open folder…")
        self.open_button.clicked.connect(self._open_folder_dialog)
        self.batch_button = QPushButton("Batch from this movie…")
        self.batch_button.setToolTip(
            "Run the selected movie's saved settings (detect+track, and its\n"
            "saved diffusion analysis) over other movies in this folder."
        )
        self.batch_button.clicked.connect(self._open_batch_dialog)
        self.update_button = QPushButton("Update all…")
        self.update_button.setToolTip(
            "Bring every movie in this folder (or the whole project) up to date with the project's settings\n"
            "(gemscape2_project.toml): each region painted in each movie's mask is tracked if its tracks are\n"
            "missing or were made otherwise, and analyzed if its analysis is missing or out of date. Shows\n"
            "what it would run, and why, first. With no project settings yet, offers to make the selected\n"
            "movie's saved settings the project's."
        )
        self.update_button.clicked.connect(self._open_update_dialog)
        self.pool_button = QPushButton("Pool…")
        self.pool_button.setToolTip(
            "Pool one region's saved diffusion analyses across this folder's movies into\n"
            "one population, the movies of one worm's field -- its two focal planes --\n"
            "merged into one replicate. Writes pooled tables and the gemscape2 pool\n"
            "config that re-runs it to results/pooled/<region>/."
        )
        self.pool_button.clicked.connect(self._open_pool_dialog)
        self._pool_dialog = None
        self.check_button = QPushButton("Check…")
        self.check_button.setToolTip(
            "Read back one region's results bundles (or all of them) and list the broken ones (a\n"
            "file that can't be read or is missing) and the out-of-date ones (an analysis fitted\n"
            "on tracks re-saved since), before pooling or a batch trips on them. Changes nothing."
        )
        self.check_button.clicked.connect(self._open_check_dialog)
        self._check_dialog = None
        button_row = QHBoxLayout()
        button_row.addWidget(self.open_button)
        button_row.addWidget(self.batch_button)
        button_row.addWidget(self.update_button)
        button_row.addWidget(self.pool_button)
        button_row.addWidget(self.check_button)
        # Which of the row's saved bundles is on screen: a movie analyzed
        # within regions has one per region, each in that region's results
        # folder. Shown only for such a row.
        self.bundle_picker = QComboBox()
        self.bundle_picker.setToolTip(
            "A movie analyzed within regions has one results bundle per region, in\n"
            "that region's folder (results/<region>/<movie>/). This picks the one on\n"
            "screen: the one the diffusion analysis is saved to, and the template of\n"
            "\"Batch from this movie…\"."
        )
        self.bundle_picker.activated.connect(self._on_bundle_picked)
        self.bundle_row = QWidget()
        bundle_layout = QHBoxLayout(self.bundle_row)
        bundle_layout.setContentsMargins(0, 0, 0, 0)
        bundle_layout.addWidget(QLabel("Results shown:"))
        bundle_layout.addWidget(self.bundle_picker, 1)
        self.bundle_row.setVisible(False)
        # The running batch: its plan, cancel flag and one line per movie
        # (shown when it ends). `self._worker` holds the worker itself, so
        # everything that waits on a step run also waits on a batch.
        self._batch_plan: Optional[BatchPlan] = None
        self._batch_log: list[str] = []
        self._batch_current = ""

        self.params_panel = PipelineParamsWidget()
        self.params_panel.detectRequested.connect(self._run_detect_step)
        self.params_panel.detectCancelRequested.connect(self._cancel_active_run)
        self.params_panel.estimateGainRequested.connect(self._estimate_gain)
        self.params_panel.trackRequested.connect(self._run_track_step)
        self.params_panel.saveRequested.connect(self._save_result)
        self.params_panel.saveDetectionsRequested.connect(self._save_detection_result)
        self.params_panel.nextMovieRequested.connect(self._open_next_item)
        regions_panel = self.params_panel.regions_panel
        regions_panel.newLayerRequested.connect(self._on_new_regions_layer_requested)
        regions_panel.layerChosen.connect(self._on_region_layer_chosen)
        regions_panel.regionsEdited.connect(self._mask_save.start)
        # Diffusion along a path ("restrict to 1D"): the path image, its
        # threshold (computed once per image, in a worker), and the spline
        # traced on it within the painted regions.
        self._path_image: Optional[Path] = None
        self._path_enhancement: Optional[path1d.PathEnhancement] = None
        self._path_network: Optional[path1d.PathNetwork] = None
        self._path_worker = None
        self._path_generation = 0
        self._path_layer = None
        self._splines_layer = None
        self._path_settings_change = _debounce_timer(self, self._on_path_settings_changed, msec=500)
        regions_panel.oneDToggled.connect(self._on_1d_toggled)
        regions_panel.pathImageRequested.connect(self._choose_path_image)
        regions_panel.pathSettingsChanged.connect(self._path_settings_change.start)
        regions_panel.refitRequested.connect(lambda: self._refit_path(self.list_view.currentItem()))
        # Keep the regions picker showing the viewer's Labels layers.
        # Adding/removing/reordering layers is caught on the layer list
        # itself; a *rename* is an event on the layer, so
        # `_on_region_layers_changed` (re)connects to each Labels layer as
        # it goes -- napari's emitters ignore a duplicate connect, so this
        # can run as often as it likes.
        self.viewer.layers.events.inserted.connect(self._on_region_layers_changed)
        self.viewer.layers.events.removed.connect(self._on_region_layers_changed)
        self.viewer.layers.events.reordered.connect(self._on_region_layers_changed)
        self.viewer.layers.selection.events.active.connect(self._on_active_layer_changed)
        self._on_region_layers_changed()
        self.params_panel.pointFiltersChanged.connect(self._on_point_filters_changed)
        self.params_panel.trackFiltersChanged.connect(self._on_track_filters_changed)
        self.params_panel.imageScaleChanged.connect(self._on_image_scale_changed)

        self.progress_label = QLabel("")
        self.progress_label.setWordWrap(True)
        # Without this, an unwrapped/long status string (e.g. a full file
        # name or error message) sets its sizeHint as the label's minimum
        # width, which propagates up through `bottom_layout` and the
        # splitter to the dock widget itself -- making the dock refuse to
        # shrink narrower than whatever the longest message so far was.
        # Ignored lets the label shrink freely; word wrap keeps the text
        # readable instead of clipping it.
        self.progress_label.setSizePolicy(
            QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred
        )
        self.progress_bar = QProgressBar()
        self.progress_bar.setVisible(False)
        # Show actual counts, not just a bare percentage -- with the SFW
        # solver itself not speedable, seeing "137/500" (via `_on_progress`
        # driving the bar's range/value directly, frame-granular during
        # detect) is the only progress signal available for a long run.
        self.progress_bar.setFormat("%p%  (%v / %m)")

        # The params panel's tabs (esp. with an "Expert settings" section
        # expanded) want more vertical space than most dock heights
        # comfortably offer -- nested plain QWidget/QVBoxLayouts propagate a
        # child's full sizeHint up as their own *minimum* size, so without
        # this, that requirement would climb all the way to the dock
        # widget itself, capping how small it can ever be dragged (Finding:
        # "can't really resize the widget's vertical size") and pushing the
        # progress bar below the visible viewport on a shorter laptop
        # screen with no way to bring it back. A QScrollArea breaks that
        # chain -- it reports a small minimum size regardless of its
        # content and scrolls internally instead, so only the tabs scroll
        # when space is tight; the progress label/bar sit outside it (after
        # it in `bottom_layout`) so they always get their own space rather
        # than competing with the tabs for room.
        params_scroll = QScrollArea()
        params_scroll.setWidgetResizable(True)
        params_scroll.setFrameShape(QFrame.Shape.NoFrame)
        params_scroll.setWidget(self.params_panel)

        # The list and the params/progress area share a drag-resizable
        # divider instead of a plain stacked QVBoxLayout -- the list already
        # scrolls internally when it overflows its own height
        # (_ExperimentListView is a plain QListWidget), so giving it less
        # room costs nothing but visible rows. A fixed split would just
        # trade one hidden thing for another depending on the dock's
        # height; a splitter lets it be tuned per-session instead, and the
        # bottom pane is pinned non-collapsible so the progress bar can
        # never be dragged out of view entirely.
        bottom = QWidget()
        bottom_layout = QVBoxLayout(bottom)
        bottom_layout.setContentsMargins(0, 0, 0, 0)
        bottom_layout.addWidget(self.bundle_row)
        bottom_layout.addWidget(params_scroll, 1)
        bottom_layout.addWidget(self.progress_label)
        bottom_layout.addWidget(self.progress_bar)
        self.batch_cancel_button = QPushButton("Cancel batch")
        self.batch_cancel_button.setVisible(False)
        self.batch_cancel_button.clicked.connect(self._cancel_active_run)
        bottom_layout.addWidget(self.batch_cancel_button)

        splitter = QSplitter(Qt.Orientation.Vertical)
        splitter.addWidget(self.list_view)
        splitter.addWidget(bottom)
        splitter.setCollapsible(0, True)
        splitter.setCollapsible(1, False)
        splitter.setStretchFactor(0, 1)
        splitter.setStretchFactor(1, 0)
        splitter.setSizes([220, 360])

        layout = QVBoxLayout()
        layout.addWidget(header)
        layout.addLayout(button_row)
        layout.addWidget(splitter)
        self.setLayout(layout)

    # -- Pool the folder's saved analyses --

    def _open_pool_dialog(self) -> None:
        from napari_gemscape2.bundle_check import orphans as bundle_orphans
        from napari_gemscape2.widgets.pool_dialog import PoolDialog, pool_rows

        items = list(self.list_view.items())
        if not items:
            QMessageBox.information(self, "Pool analyses", "Open a folder of movies first.")
            return
        results_root = items[0].entry.result_dir.parent
        movies = [(i.entry.image_path, i.entry.result_dir, i.entry.bundles()) for i in items]
        # Bundles of movies no longer in the folder (renamed since): shown apart, never pooled.
        known = {i.entry.result_dir.name for i in items}
        orphans = [b for b in bundle_orphans(results_root) if b.name not in known] if results_root.is_dir() else []
        rows = pool_rows(movies, results_root, orphans)
        if not any(row.analyzed for row in rows):
            QMessageBox.information(
                self, "Pool analyses",
                "No bundle in this folder has a saved analysis yet: \"Save analysis\" in the Diffusion widget "
                "writes one.",
            )
            return
        # Open on the region on screen, if it is one.
        current = self.list_view.currentItem()
        region = next((name for name, folder in (current.entry.bundles() if current is not None else [])
                       if folder == self._shown_bundle and folder.parent != results_root), None)
        if self._pool_dialog is not None:
            self._pool_dialog.close()
        self._pool_dialog = PoolDialog(rows, results_root, region=region, parent=self)
        self._pool_dialog.show()

    # -- Check the folder's results bundles --

    def _open_check_dialog(self) -> None:
        from napari_gemscape2.widgets.check_dialog import CheckDialog

        items = list(self.list_view.items())
        if not items:
            QMessageBox.information(self, "Check results", "Open a folder of movies first.")
            return
        results_root = items[0].entry.result_dir.parent
        if not results_root.is_dir():
            QMessageBox.information(self, "Check results", "Nothing has been saved in this folder yet.")
            return
        # Open on the region on screen, if it is one (its results folder's name).
        shown = self._shown_bundle
        region = None
        if shown is not None and shown.parent != results_root and shown.parent.parent == results_root:
            region = shown.parent.name
        if self._check_dialog is not None:
            self._check_dialog.close()
        self._check_dialog = CheckDialog(results_root, region=region, parent=self)
        self._check_dialog.show()

    # -- Batch from the current row's saved bundle --

    def _open_batch_dialog(self) -> None:
        item = self.list_view.currentItem()
        if self._worker is not None:
            self.progress_label.setText("a run is in progress -- wait for it to finish")
            return
        template = self._current_bundle(item)
        if template is None:
            QMessageBox.information(
                self,
                "Batch from this movie",
                "Select a movie with saved results first: its saved settings are what the "
                "batch runs on the others.",
            )
            return
        # The rows left earlier saved theirs on the way out; this one may
        # still have an edit waiting on `_mask_save`.
        self._autosave_regions(item)
        # The template's own movie is listed with the others: "Redo all" re-runs it too (its settings are
        # read before anything is written, see `widgets/batch_dialog.py`).
        entries = [
            (other.entry.image_path, other.entry.result_dir, other.entry.status is Status.SKIP)
            for other in self.list_view.items()
        ]
        try:
            dialog = BatchDialog(template, self.list_view.results_root, entries, parent=self)
        except Exception as exc:
            QMessageBox.warning(self, "Batch from this movie", f"Can't read {template.name}: {exc}")
            return
        if dialog.exec() != BatchDialog.DialogCode.Accepted:
            return
        self._start_batch(dialog.plan())

    def _open_update_dialog(self) -> None:
        """"Update all…": every movie and painted region of the open folder (or the whole project) brought up
        to date with the project's settings (`update`), run as a batch."""
        from napari_gemscape2.widgets.update_dialog import UpdateDialog, ensure_project, survey

        if self._worker is not None:
            self.progress_label.setText("a run is in progress -- wait for it to finish")
            return
        folder = self.list_view.folder_path
        if folder is None:
            QMessageBox.information(self, "Update all", "Open a folder of movies first.")
            return
        item = self.list_view.currentItem()
        # Masks being painted count: the current row's edits are saved first, as on leaving it.
        self._autosave_regions(item)
        settings = ensure_project(self, folder, self._current_bundle(item) if item is not None else None)
        if settings is None:
            return
        plan = survey(self, settings, folder)
        if plan is None:
            return
        dialog = UpdateDialog(settings, folder, plan, parent=self)
        if dialog.exec() != UpdateDialog.DialogCode.Accepted or not dialog.plan.to_run:
            return
        self._start_batch(BatchPlan(
            template=None, results_root=self.list_view.results_root, jobs=[i.job for i in dialog.plan.to_run],
            detect_track=True, diffusion=True, write_config=False, skip_current=True, project=settings,
            title="Update all",
        ))

    def _start_batch(self, plan: BatchPlan) -> None:
        if not plan.jobs:
            return
        self._batch_log = []
        # One results folder per region of a template analyzed within
        # regions (`batch.region_results_root`), else the usual one; each
        # gets its own config, so `gemscape2` re-runs (and pools) it alone.
        by_root: dict[tuple[Path, Optional[str]], list] = {}
        for job in plan.jobs:
            by_root.setdefault((job.result_dir.parent, job.region), []).append(job)
        for (root, region), jobs in by_root.items():
            if region:
                self._batch_log.append(f"results within {region!r}: {root}")
            if not plan.write_config:
                continue
            try:
                root.mkdir(parents=True, exist_ok=True)
                config_path = batch_config_path(root, plan.template)
                write_batch_config(
                    config_path,
                    results_root=root,
                    template=plan.template,
                    inputs=[(job.image_path, job.result_dir.name) for job in jobs],
                    diffusion=plan.diffusion,
                    region_classes=[region] if region else None,
                    mask_root=plan.results_root if region else None,
                )
                self._batch_log.append(f"config: {config_path}")
            except Exception as exc:
                self._batch_log.append(f"! config not written: {exc}")

        self._batch_plan = plan
        self._cancel_event = threading.Event()
        emitter = BatchEmitter(self)
        emitter.job_started.connect(self._on_batch_job_started)
        emitter.progress.connect(self._on_batch_progress)
        emitter.bundle_written.connect(self._on_batch_bundle_written)
        emitter.job_finished.connect(self._on_batch_job_finished)
        worker = run_batch_worker(plan, self._cancel_event, emitter)
        # Kept alive until the worker is done with it.
        worker.finished.connect(emitter.deleteLater)
        self._set_batch_running(True)
        self._start_step_worker(worker, self._on_batch_done, on_error=self._on_batch_error)

    def _set_batch_running(self, running: bool) -> None:
        # The list and the params stay put while movies are being written:
        # showing a row mid-write, or starting a step run, would race it.
        self.list_view.setEnabled(not running)
        self.open_button.setEnabled(not running)
        self.batch_button.setEnabled(not running)
        self.update_button.setEnabled(not running)
        self.params_panel.setEnabled(not running)
        self.batch_cancel_button.setVisible(running)
        self.batch_cancel_button.setEnabled(running)

    def _batch_job_prefix(self, index: int) -> str:
        return f"[{index + 1}/{len(self._batch_plan.jobs)}]"

    def _on_batch_job_started(self, index: int, name: str) -> None:
        self._batch_current = f"{self._batch_job_prefix(index)} {name}"
        self.progress_bar.setRange(0, 0)
        self.progress_label.setText(self._batch_current)

    def _on_batch_progress(self, done: int, total: int, stage: str) -> None:
        if not total:
            self.progress_bar.setRange(0, 0)
        self._on_progress(done, total, stage)
        self.progress_label.setText(f"{self._batch_current}\n{self.progress_label.text()}")

    def _batch_item(self, index: int) -> Optional[ExperimentItem]:
        """The row of the job's movie. A run within a region writes to the
        region's results folder; the row is the one whose mask it read."""
        job = self._batch_plan.jobs[index]
        row_dir = job.mask_dir or job.result_dir
        for item in self.list_view.items():
            if item.entry.result_dir == row_dir:
                return item
        return None

    def _on_batch_bundle_written(self, index: int, n_tracks: int) -> None:
        item = self._batch_item(index)
        if item is not None:
            if self._batch_plan.jobs[index].region is None:
                item.set_status(Status.COMPLETE, n_tracks=n_tracks)
            # A run within a region leaves the row's own bundle alone: its
            # dot follows the regions analyzed so far (`region_results`).
            item.entry.refresh_mask_state()
            self.list_view.viewport().update()

    def _on_batch_job_finished(self, index: int, ok: bool, message: str) -> None:
        name = self._batch_plan.jobs[index].label
        mark = "✓" if ok else "✗"
        self._batch_log.append(f"{mark} {name}: {message}")

    def _on_batch_done(self, completed: bool) -> None:
        plan = self._batch_plan
        n_ok = sum(line.startswith("✓") for line in self._batch_log)
        n_failed = sum(line.startswith("✗") for line in self._batch_log)
        self._end_batch()
        # A movie run within several regions is several runs.
        what = "movies" if len({job.image_path for job in plan.jobs}) == len(plan.jobs) else "runs"
        headline = (
            f"{plan.title} finished: {n_ok} of {len(plan.jobs)} {what} done"
            if completed
            else f"{plan.title} cancelled: {n_ok} of {len(plan.jobs)} {what} done"
        )
        if n_failed:
            headline += f", {n_failed} failed"
        self.progress_label.setText(headline)
        box = QMessageBox(self)
        box.setIcon(QMessageBox.Icon.Warning if n_failed else QMessageBox.Icon.Information)
        box.setWindowTitle(plan.title)
        box.setText(headline)
        box.setDetailedText("\n".join(self._batch_log))
        box.exec()
        # The bundle on screen was one of those rewritten: show what is on disk now.
        current, shown = self.list_view.currentItem(), self._shown_bundle
        if current is not None and shown is not None and any(job.result_dir == shown for job in plan.jobs):
            self._show_bundle(current, shown, "reloaded — the batch rewrote this bundle")

    def _on_batch_error(self, exc: Exception) -> None:
        self._end_batch()
        self.progress_label.setText(f"batch error: {exc}")

    def _end_batch(self) -> None:
        self._finish_step_worker()
        self._set_batch_running(False)
        self._sync_bundle_picker()
        self._batch_plan = None

    def _open_folder_dialog(self) -> None:
        folder = QFileDialog.getExistingDirectory(self, "Select folder of timelapses")
        if folder:
            self.list_view.load_folder(Path(folder))

    def dragEnterEvent(self, event) -> None:
        if event.mimeData().hasUrls():
            event.accept()
        else:
            event.ignore()

    def dropEvent(self, event) -> None:
        folder = _dropped_folder(event)
        if folder is not None:
            self.list_view.load_folder(folder)

    def _on_selection_changed(self, current: Optional[ExperimentItem], _previous) -> None:
        if current is None or self._reverting_selection:
            return
        if self._worker is not None and self._session_item is not None and current is not self._session_item:
            # A detect/track worker is still running against
            # `self._session_item` -- switching away would otherwise wipe
            # its viewer layers and orphan the worker's eventual result
            # (see `self._worker`'s comment). Snap the selection back
            # rather than let that happen.
            self._reverting_selection = True
            self.list_view.setCurrentItem(self._session_item)
            self._reverting_selection = False
            self.progress_label.setText(
                f"a run is in progress for {self._session_item.entry.image_path.name} "
                "-- finishing before switching items"
            )
            return
        if self._session_item is not None and current is not self._session_item:
            if not self._confirm_leave_session():
                self._reverting_selection = True
                self.list_view.setCurrentItem(self._session_item)
                self._reverting_selection = False
                return
        self._autosave_regions(_previous)
        self._drop_session()
        self._reset_panels()
        self.params_panel.set_next_movie_enabled(self.list_view.row(current) < self.list_view.count() - 1)
        self.list_view.viewport().update()

        # Blank the viewer now rather than when the load lands: until then
        # the previous row's layers would sit there looking like this one's.
        self.viewer.layers.clear()
        self._request_item_load(current)

    def _reset_panels(self) -> None:
        """Clear what the params tabs say about the session just dropped,
        ahead of a row (or another of its bundles) being loaded."""
        self.params_panel.set_detect_status("")
        self.params_panel.set_track_status("")
        self.params_panel.set_save_status("")
        self.params_panel.set_save_enabled(False)
        self.params_panel.set_detect_save_status("")
        self.params_panel.set_detect_save_enabled(False)
        # The histogram ranges belong to a table that's about to be
        # unloaded -- carrying them onto the next image would apply cuts
        # chosen against a different population, which is exactly the
        # mistake the histograms exist to prevent.
        self.params_panel.clear_filters()
        self.params_panel.set_point_filter_source(None)
        self.params_panel.set_track_filter_source(None)
        # Blanked rather than left showing the row being left -- the load
        # that will fill it in is debounced, and a stale pixel size on
        # screen is worse than none.
        self.params_panel.set_image_metadata(None)
        self.params_panel.set_stack_shape(None)
        # A new movie starts at the beginning. `_adopt_bundle_session`
        # leafs on from here when the row already has a saved bundle.
        self.params_panel.show_tab("Detect", "Detect")
        # Its path, if it has one, comes back with the load (`_restore_path`).
        self._clear_path_state()

    # -- Which of the row's bundles is on screen --

    def _current_bundle(self, item: Optional[ExperimentItem]) -> Optional[Path]:
        """The saved bundle `item` stands for right now: the one on
        screen when it is the row shown, else the one it would show
        first. None for a movie with no results."""
        if item is None:
            return None
        folders = [folder for _name, folder in item.entry.bundles()]
        if item is self.list_view.currentItem() and self._shown_bundle in folders:
            return self._shown_bundle
        return folders[0] if folders else None

    def _sync_bundle_picker(self) -> None:
        """List the current row's bundles in the picker, with the one on
        screen picked. Hidden for a movie with none in a region's folder,
        which has at most the one bundle."""
        item = self.list_view.currentItem()
        bundles = item.entry.bundles() if item is not None else []
        picker = self.bundle_picker
        picker.blockSignals(True)
        picker.clear()
        for name, folder in bundles:
            picker.addItem(name, folder)
            picker.setItemData(picker.count() - 1, str(folder), Qt.ItemDataRole.ToolTipRole)
        folders = [folder for _name, folder in bundles]
        picker.setCurrentIndex(folders.index(self._shown_bundle) if self._shown_bundle in folders else -1)
        picker.blockSignals(False)
        in_region_folder = item is not None and any(r.analyzed for r in item.entry.region_results)
        self.bundle_row.setVisible(in_region_folder)
        self.region_bundles_changed.emit()

    # -- the region bundles, for the diffusion widget (`viewer.set_region_bundle_provider`) --

    def region_bundles(self) -> list[tuple[str, Path]]:
        """The current row's saved bundles, `(name, folder)`: one per region analyzed, plus the row's own."""
        item = self.list_view.currentItem()
        return item.entry.bundles() if item is not None else []

    def show_region_bundle(self, folder) -> bool:
        """Put `folder`, one of `region_bundles`, on screen as "Results shown" would (asking first if the
        session has unsaved results). False when it is not one of them, a run is going, or the user
        stayed."""
        item = self.list_view.currentItem()
        folder = Path(folder)
        if item is None or folder not in [f for _name, f in item.entry.bundles()]:
            return False
        if folder == self._shown_bundle and folder == self._session_bundle_dir():
            return True  # already on screen
        if self._worker is not None:
            self.progress_label.setText("a run is in progress -- wait for it to finish")
            return False
        if not self._confirm_leave_session():
            return False
        self._show_bundle(item, folder)
        self._sync_bundle_picker()
        return True

    def _on_bundle_picked(self, index: int) -> None:
        item = self.list_view.currentItem()
        folder = self.bundle_picker.itemData(index)
        if item is None or folder is None or folder == self._shown_bundle:
            return
        if self._worker is not None:
            self.progress_label.setText("a run is in progress -- wait for it to finish")
        elif self._confirm_leave_session():
            self._show_bundle(item, folder)
            return
        # Staying where it is.
        self._sync_bundle_picker()

    def _show_bundle(self, item: ExperimentItem, bundle_dir: Path, note: Optional[str] = None) -> None:
        """Show `bundle_dir`, one of the bundles of `item` (the current
        row), in place of what is on screen. `note` goes on the save
        status once it is up. The image stays up meanwhile, so its
        contrast carries over (`viewer.show_image`)."""
        self._autosave_regions(item)
        self._drop_session()
        self._reset_panels()
        self._request_item_load(item, bundle_dir)
        self._load_note = note

    def _open_next_item(self) -> None:
        """"Next movie": select the row after the current one. The
        selection change does the rest, including the unsaved-results
        prompt, so a refusal there leaves this row where it was."""
        row = self.list_view.currentRow() + 1
        if 0 < row < self.list_view.count():
            self.list_view.setCurrentRow(row)

    def _drop_session(self) -> None:
        """Forget the in-memory session and everything derived from it."""
        if self._session_item is not None:
            self._session_item.entry.has_unsaved_session = False
        self._session = None
        self._session_item = None
        self._track_cache = None
        self._points_layer = None
        self._tracks_layer = None
        self._points_redraw.stop()
        self._tracks_redraw.stop()
        self._scale_change.stop()

    def _confirm_leave_session(self) -> bool:
        """Whether it is fine to drop the current session: True straight
        away if nothing in it is unsaved, otherwise the user's answer to a
        Save / Discard / Stay prompt. Leaving used to discard silently --
        one arrow-key press in the list was enough to lose a finished
        detect-and-link."""
        item, session = self._session_item, self._session
        if item is None or session is None or not item.entry.has_unsaved_session:
            return True
        # Tracks, if any, always take Save down the full points+tracks path
        # (`_save_result`); with points alone (tracking hasn't run, or has
        # but wasn't kept), Save writes just the detections
        # (`_save_detection_result`) -- either way there is something to
        # save as soon as detect has run, which `has_unsaved_session` above
        # already implies.
        has_tracks = session.tracks_df is not None and session.tracks_df.height > 0
        savable = has_tracks or session.points_df is not None
        box = QMessageBox(self)
        box.setIcon(QMessageBox.Icon.Warning)
        box.setWindowTitle("Unsaved results")
        box.setText(f"{item.entry.image_path.name} has results that haven't been saved.")
        box.setInformativeText(
            "Save writes its results bundle first; Discard drops them."
            if savable
            else "Nothing has been detected yet, so there is nothing to save — leaving drops it."
        )
        save = box.addButton("Save", QMessageBox.ButtonRole.AcceptRole) if savable else None
        discard = box.addButton("Discard", QMessageBox.ButtonRole.DestructiveRole)
        stay = box.addButton("Stay", QMessageBox.ButtonRole.RejectRole)
        box.setDefaultButton(stay)
        box.setEscapeButton(stay)
        box.exec()
        clicked = box.clickedButton()
        if clicked is discard:
            return True
        if save is not None and clicked is save:
            return self._save_result(item) if has_tracks else self._save_detection_result(item)
        return False

    def _confirm_reload(self) -> bool:
        """`_ExperimentListView.confirm_reload`: a reload replaces every
        row, so it leaves the session's row just as a selection change
        does."""
        if not self._confirm_leave_session():
            return False
        self._autosave_regions(self.list_view.currentItem())
        self._drop_session()
        self._loaded = None
        return True

    def _autosave_regions(self, item: Optional[ExperimentItem]) -> None:
        """Save the mask painted on `item` to its result dir as the movie's
        mask (`results.save_mask`), so masks can be painted across a folder
        and batched afterwards (`batch.detect_track_bundle` reads them).
        Runs a second after each edit (`_mask_save`), on leaving the row and
        on opening the batch. Results already saved keep the mask they were
        made with; if this one differs, the row is marked out of date. In 1D
        the spline is not traced again here -- that waits for "Fit" (or
        Detect), so painting is not held up -- it is marked out of date.

        Left as it is on disk when "restrict to regions" is off or there's
        no regions layer; saved as empty when every region was erased."""
        self._mask_save.stop()
        if item is None or self._loaded is None or self._loaded[0] is not item:
            return
        entry = item.entry
        panel = self.params_panel.regions_panel
        layer = self._regions_layer
        if not panel.get_use_mask():
            return
        if layer is None or not any(layer is other for other in self.viewer.layers):
            return
        labels = np.asarray(layer.data)
        if labels.shape != self._loaded[1].image.shape[-2:]:
            return
        regions = panel.regions()
        try:
            save_mask(entry.result_dir, labels.astype(np.uint16), regions)
            entry.refresh_mask_state()
        except Exception as exc:
            self.progress_label.setText(f"could not save the mask of {entry.image_path.name}: {exc}")
            return
        self.list_view.viewport().update()
        if panel.get_use_1d():
            self._mark_path_stale("the regions changed")

    # -- Showing a row (off the GUI thread) --

    def _request_item_load(self, item: ExperimentItem, bundle_dir: Optional[Path] = None) -> None:
        """Show `item`'s bundle, or its raw image if it has none, once the
        row has been sat on briefly (`_load_timer`). `bundle_dir` asks for
        one of its bundles in particular (`ExperimentEntry.bundles`);
        without it, the first."""
        self._load_generation += 1
        self._pending_load_item = item
        self._pending_bundle = bundle_dir
        self._load_note = None
        self._loaded = None
        self._shown_bundle = None
        self._sync_bundle_picker()
        self._load_timer.start()

    def _start_item_load(self) -> None:
        item = self._pending_load_item
        if item is None or self.list_view.currentItem() is not item:
            return
        generation = self._load_generation
        entry = item.entry
        self._loading_text = f"loading {entry.image_path.name}…"
        self.progress_label.setText(self._loading_text)
        folders = [folder for _name, folder in entry.bundles()]
        bundle_dir = self._pending_bundle if self._pending_bundle in folders else (folders[0] if folders else None)
        worker = _load_item_worker(entry.image_path, bundle_dir, entry.result_dir)
        worker.returned.connect(
            lambda loaded, item=item, g=generation: self._on_item_loaded(item, g, loaded)
        )
        worker.errored.connect(
            lambda exc, item=item, g=generation: self._on_item_load_error(item, g, exc)
        )
        worker.start()

    def _load_is_current(self, item: ExperimentItem, generation: int) -> bool:
        return generation == self._load_generation and self.list_view.currentItem() is item

    def _clear_loading_text(self) -> None:
        # Only our own message: a step run shares this label.
        if self.progress_label.text() == self._loading_text:
            self.progress_label.setText("")

    def _on_item_loaded(self, item: ExperimentItem, generation: int, loaded) -> None:
        if not self._load_is_current(item, generation):
            return
        self._clear_loading_text()
        saved_mask = (None, None)
        if not isinstance(loaded, ResultDisplay):
            loaded, saved_mask = loaded
        image = loaded.image if isinstance(loaded, ResultDisplay) else loaded
        self._loaded = (item, image)
        self._shown_bundle = loaded.bundle_dir if isinstance(loaded, ResultDisplay) else None
        self._sync_bundle_picker()
        self.params_panel.set_stack_shape(image.image.shape)
        # What the file says about itself, shown on selection rather than
        # only discovered when a run fails on it -- see
        # `PipelineParamsWidget.set_image_metadata`.
        self.params_panel.set_image_metadata(image.metadata)
        if isinstance(loaded, ResultDisplay):
            show_result(self.viewer, loaded)
            self._restore_filters_from_bundle(loaded)
            self._adopt_bundle_session(item, loaded)
            if self._load_note:
                self.params_panel.set_save_status(self._load_note, level="ok")
        else:
            show_image(self.viewer, loaded)
            labels, regions = saved_mask
            if labels is not None:
                # Painted before the movie was analyzed; picked, so the
                # next run here is restricted to it as a batch run would be.
                add_regions_layer(self.viewer, labels, regions)
                self._pick_regions_layer(REGIONS_LAYER_NAME)
        self._restore_path(item)

    def _adopt_bundle_session(self, item: ExperimentItem, loaded: ResultDisplay) -> None:
        """Make a saved bundle on screen a live session, not just a
        picture of one: its detections become `session.points_df`, so
        Track links them straight away, and its tracks (if any) can be
        re-filtered and re-saved -- without re-running detect, which is
        what the Track button used to demand of a reopened bundle.

        Runs after `_restore_filters_from_bundle`, whose filter updates
        would otherwise read as edits to this session. The layers
        `show_result` just added are adopted as the session's own, so
        filter drags redraw them in place instead of adding a second copy,
        and the bundle's saved regions become the picked layer again."""
        image = loaded.image
        try:
            session = session_from_bundle(
                image.path,
                (image.image, image.metadata),
                loaded.points_df,
                loaded.tracks_df,
                loaded.manifest,
                loaded.labels,
                loaded.regions,
            )
        except Exception as exc:
            self.params_panel.set_detect_status(f"could not resume the saved bundle: {exc}", level="error")
            return
        # A 1D bundle: the spline its tracks were projected onto (they carry
        # the path columns, from tracks_1d.parquet).
        session.path_network = path1d.bundle_network(loaded.bundle_dir)
        session.path_record = (loaded.manifest.get("params") or {}).get("path_1d")
        self._session = session
        self._session_item = item
        item.entry.has_unsaved_session = False
        self._track_cache = None
        for attr, name in (("_points_layer", "points"), ("_tracks_layer", "tracks")):
            layer = self.viewer.layers[name] if name in self.viewer.layers else None
            setattr(self, attr, layer)
        if loaded.mask_labels is not None:
            self._pick_regions_layer(REGIONS_LAYER_NAME)

        n_points = session.points_df.height
        if item.entry.bundle_is_stale(loaded.bundle_dir):
            self.params_panel.set_detect_status(
                f"{n_points} points from the saved bundle, made with an earlier mask"
                " — Detect again to apply the mask as it is now",
                level="error",
            )
        else:
            self.params_panel.set_detect_status(
                f"{n_points} points from the saved bundle — Track links them as they are"
                + self._region_count_text(session),
                level="ok" if n_points else "error",
            )
        self.params_panel.set_detect_save_enabled(False)
        self._update_points_layer()
        # Open where this movie's work left off: its tracks' filters, or
        # its detections' when it was never linked.
        self.params_panel.show_tab(*(("Track", "Filter") if session.tracks_df is not None else ("Detect", "Filter")))
        if session.tracks_df is not None:
            self.params_panel.set_save_enabled(True)
            n_tracks = session.tracks_df["track_id"].n_unique()
            self.params_panel.set_track_status(
                f"{n_tracks} tracks from the saved bundle" + self._region_track_text(session)
            )
        else:
            self.params_panel.set_track_status("not linked yet — press Track to link the saved points")

    def _on_item_load_error(self, item: ExperimentItem, generation: int, exc: Exception) -> None:
        if not self._load_is_current(item, generation):
            return
        self.progress_label.setText(f"could not load {item.entry.image_path.name}: {exc}")

    def _cancel_active_run(self) -> None:
        """Requests cancellation of the running Detect step -- cooperative
        only, see `PipelineCancelled`'s docstring for how promptly this
        actually takes effect per stage."""
        if self._cancel_event is not None:
            self._cancel_event.set()

    def _on_progress(self, done: int, total: int, stage: str) -> None:
        if total:
            # Drive the bar's range/value with the real counts rather than
            # a pre-computed percentage -- lets progress_bar's "%v / %m"
            # format (set in __init__) show e.g. "137 / 500", the only
            # concrete sense of how much is left on a long detect run that
            # can't be sped up.
            if self.progress_bar.maximum() != total:
                self.progress_bar.setRange(0, total)
            self.progress_bar.setValue(done)
            self.progress_label.setText(f"{stage} -- {done}/{total}")
        else:
            self.progress_label.setText(stage)

    # -- Stepwise Detect / Track (current selection only) --

    def _ensure_session(self, item: ExperimentItem) -> PipelineSession:
        """The session for `item`, loading its image fresh if `item` isn't
        already the one `self._session` was built for (selection changes
        already reset `self._session` to None, but this also covers the
        first click for a freshly-selected item)."""
        if self._session is not None and self._session_item is item:
            return self._session
        # Starting work on the row outranks a load of it still in flight:
        # that load would clear the viewer out from under this session.
        self._load_generation += 1
        self._load_timer.stop()
        self._clear_loading_text()
        loaded = self._loaded[1] if self._loaded is not None and self._loaded[0] is item else None
        session = load_session(
            item.entry.image_path,
            pixel_size_um=self.params_panel.get_pixel_size_um(),
            dt_s=self.params_panel.get_dt_s(),
            exposure_s=self.params_panel.get_exposure_s(),
            stack=(loaded.image, loaded.metadata) if loaded is not None else None,
        )
        if loaded is None:
            # The row's load never landed, so its image isn't on screen.
            # Added under whatever is there (regions painted meanwhile, say)
            # rather than clearing it away.
            layer = add_image_layer(self.viewer, session.image, item.entry.image_path.stem)
            self.viewer.layers.move(self.viewer.layers.index(layer), 0)
            # The row is loaded now, by this session: without it, nothing
            # painted or renamed on it was ever saved (`_autosave_regions`
            # only saves the row that is loaded).
            self._loaded = (
                item,
                ImageDisplay(item.entry.image_path, session.image, session.metadata, tuple(layer.contrast_limits)),
            )
        self._session = session
        self._session_item = item
        # The session is what the stages actually run with, so the banner
        # follows it: for a row whose bundle was on screen a moment ago,
        # that swaps the manifest's recorded numbers back to the file's.
        self.params_panel.set_image_metadata(session.metadata)
        return session

    # -- Diffusion along a path ("restrict to 1D") --

    def _clear_path_state(self) -> None:
        """Forget the row's path: its image, threshold, spline and their layers
        (the viewer is cleared separately), and set the 1D row back."""
        self._path_generation += 1
        self._path_worker = None
        self._path_image = None
        self._path_enhancement = None
        self._path_network = None
        self._path_settings_change.stop()
        for layer in (self._path_layer, self._splines_layer):
            layer = self._live(layer)
            if layer is not None:
                self.viewer.layers.remove(layer)
        self._path_layer = self._splines_layer = None
        panel = self.params_panel.regions_panel
        panel.set_use_1d(False)
        panel.set_path_image(None)
        panel.set_path_status("")

    def _restore_path(self, item: ExperimentItem) -> None:
        """Put a row's path back as it was left (`path.json`, in the movie's
        mask folder): "restrict to 1D" on, its settings, and its path image
        traced again in the background."""
        record = path1d.load_movie_path(item.entry.result_dir)
        if record is None or not record["enabled"]:
            return
        panel = self.params_panel.regions_panel
        panel.set_path_settings(record["settings"])
        panel.set_use_1d(True)
        image = record["path_image"]
        if image is None or not image.exists():
            panel.set_path_image(None)
            panel.set_path_status(
                f"its path image ({image.name if image else 'none'}) is not there: choose it again", level="error"
            )
            return
        self._start_path(item, image)

    def _ask_path_image(self, item: ExperimentItem) -> Optional[Path]:
        """The path image, picked in a file dialog that opens in the movie's
        folder with the movie's `*red*` namesake (or the one chosen before)
        selected."""
        entry = item.entry
        guess = path1d.movie_path_image(entry.result_dir, entry.image_path)
        start = str(guess) if guess is not None else str(entry.image_path.parent)
        name, _filter = QFileDialog.getOpenFileName(
            self,
            f"Path image for {entry.image_path.name}",
            start,
            "Images (*.nd2 *.tif *.tiff *.ims);;All files (*)",
        )
        return Path(name) if name else None

    def _on_1d_toggled(self, enabled: bool) -> None:
        """"restrict to 1D" switched by the user. On: the row's path image
        (asked for, if it has none yet) is traced and a regions layer is made
        ready to paint over the dendrite; tracks already linked are projected
        once the spline is there. Off: the row is 2D again -- its tracks lose
        their path columns, and `path.json` remembers the image for next time."""
        item = self.list_view.currentItem()
        panel = self.params_panel.regions_panel
        if item is None:
            panel.set_use_1d(False)
            return
        entry = item.entry
        if not enabled:
            record = path1d.load_movie_path(entry.result_dir)
            if record is not None:
                path1d.save_movie_path(entry.result_dir, record["path_image"], panel.path_settings(), enabled=False)
            image = self._path_image
            self._clear_path_state()
            self._project_session(None)
            return
        record = path1d.load_movie_path(entry.result_dir)
        if record is not None:
            panel.set_path_settings(record["settings"])
        image = record["path_image"] if record is not None else None
        if image is None or not image.exists():
            image = self._ask_path_image(item)
        if image is None:
            panel.set_use_1d(False)
            panel.set_path_status("no path image chosen: 1D is off", level="caution")
            return
        self._start_path(item, image)
        self._ensure_dendrite_layer()

    def _ensure_dendrite_layer(self) -> None:
        """A regions layer to paint the dendrite on, made if there is none and
        named "dendrite", so what is painted on it is named so too (and its
        results go to `results/dendrite/`) until renamed in the table."""
        if self._regions_layer is not None:
            return
        self._on_new_regions_layer_requested()
        layer = self._regions_layer
        if layer is not None and "dendrite" not in {other.name for other in self.viewer.layers}:
            layer.name = "dendrite"

    def _choose_path_image(self) -> None:
        item = self.list_view.currentItem()
        if item is None:
            return
        image = self._ask_path_image(item)
        if image is None:
            return
        self.params_panel.regions_panel.set_use_1d(True)
        self._start_path(item, image)
        self._ensure_dendrite_layer()

    def _start_path(self, item: ExperimentItem, image_path: Path) -> None:
        """Record `image_path` as the row's path image and threshold it in the
        background (`_path_enhance_worker`); the spline is traced when that lands."""
        panel = self.params_panel.regions_panel
        settings = panel.path_settings()
        try:
            path1d.save_movie_path(item.entry.result_dir, image_path, settings, enabled=True)
        except Exception as exc:
            panel.set_path_status(f"could not save the path choice: {exc}", level="error")
        self._path_image = Path(image_path)
        panel.set_path_image(self._path_image)
        panel.set_path_status(f"thresholding the dendrite on {self._path_image.name}…")
        self._path_generation += 1
        generation = self._path_generation
        worker = _path_enhance_worker(self._path_image, settings)
        worker.returned.connect(
            lambda enhancement, item=item, g=generation: self._on_path_enhanced(item, g, enhancement)
        )
        worker.errored.connect(lambda exc, item=item, g=generation: self._on_path_error(item, g, exc))
        self._path_worker = worker
        worker.start()

    def _path_is_current(self, item: ExperimentItem, generation: int) -> bool:
        return generation == self._path_generation and self.list_view.currentItem() is item

    def _on_path_error(self, item: ExperimentItem, generation: int, exc: Exception) -> None:
        if not self._path_is_current(item, generation):
            return
        self._path_worker = None
        self.params_panel.regions_panel.set_path_status(f"could not read the path image: {exc}", level="error")

    def _on_path_enhanced(self, item: ExperimentItem, generation: int, enhancement) -> None:
        if not self._path_is_current(item, generation):
            return
        self._path_worker = None
        panel = self.params_panel.regions_panel
        shape = self._loaded[1].image.shape[-2:] if self._loaded is not None and self._loaded[0] is item else None
        if shape is not None and tuple(enhancement.binary.shape) != tuple(shape):
            panel.set_path_status(
                f"the path image is {enhancement.binary.shape}, but a movie frame is {tuple(shape)}", level="error"
            )
            return
        self._path_enhancement = enhancement
        self._show_path_layer(enhancement.image)
        self._refit_path(item)

    def _show_path_layer(self, image: np.ndarray) -> None:
        """The path image as a red layer just above the movie, under the regions."""
        name = f"path: {self._path_image.name}" if self._path_image is not None else "path"
        layer = self._live(self._path_layer)
        lo, hi = (float(v) for v in np.percentile(image, [1.0, 99.8]))
        if layer is None:
            active = self.viewer.layers.selection.active
            layer = self.viewer.add_image(
                image, name=name, colormap="red", blending="additive", opacity=0.8,
                contrast_limits=(lo, hi if hi > lo else lo + 1),
            )
            self.viewer.layers.move(self.viewer.layers.index(layer), 1 if len(self.viewer.layers) > 1 else 0)
            if active is not None and any(active is other for other in self.viewer.layers):
                self.viewer.layers.selection.active = active
            self._path_layer = layer
        else:
            layer.data = image
            layer.name = name
            layer.contrast_limits = (lo, hi if hi > lo else lo + 1)

    def _show_splines(self, network: Optional[path1d.PathNetwork]) -> None:
        """The traced spline as a "splines" Shapes layer, cyan, with its
        bridged gaps over it in orange -- updated in place so painting on the
        regions layer goes on undisturbed."""
        paths = network.shapes() if network is not None else []
        bridged = network.bridged_shapes() if network is not None else []
        layer = self._live(self._splines_layer)
        if layer is None:
            if not paths:
                return
            active = self.viewer.layers.selection.active
            mode = getattr(active, "mode", None)
            layer = self.viewer.add_shapes(
                paths + bridged, shape_type="path", name="splines", face_color="transparent",
                edge_color=["cyan"] * len(paths) + ["orange"] * len(bridged),
                edge_width=[1.0] * len(paths) + [1.5] * len(bridged),
            )
            self._splines_layer = layer
            if active is not None and any(active is other for other in self.viewer.layers):
                self.viewer.layers.selection.active = active
                if mode is not None:
                    active.mode = mode
            return
        layer.selected_data = set()
        layer.data = []
        if paths:
            layer.add_paths(paths, edge_color="cyan", edge_width=1.0)
        if bridged:
            layer.add_paths(bridged, edge_color="orange", edge_width=1.5)

    def _refit_path(self, item: Optional[ExperimentItem]) -> None:
        """Trace the spline within the regions painted now (`path1d.fit_path_network`
        on the path image's threshold), save it beside the movie's mask
        (`splines.h5`), draw it, and project any tracks already linked onto it."""
        panel = self.params_panel.regions_panel
        if item is None or not panel.get_use_1d() or self._path_enhancement is None:
            return
        if self._loaded is None or self._loaded[0] is not item:
            return
        layer = self._regions_layer
        if layer is None or not any(layer is other for other in self.viewer.layers):
            panel.set_path_status('paint over the dendrite: press "New layer" and paint', level="caution")
            return
        labels = np.asarray(layer.data)
        enhancement = self._path_enhancement
        if labels.shape != enhancement.binary.shape:
            panel.set_path_status(
                f"the regions layer is {labels.shape}, the path image {enhancement.binary.shape}", level="error"
            )
            return
        regions = panel.regions()
        if regions is None or not regions.table:
            self._path_network = None
            self._show_splines(None)
            panel.set_path_status("paint over the dendrite on the regions layer to trace its spline", level="caution")
            return
        settings = panel.path_settings()
        try:
            network = path1d.fit_path_network(enhancement, labels, regions, settings, source=str(self._path_image))
            path1d.save_movie_path(item.entry.result_dir, self._path_image, settings, enabled=True)
            path1d.write_splines(item.entry.result_dir / path1d.SPLINES_FILENAME, network)
        except Exception as exc:
            panel.set_path_status(f"could not trace the spline: {exc}", level="error")
            return
        self._path_network = network
        self._show_splines(network)
        layer = self._live(self._splines_layer)
        if layer is not None:  # shown in full, even if it was hidden or dimmed as out of date
            layer.opacity = 1.0
            layer.visible = True
        px = self.params_panel.get_effective_image_scale()[0]
        length = (
            units.fmt_unit(network.total_length_px * px, units.UM) if px else f"{network.total_length_px:.0f} px"
        )
        fallback = sum(c.from_mask for c in network.components)
        note = f" ({fallback} from the painted pixels: the threshold found nothing there)" if fallback else ""
        if settings.tracer == "skeleton":
            n_bridges, n_junctions = network.n_bridges, len(network.junctions)
            if n_bridges:
                bridged = units.fmt_unit(network.bridged_px * px, units.UM) if px else f"{network.bridged_px:.0f} px"
                note += f" · {n_bridges} gap{'s' if n_bridges != 1 else ''} bridged ({bridged}, orange)"
            if n_junctions:
                note += f" · {n_junctions} junction{'s' if n_junctions != 1 else ''}"
        two_d = sorted(regions.two_d_classes() & set(regions.class_names()))
        if two_d:
            note += f" · in 2D: {', '.join(two_d)}"
        if network.segments:
            panel.set_path_status(
                f"spline: {len(network)} segment{'s' if len(network) != 1 else ''} · {length}{note} · saved",
                level="ok",
            )
        elif regions.all_two_d():
            panel.set_path_status("every region is set to 2D: no spline to trace, the run is a 2D one")
        else:
            panel.set_path_status("no spline could be traced within the painted regions", level="error")
        self._project_session(network)

    def _on_path_settings_changed(self) -> None:
        """A spline setting was edited: the spline is out of date until "Fit"
        (or Detect) traces it again."""
        self._mark_path_stale("a tracer setting changed")

    def _mark_path_stale(self, reason: str) -> None:
        """The drawn spline no longer matches the regions or settings: dim it
        and say so. Tracing takes about a second per region, so it waits for
        "Fit" -- and Detect traces it anyway, on the mask as it is then."""
        panel = self.params_panel.regions_panel
        if not panel.get_use_1d() or self._path_enhancement is None:
            return
        layer = self._live(self._splines_layer)
        if layer is not None:
            layer.opacity = 0.35
        panel.set_path_status(f'{reason}: press "Fit" to trace the spline again (Detect also traces it)',
                              level="caution")

    def _project_session(self, network: Optional[path1d.PathNetwork]) -> None:
        """Bring the session's linked tracks onto `network` (None: off the path,
        back to 2D) -- only when that changes them, so reopening a 1D bundle
        does not mark it unsaved."""
        session = self._session
        if session is None or session.tracks_df is None or session.tracks_df.height == 0:
            if session is not None:
                session.path_network = network
            return
        if network is None or not network.segments:
            if not path1d.has_path_columns(session.tracks_df):
                session.path_network = session.path_record = None
                return
            session.tracks_df = session.tracks_df.drop(
                [c for c in path1d.PATH_COLUMNS if c in session.tracks_df.columns]
            )
            session.path_network = session.path_record = None
            note = "back to 2D -- the tracks are no longer projected onto a path"
        else:
            if session.labels is not None:
                # The session's own regions' share of the spline, laid out from zero, as its bundles
                # are saved (`_session_outputs`): tracing the movie's spline again with a region's
                # bundle open -- it is traced on the movie's whole mask -- must not move that region's
                # tracks along the path by the other regions' lengths, or its saved analysis goes stale.
                network = network.within(present_labels(session.labels))
            projected = path1d.project_tracks(session.tracks_df, network, session.regions)
            if not path1d.has_path_columns(projected):
                # Every track is in a region set to 2D: back to 2D, as above.
                self._project_session(None)
                return
            had = [c for c in path1d.PATH_COLUMNS if c in session.tracks_df.columns]
            same = path1d.has_path_columns(session.tracks_df) and projected.select(had).equals(
                session.tracks_df.select(had)
            )
            session.path_network = network
            session.path_record = network.record(session.pixel_size_um)
            if same and len(had) == len(path1d.PATH_COLUMNS):
                return
            session.tracks_df = projected
            if same:
                # A bundle saved before the across-path offset: only that column is new, the
                # projection is the saved one, so nothing is unsaved.
                self._track_cache = None
                self.params_panel.set_track_filter_source(self._track_tables()[0])
                self._update_tracks_layer(new_data=True)
                return
            note = "tracks projected onto the spline as it is now -- save to keep it"
        self._track_cache = None
        self.params_panel.set_track_filter_source(self._track_tables()[0])
        self._update_tracks_layer(new_data=True)
        self._mark_unsaved()
        self.params_panel.set_save_status(note, level="caution")

    def _region_layers(self) -> list[Labels]:
        """Every Labels layer in the viewer, top of napari's layer list
        first -- the candidates for the regions picker."""
        return [layer for layer in reversed(self.viewer.layers) if isinstance(layer, Labels)]

    def _on_region_layer_chosen(self, name: str) -> None:
        """A layer picked in the regions dropdown: it becomes the regions
        layer, and is selected in napari's layer list with the paint brush on
        -- napari paints on the layer selected there, so otherwise strokes
        would land on whichever layer was selected before."""
        layer = self.viewer.layers[name] if name in self.viewer.layers else None
        self._regions_layer = layer if isinstance(layer, Labels) else None
        self.params_panel.regions_panel.set_layer(self._regions_layer)
        if self._regions_layer is not None and self.viewer.layers.selection.active is not self._regions_layer:
            self.viewer.layers.selection.active = self._regions_layer
            self._regions_layer.mode = "paint"

    def _on_active_layer_changed(self, event=None) -> None:
        """A Labels layer selected in napari's layer list becomes the regions
        layer too (its name in the dropdown), so the two never disagree about
        which layer is being painted. Other layers selected change nothing."""
        layer = self.viewer.layers.selection.active
        if not isinstance(layer, Labels) or layer is self._regions_layer:
            return
        if not any(layer is other for other in self._region_layers()):
            return
        self._regions_layer = layer
        self._on_region_layers_changed()

    def _on_region_layers_changed(self, event=None) -> None:
        """Push the current Labels layer names into the regions picker,
        and make sure a rename of any of them lands here too (each layer's
        own `events.name`, since the layer list only reports add/remove/
        reorder). The picker follows the *layer* (`self._regions_layer`)
        across a rename; with none chosen, or the chosen one removed, it
        falls to the top Labels layer."""
        layers = self._region_layers()
        for layer in layers:
            layer.events.name.connect(self._on_region_layers_changed)
        if self._regions_layer is not None and not any(self._regions_layer is other for other in layers):
            self._regions_layer = None
        if self._regions_layer is None and layers:
            self._regions_layer = layers[0]
        panel = self.params_panel.regions_panel
        panel.set_layer_choices(
            [layer.name for layer in layers],
            self._regions_layer.name if self._regions_layer is not None else None,
        )
        panel.set_layer(self._regions_layer)

    def _pick_regions_layer(self, name: str) -> None:
        """Make `name` the regions layer (plus switch "restrict to regions"
        on) -- how a reopened bundle's saved regions become the active
        ones again, so re-tracking or re-detecting it covers the same
        regions under the same labels."""
        layer = self.viewer.layers[name] if name in self.viewer.layers else None
        if isinstance(layer, Labels):
            self._regions_layer = layer
            self._on_region_layers_changed()
            self.params_panel.regions_panel.set_use_mask(True)

    def _on_new_regions_layer_requested(self) -> None:
        """Add an empty regions Labels layer the size of one frame, ready
        to paint on: 2D so what is painted shows on every frame, and
        picked straight away, since it was asked for to be used."""
        session = self._session
        image_layers = [layer for layer in self.viewer.layers if isinstance(layer, Image)]
        if session is not None:
            shape = session.image.shape[1:]
        elif image_layers:
            shape = image_layers[0].data.shape[-2:]
        else:
            self.params_panel.set_detect_status("open an image first", level="error")
            return
        existing = {layer.name for layer in self.viewer.layers}
        name, n = REGIONS_LAYER_NAME, 1
        while name in existing:
            n += 1
            name = f"{REGIONS_LAYER_NAME} {n}"
        layer = add_regions_layer(self.viewer, np.zeros(shape, dtype=np.uint16), name=name)
        self.viewer.layers.selection.active = layer
        layer.mode = "paint"
        self._regions_layer = layer
        self._on_region_layers_changed()
        self.params_panel.regions_panel.set_use_mask(True)

    def _build_regions(self, shape: tuple[int, int]) -> tuple[np.ndarray, np.ndarray, Regions]:
        """`(mask, labels, regions)` for the picked regions layer: a copy
        of its labels image (painting can go on while a run is in flight),
        a copy of its table synced to what is painted, and `labels > 0` --
        the `roi` mask spotsolve is handed. The labels and table go on the
        session so `_save_result` can persist them, and the labels stamp
        each detection with its region (`regions.label_points`).

        Raises if no layer is picked, it is gone, it doesn't match the
        frame, or nothing is painted on it yet."""
        panel = self.params_panel.regions_panel
        layer = self._regions_layer
        if layer is None or not any(layer is other for other in self.viewer.layers):
            raise ValueError('no regions layer — press "New layer" and paint, or pick one')
        labels = np.asarray(layer.data)
        if labels.shape != tuple(shape):
            raise ValueError(
                f"regions layer {layer.name!r} is {labels.shape}, but a frame is {tuple(shape)}"
            )
        regions = panel.regions()
        if not regions.table:
            raise ValueError(f"nothing painted on regions layer {layer.name!r} yet")
        labels = labels.astype(np.uint16, copy=True)
        return labels > 0, labels, copy.deepcopy(regions)

    def _renamed_regions(self, session: PipelineSession, df: Optional[pl.DataFrame]) -> Optional[Regions]:
        """The regions layer's current names, when they differ from the
        `region_class` column of `df` (a table of `session`'s) -- regions
        renamed in the table since Detect, which only reads names off the
        layer once. None when nothing was renamed, or when the layer no
        longer holds the labels `session` was detected with (repainted, or
        another layer picked): then its names may mean other regions."""
        if session.labels is None or df is None or "region_class" not in df.columns:
            return None
        layer = self._regions_layer
        if layer is None or not np.array_equal(np.asarray(layer.data), session.labels):
            return None
        current = copy.deepcopy(self.params_panel.regions_panel.regions())
        if session.regions is not None and current.two_d_labels() != session.regions.two_d_labels():
            return current  # a region switched between 1D and 2D
        relabeled = label_points(df.select("y", "x"), session.labels, current)["region_class"]
        return None if relabeled.equals(df["region_class"]) else current

    def _runs_along_path(self, session: PipelineSession) -> bool:
        """Whether a run of `session` goes along a path: "restrict to 1D" on,
        and not every one of its regions set to 2D (`Regions.all_two_d`) --
        a run within 2D regions alone is a 2D run, with no spline to trace."""
        if not self.params_panel.regions_panel.get_use_1d():
            return False
        return not (session.regions is not None and session.regions.all_two_d())

    def _take_region_names(self, session: PipelineSession) -> None:
        """Rename `session`'s regions and its detections' `region_class` to
        what the regions table says now (see `_renamed_regions`), so a rename
        made after Detect reaches Track and the saved bundle."""
        current = self._renamed_regions(session, session.points_df)
        if current is not None:
            session.regions = current
            session.points_df = label_points(session.points_df, session.labels, current)

    def _start_step_worker(
        self, worker, on_finished, indeterminate: bool = False, on_error: Optional[Callable] = None
    ) -> None:
        if self._worker is not None:
            return
        self.progress_bar.setRange(0, 0 if indeterminate else 100)
        self.progress_bar.setVisible(True)
        self.progress_bar.setValue(0)
        worker.returned.connect(on_finished)
        worker.errored.connect(on_error or self._on_step_error)
        self._worker = worker
        worker.start()

    def _finish_step_worker(self) -> None:
        self._worker = None
        self._cancel_event = None
        self.progress_bar.setRange(0, 100)
        self.progress_bar.setVisible(False)
        self.progress_label.setText("")

    def _on_step_error(self, exc: Exception) -> None:
        self.progress_label.setText(f"error: {exc}")
        self._finish_step_worker()

    def _run_detect_step(self) -> None:
        item = self.list_view.currentItem()
        if item is None:
            return
        try:
            session = self._ensure_session(item)
        except Exception as exc:
            self.params_panel.set_detect_status(f"error: {exc}", level="error")
            return
        self.params_panel.set_stack_shape(session.image.shape)

        mask = None
        session.labels = session.regions = None
        if self.params_panel.regions_panel.get_use_mask():
            try:
                mask, session.labels, session.regions = self._build_regions(session.image.shape[1:])
            except Exception as exc:
                self.params_panel.set_detect_status(f"error: {exc}", level="error")
                return
        session.path_network = session.path_record = None
        if self._runs_along_path(session):
            # Along a path: the spline, traced on the mask as it is now.
            self._refit_path(item)
            if self._path_network is None or not self._path_network.segments:
                self.params_panel.set_detect_status(
                    "error: no spline traced yet -- choose the path image and paint over the dendrite",
                    level="error",
                )
                return
            session.path_network = self._path_network

        # The Detect tab's sigma box, always -- not `session.sigma` from
        # some earlier run, so the number on screen is the one that ran.
        sigma = self.params_panel.get_sigma()
        self.progress_label.setText(f"Finding spots: {item.entry.image_path.name}")
        self._cancel_event = threading.Event()
        self.params_panel.set_detect_running(True)
        emitter = _ProgressEmitter()
        emitter.updated.connect(self._on_progress)
        # Also mirror frame-by-frame progress into the Detect tab's own
        # status line -- that row (next to the Run/Cancel button) is what's
        # actually in view while the user is watching a long detect run;
        # the bottom progress bar can scroll out of sight on a short
        # screen (see the params_scroll wiring in __init__).
        emitter.updated.connect(self.params_panel.set_detect_progress)
        worker = _run_detect_worker(
            session,
            sigma,
            self.params_panel.get_camera_kwargs(),
            self.params_panel.get_detect_kwargs(),
            self.params_panel.get_frame_range(),
            mask,
            self._cancel_event,
            emitter,
            self.params_panel.get_n_threads(),
            self.params_panel.get_detector(),
        )
        self._start_step_worker(
            worker,
            lambda s, item=item: self._on_detect_finished(item, s),
            on_error=lambda exc, item=item: self._on_detect_error(item, exc),
        )

    def _estimate_gain(self) -> None:
        """Measure the camera's gain from the current movie -- its frame
        range and regions, as a detect run would use them -- and put it in
        the Detect tab's gain box, so it is seen and stays fixed."""
        item = self.list_view.currentItem()
        if item is None or self._worker is not None:
            return
        try:
            session = self._ensure_session(item)
            mask = None
            if self.params_panel.regions_panel.get_use_mask():
                mask = self._build_regions(session.image.shape[1:])[0]
        except Exception as exc:
            self.params_panel.set_detect_status(f"error: {exc}", level="error")
            return
        detect = self.params_panel.get_detect_kwargs()
        self.progress_label.setText(f"Measuring the gain: {item.entry.image_path.name}")
        self.params_panel.set_estimating_gain(True)
        worker = _estimate_gain_worker(
            session,
            self.params_panel.get_sigma(),
            self.params_panel.get_camera_kwargs()["offset"],
            self.params_panel.get_frame_range(),
            mask,
            detect.get("width"),
            self.params_panel.get_n_threads(),
        )
        self._start_step_worker(
            worker,
            self._on_gain_estimated,
            indeterminate=True,
            on_error=self._on_gain_error,
        )

    def _on_gain_estimated(self, gain: float) -> None:
        self.params_panel.set_estimating_gain(False)
        self.params_panel.set_gain(gain)
        self.params_panel.set_detect_status(f"gain {gain:.3f} ADU²/ADU, estimated from this movie", level="ok")
        self._finish_step_worker()

    def _on_gain_error(self, exc: Exception) -> None:
        self.params_panel.set_estimating_gain(False)
        self.params_panel.set_detect_status(f"error: {exc}", level="error")
        self._finish_step_worker()

    def _on_detect_finished(self, item: ExperimentItem, session: PipelineSession) -> None:
        self.params_panel.set_detect_running(False)
        if self._session_item is not item:
            self._finish_step_worker()
            return
        self._session = session
        if session.labels is not None and session.points_df is not None:
            # Every detection gets the region it fell in -- the label
            # tracking splits on and the diffusion panel groups by.
            session.points_df = label_points(session.points_df, session.labels, session.regions)
        item.entry.has_unsaved_session = True
        self.list_view.viewport().update()
        n_points = session.points_df.height if session.points_df is not None else 0
        start, end = session.frame_range_used or (0, session.image.shape[0])
        # Shown next to the detection count because a run where most fits
        # carry a FitFlag is a problem the count alone hides.
        extra = ""
        frames = session.frames_df
        if frames is not None and frames.height:
            n_flagged = int(frames["n_flagged"].sum())
            if n_flagged:
                extra = f"  ({n_flagged} flagged)"
        if session.gain_source == "estimated":
            extra += f"\ngain {session.camera_kwargs_used['gain']:.3f} (estimated; Estimate keeps one fixed)"
        self.params_panel.set_detect_status(
            f"{n_points} points across frames {start}-{end - 1}{extra}"
            + self._region_count_text(session),
            level="error" if n_points == 0 else "ok",
        )

        # Hand the run's detections to the filter histograms (where
        # fit_sigma is read to settle the PSF width) and draw the layer
        # through whatever cuts are already set. The Detect tab
        # pages through its steps rather than scrolling, so leaf it to the
        # filter page too -- that histogram is what there is to do next,
        # and it is no longer just below the Run button.
        self.params_panel.set_point_filter_source(session.points_df)
        self.params_panel.show_tab("Detect", "Filter")
        self._update_points_layer(new_data=True)
        # The run dropped the tracks linked from the detections it replaced
        # (`run_detect_step`), so their layer goes too: left up, it was what
        # the diffusion panel kept reading -- and fitting -- until the next
        # Track run, tracks of spots that are no longer there.
        self._track_cache = None
        self.params_panel.set_track_filter_source(None)
        layer = self._live(self._tracks_layer)
        if layer is not None:
            self.viewer.layers.remove(layer)
        self._tracks_layer = None
        self.params_panel.set_track_status("")
        self.params_panel.set_save_enabled(False)
        self.params_panel.set_detect_save_enabled(n_points > 0)
        self.params_panel.set_detect_save_status("not saved yet" if n_points > 0 else "", level="caution")
        self._finish_step_worker()

    @staticmethod
    def _region_count_text(session: PipelineSession) -> str:
        """Per-class detection counts for the Detect status line, for a
        run over more than one region, e.g. `nucleus: 412 · cytoplasm:
        1030  (6 regions)`."""
        df = session.points_df
        if session.regions is None or df is None or "region_class" not in df.columns:
            return ""
        if len(session.regions.table) < 2:
            return ""
        counts = dict(df.group_by("region_class").len().iter_rows())
        parts = [f"{name}: {counts.get(name, 0)}" for name in session.regions.class_names()]
        return "\n" + " · ".join(parts) + f"  ({len(session.regions.table)} regions)"

    @staticmethod
    def _path_track_text(session: PipelineSession) -> str:
        """A 1D run's projection, for the Track status: how many tracks went on
        the spline, on how many segments, and how far off it they sit."""
        tracks = session.tracks_df
        if session.path_network is None or tracks is None or not path1d.has_path_columns(tracks):
            return ""
        on = tracks.filter(pl.col("path_s_px").is_not_null())
        if on.height == 0:
            return "\nalong the path: no track is in a region with a spline"
        n = on["track_id"].n_unique()
        segments = on["path_segment"].n_unique()
        dist = on["path_dist_px"].median()
        return (
            f"\nalong the path (1D): {n} tracks on {segments} of {len(session.path_network)} segments, "
            f"median {dist:.1f} px off the spline"
        )

    @staticmethod
    def _region_track_text(session: PipelineSession) -> str:
        """One short line per region class for the Track status -- each
        class's own D is the number worth reading, not only the pooled one."""
        by_class = (session.track_summary or {}).get("by_class")
        if not by_class:
            return ""
        lines = []
        for name, row in by_class.items():
            line = (
                f"{name}: {row.get('n_tracks', 0)} tracks  "
                f"D ≈ {units.fmt(row.get('D_est_um2_s'), 'D_est_um2_s')}"
            )
            lines.append(line)
        return "\n" + "\n".join(lines)

    def _on_detect_error(self, item: ExperimentItem, exc: Exception) -> None:
        self.params_panel.set_detect_running(False)
        if isinstance(exc, PipelineCancelled):
            self.params_panel.set_detect_status("cancelled")
        else:
            self.params_panel.set_detect_status(f"error: {exc}", level="error")
        self._finish_step_worker()

    def _run_track_step(self) -> None:
        item = self.list_view.currentItem()
        if item is None:
            return
        try:
            session = self._ensure_session(item)
        except Exception as exc:
            self.params_panel.set_track_status(f"error: {exc}", level="error")
            return
        if session.points_df is None:
            self.params_panel.set_track_status("error: run detect first", level="error")
            return
        # Each region class is linked with its own fitted parameters, so the
        # names linking groups by are the ones in the table now.
        self._take_region_names(session)
        self.progress_label.setText(f"Linking: {item.entry.image_path.name}")
        emitter = _ProgressEmitter()
        emitter.updated.connect(self._on_progress)
        network = None
        if self._runs_along_path(session):
            network = self._path_network
            if network is None or not network.segments:
                self.params_panel.set_track_status(
                    "error: no spline traced yet -- choose the path image and paint over the dendrite",
                    level="error",
                )
                return
        worker = _run_track_worker(
            session,
            self.params_panel.get_search_radius(),
            self.params_panel.get_switch_cost(),
            self.params_panel.get_min_track_length(),
            self.params_panel.get_exclude_flags(),
            # The Detect tab's cuts decide what the linker sees -- applied
            # here rather than to `points_df`, which keeps every detection
            # (see run_track_step's docstring).
            self.params_panel.get_point_filters(),
            emitter,
            network,
        )
        self._start_step_worker(worker, lambda s, item=item: self._on_track_finished(item, s))

    def _on_track_finished(self, item: ExperimentItem, session: PipelineSession) -> None:
        if self._session_item is not item:
            self._finish_step_worker()
            return
        self._session = session
        item.entry.has_unsaved_session = True
        summary = session.track_summary or {}
        n_tracks = (
            session.tracks_df["track_id"].n_unique() if session.tracks_df is not None and session.tracks_df.height else 0
        )
        verdict = summary.get("resolvability_verdict", "ok")
        level = {"ok": "ok", "caution": "caution", "unresolvable": "error"}.get(verdict, "neutral")
        message = summary.get("resolvability_message", "")
        cuts = [
            f"{n} {what}"
            for n, what in (
                (summary.get("n_points_dropped_invalid"), "points without a usable error"),
                (summary.get("n_points_dropped_flagged"), "flagged points"),
                (summary.get("n_points_dropped_by_filter"), "points cut by filters"),
            )
            if n
        ]
        filtered = f"  ({', '.join(cuts)})" if cuts else ""
        # Units from `napari_gemscape2.units` rather than spelled out here, so
        # this line, the diffusion panel's fit summaries and every plot
        # axis say µm²/s the same way.
        # The radius beside the linked steps' rms: it should be at least 3x
        # the fastest particles' rms step, so under 3x the typical one it
        # is too small for even the typical particle.
        radius, rms = session.search_radius_used, summary.get("rms_step_px")
        radius_text = ""
        if radius is not None:
            source = "from movie" if session.search_radius_source == "movie" else "given"
            ratio = f", {radius / rms:.1f}× rms step" if rms else ""
            radius_text = f"  radius {radius:.1f} px ({source}{ratio})"
        # The mean link_p is the share of links expected right.
        p_right = summary.get("mean_link_p")
        right_text = f"  links right ≈ {100 * p_right:.0f}%" if p_right is not None else ""
        self.params_panel.set_track_status(
            f"{n_tracks} tracks  D ≈ {units.fmt(summary.get('D_est_um2_s'), 'D_est_um2_s')}"
            f"{' (2D, before projection)' if session.path_network is not None else ''}"
            f"{radius_text}{right_text}{filtered}"
            f"{self._region_track_text(session)}{self._path_track_text(session)}\n{message}",
            level=level,
        )

        # Feed the Track tab's histograms one row per track, then draw the
        # layer through whatever cuts survive. Nothing is written yet --
        # `_save_result` is the finalize step now, so the filters can
        # be tuned against the linked result before it's committed.
        self._track_cache = None
        self.params_panel.set_track_filter_source(self._track_tables()[0])
        self._update_tracks_layer(new_data=True)
        self.params_panel.set_save_enabled(session.tracks_df is not None and session.tracks_df.height > 0)
        self.params_panel.set_save_status("not saved yet", level="caution")
        self.params_panel.show_tab("Track", "Filter")
        self.list_view.viewport().update()
        self._finish_step_worker()

    # -- Filters -> viewer (live) --

    def _live(self, layer):
        """`layer` if it is still in the viewer, else None -- a held layer
        can be deleted from under us at any time (by the user, or by a
        `layers.clear()`)."""
        return live_layer(self.viewer, layer)

    def _track_tables(self) -> tuple:
        """`(metrics, features)` for the session's tracks: one row per track
        for the Track tab's histograms, and the per-vertex table the Tracks
        layer draws. Cached per `tracks_df`, so a filter drag only filters
        them rather than re-aggregating every track. `(None, None)` with
        nothing linked."""
        session = self._session
        if session is None or session.tracks_df is None or session.tracks_df.height == 0:
            return None, None
        cached = self._track_cache
        if cached is None or cached[0] is not session.tracks_df:
            metrics = track_metrics_df(session.tracks_df, session.pixel_size_um, session.dt_s)
            features = track_features_df(session.tracks_df, session.pixel_size_um, session.dt_s)
            self._track_cache = cached = (session.tracks_df, metrics, features)
        return cached[1], cached[2]

    def _mark_unsaved(self) -> None:
        if self._session_item is not None and not self._session_item.entry.has_unsaved_session:
            self._session_item.entry.has_unsaved_session = True
            self.list_view.viewport().update()

    def _on_point_filters_changed(self) -> None:
        self._points_redraw.start()
        if self._session is not None and self._session.points_df is not None:
            self._mark_unsaved()
        if self._session is not None and self._session.tracks_df is not None:
            # The linked tracks were produced under the previous cuts, so
            # they no longer follow from what's on screen. Say so instead
            # of letting a stale track layer look current.
            self.params_panel.set_track_status(
                "detection filters changed — re-run tracking", level="caution"
            )
            self.params_panel.set_save_enabled(False)

    def _on_image_scale_changed(self) -> None:
        """The override changed -- apply it once the edit settles."""
        self._scale_change.start()

    def _apply_image_scale_change(self) -> None:
        """The pixel size / frame interval / exposure override changed.

        For the next run there is nothing to do -- `_ensure_session`
        reads the panel when it starts. What needs
        handling is a session already holding results, since those were
        computed at the old scale: `points_df`'s `t`/`y_um`/`se_*_um`
        columns were derived by `loctable` at detect time and the track
        summary's D/density/crowding at link time. Linking itself is
        unaffected (it works in pixels), so the tracks are still the same
        tracks -- but the bundle would be internally inconsistent if saved
        now, which is why this re-scales what it cheaply can, says what it
        can't, and blocks the save until a re-run.
        """
        self._scale_change.stop()
        session = self._session
        if session is None:
            return
        pixel_size_um, dt_s = self.params_panel.get_effective_image_scale()
        exposure_s = self.params_panel.get_effective_exposure_s()
        if pixel_size_um is None or dt_s is None:
            return
        scale_changed = (pixel_size_um, dt_s) != (session.pixel_size_um, session.dt_s)
        exposure_changed = exposure_s != session.exposure_s
        if not scale_changed and not exposure_changed:
            return
        session.pixel_size_um = pixel_size_um
        session.dt_s = dt_s
        session.exposure_s = exposure_s

        # Layer metadata first: the diffusion panel reads its conversion
        # factors from there, and it is reading the layers right now.
        metadata = self._session_layer_metadata()
        for layer in (self._live(self._points_layer), self._live(self._tracks_layer)):
            if layer is not None:
                layer.metadata.update(metadata)

        if not scale_changed:
            # Exposure alone: nothing computed here depends on it -- only
            # the manifest records it, for the diffusion analysis -- so
            # the results stand, and only the saved record is behind.
            if session.points_df is not None:
                self._mark_unsaved()
                self.params_panel.set_save_status(
                    "exposure changed — save to record it", level="caution"
                )
            return

        if session.tracks_df is not None:
            # Per-track metrics (`mean_step_um`, `duration_s`) are derived
            # from the scale, so they and the histograms over them are
            # recomputed -- a cut on "mean step < 0.2 um" has to mean the
            # new µm.
            self._track_cache = None
            self.params_panel.set_track_filter_source(self._track_tables()[0])
            self._update_tracks_layer(new_data=True)
        if session.points_df is not None:
            self._mark_unsaved()
            self.params_panel.set_save_enabled(False)
            self.params_panel.set_detect_save_enabled(False)
            self.params_panel.set_detect_status(
                "scale changed — re-run detect so the saved table's µm and s columns match",
                level="caution",
            )
            if session.tracks_df is not None:
                self.params_panel.set_track_status(
                    "scale changed — re-run detect and tracking to update D and the crowding check",
                    level="caution",
                )

    def _on_track_filters_changed(self) -> None:
        self._tracks_redraw.start()
        if self._session is not None and self._session.tracks_df is not None:
            self._mark_unsaved()
            self.params_panel.set_save_status("filters changed — save to apply", level="caution")

    def _session_layer_metadata(self) -> dict:
        """The same `pixel_size_um`/`dt_s`/`result_dir` metadata
        `viewer.show_result` puts on a saved bundle's layers, for the
        in-memory session's layers -- so a widget reading either (e.g.
        widgets/diffusion_panel.py) works the same on a preview as on a
        loaded bundle."""
        session = self._session
        metadata = layer_units_metadata(
            session.pixel_size_um if session is not None else None,
            session.dt_s if session is not None else None,
            self._session_bundle_dir(),
            session.exposure_s if session is not None else None,
        )
        # What each `region` label on the layers' rows is (see
        # `napari_gemscape2.regions.label_points`).
        metadata["region_classes"] = region_classes(session.regions if session else None)
        # A 1D run's spline, for the diffusion widget's kymographs.
        metadata["path_network"] = session.path_network if session is not None else None
        return metadata

    def _update_points_layer(self, new_data: bool = False) -> None:
        """Show only the detections that pass the Detect tab's cuts --
        filtered spots vanish from the image as the handle moves, which is
        the whole point of putting the histogram next to the viewer rather
        than in a report.

        A cut only toggles the layer's `shown` mask; the layer is created
        once, and its data replaced in place (`new_data`) only when a
        detect run produced a new table. It used to be deleted and re-added
        on every mouse-move of a handle."""
        self._points_redraw.stop()
        session = self._session
        if session is None or session.points_df is None:
            return
        df = session.points_df
        layer = self._live(self._points_layer)
        if df.height == 0:
            if layer is not None:
                self.viewer.layers.remove(layer)
            self._points_layer = None
            return
        if layer is None:
            layer = add_points_layer(
                self.viewer, df, "points (preview)", self._session_layer_metadata()
            )
            self._points_layer = layer
        elif new_data:
            layer.metadata.update(self._session_layer_metadata())
            set_points_layer_data(layer, df)
            # A re-run after a save: this is a preview again until saved.
            layer.name = "points (preview)"
        filters = self.params_panel.get_point_filters()
        layer.shown = filter_mask(df, filters).to_numpy() if filters else True

    def _update_tracks_layer(self, new_data: bool = False) -> None:
        """Show only the linked tracks that pass the Track tab's cuts, redrawn
        in place (`viewer.set_tracks_layer_data`) so the layer -- and the
        diffusion panel reading it -- survives the drag. A Tracks layer has
        no per-track visibility, so unlike detections this replaces the
        layer's data with the passing tracks; with none passing, the layer
        is removed."""
        self._tracks_redraw.stop()
        session = self._session
        metrics, features = self._track_tables()
        if session is None or features is None:
            return
        filters = self.params_panel.get_track_filters()
        tracks_df = session.tracks_df
        if filters:
            keep = pl.col("track_id").is_in(apply_filters(metrics, filters)["track_id"])
            features = features.filter(keep)
            tracks_df = tracks_df.filter(keep)
        layer = self._live(self._tracks_layer)
        if features.height == 0:
            if layer is not None:
                self.viewer.layers.remove(layer)
            self._tracks_layer = None
            return
        if layer is None:
            self._tracks_layer = add_tracks_layer(
                self.viewer,
                tracks_df,
                session.pixel_size_um,
                session.dt_s,
                "tracks (preview)",
                self._session_layer_metadata(),
            )
            return
        if new_data:
            # Before the data: the diffusion panel re-reads the layer on a
            # data change, and needs this run's region classes when it does.
            layer.metadata.update(self._session_layer_metadata())
        set_tracks_layer_data(layer, features)
        if new_data:
            layer.name = "tracks (preview)"

    def _filtered_tracks(self):
        session = self._session
        if session is None or session.tracks_df is None:
            return None
        return apply_track_filters(
            session.tracks_df,
            self.params_panel.get_track_filters(),
            session.pixel_size_um,
            session.dt_s,
        )

    # -- Finalize (explicit save) --

    def _session_outputs(
        self, entry: ExperimentEntry, session: PipelineSession, tracks_df: Optional[pl.DataFrame]
    ) -> list[tuple[Optional[str], Path, pl.DataFrame, Optional[pl.DataFrame], Optional[np.ndarray], Optional[Regions]]]:
        """What a save of `session` writes, as `(region, result_dir,
        points, tracks, labels, regions)` per bundle. A run over the whole
        field is one bundle, the row's own (`region` None). A run
        restricted to regions is one per region name, holding that
        region's detections and tracks alone, in the region's results
        folder (`results/<region>/<movie>/`) -- where a batch within that
        region puts it (`batch.split_by_region`, `batch.region_results_root`).
        `tracks_df` (None for a save of the detections alone) is the
        tracks to write. Raises ValueError for two region names that would
        share a folder."""
        if session.labels is not None and session.regions is not None:
            parts = split_by_region(session.points_df, tracks_df, session.labels, session.regions)
            if parts:
                folders = region_folders([name for name, *_rest in parts])
                root = entry.result_dir.parent
                return [
                    (name, root / folders[name] / entry.result_dir.name, *rest) for name, *rest in parts
                ]
        return [(None, entry.result_dir, session.points_df, tracks_df, session.labels, session.regions)]

    def _session_bundle_dir(self) -> Optional[Path]:
        """The bundle the session's layers belong to, which is where the
        diffusion widget saves their analysis: the one a save of the
        session writes (`_session_outputs`). None while that is several --
        one per region, each shown on its own once saved."""
        session, item = self._session, self._session_item
        if session is None or item is None:
            return None
        if session.labels is None or session.regions is None:
            return item.entry.result_dir
        names = split_region_names(session.labels, session.regions)
        if not names:
            return item.entry.result_dir
        if len(names) > 1:
            return None
        try:
            folder = region_folders(names)[names[0]]
        except ValueError:
            return None
        return item.entry.result_dir.parent / folder / item.entry.result_dir.name

    def _write_session(
        self,
        entry: ExperimentEntry,
        session: PipelineSession,
        tracks_df: Optional[pl.DataFrame],
        kept: Optional[list] = None,
        unchanged: Optional[list] = None,
    ) -> list[tuple[Optional[str], Path, int, Optional[int]]]:
        """Write the bundles of `session` (`_session_outputs`), with
        `tracks_df` as their tracks, or the detections alone when it is
        None. Returns `(region, result_dir, n_points, n_tracks)` for each
        bundle that now holds the save.

        Nothing saved is ever taken away without its replacement:

        - A save of the detections alone (`kept`, a list, given) leaves a
          bundle that already has saved tracks as it is, rather than lose
          them, and puts `(region, result_dir)` on `kept`: "Save results"
          replaces them, with the new tracks.
        - A save with tracks leaves a bundle that already holds exactly
          what it would write (`batch.bundle_holds`) as it is -- the other
          regions of a movie re-tracked for one, say -- so the analyses
          made from their tracks stay current. Each goes on `unchanged`
          (when given) and among those returned."""
        outputs = self._session_outputs(entry, session, tracks_df)
        params = session_manifest_extra(session)
        packages = _package_provenance()
        written = []
        for region, result_dir, points, tracks, labels, regions in outputs:
            if kept is not None and tracks is None and (result_dir / TRACKS_FILENAME).exists():
                kept.append((region, result_dir))
                continue
            # n_tracks comes off the session's unfiltered table; the bundle
            # is getting the filtered one (and, of a region, its share). A
            # save of the detections removes the tracks, so it claims none.
            n_tracks = None
            if tracks is not None:
                n_tracks = tracks["track_id"].n_unique() if tracks.height else 0
            if region is None:
                own = {**params, "n_tracks": n_tracks}
            else:
                own = region_params(
                    params, region, n_points=points.height, n_tracks=n_tracks, alone=len(outputs) == 1
                )
            # A 1D run: this bundle's share of the spline (its regions'
            # segments, at their ids, laid out from zero), recorded and saved
            # with it, its tracks' arc lengths laid out to match.
            # A region set to 2D (`Regions.two_d_classes`) is saved as a 2D
            # bundle: its tracks were left off the path.
            network = session.path_network
            if regions is not None and regions.all_two_d():
                network = None
                if tracks is not None:
                    tracks = tracks.drop([c for c in path1d.PATH_COLUMNS if c in tracks.columns])
            if network is not None and (tracks is None or path1d.has_path_columns(tracks)):
                if labels is not None:
                    network = network.within(present_labels(labels))
                    if tracks is not None:
                        tracks = path1d.lay_out_tracks(tracks, network)
                own = {**own, "path_1d": network.record(session.pixel_size_um)}
            else:
                network = None
                own = {**own, "path_1d": None}
            if tracks is not None and bundle_holds(result_dir, points, tracks, own, labels, regions):
                if unchanged is not None:
                    unchanged.append((region, result_dir))
                written.append((region, result_dir, points.height, n_tracks))
                continue
            manifest = build_manifest(
                result_id=result_dir.name,
                source_image_path=entry.image_path,
                params=own,
                packages=packages,
            )
            if tracks is None:
                write_detection_result(result_dir, points, manifest, labels=labels, regions=regions)
            else:
                write_result(result_dir, points, tracks, manifest, labels=labels, regions=regions)
            if network is not None:
                # The spline and the kymographs of every segment: the first
                # look at a 1D run, before any diffusion analysis.
                path1d.write_bundle_path_outputs(
                    result_dir, network, tracks, session.image, session.pixel_size_um, session.dt_s,
                    enhancement=self._path_enhancement, labels=labels, title=result_dir.name,
                )
            else:
                clear_bundle_path_outputs(result_dir)
            written.append((region, result_dir, points.height, n_tracks))
        return written

    def _after_save(
        self, item: ExperimentItem, session: PipelineSession, written: list, what: str
    ) -> str:
        """Bring the row up to date with the bundles just `written`
        (`_write_session`) and return the line that says where they went
        (`what` names what was counted: "tracks" or "detections")."""
        entry = item.entry
        count = 3 if what == "tracks" else 2
        if written[0][0] is None:
            item.set_status(Status.COMPLETE, n_tracks=written[0][3])
        self._autosave_regions(item)
        if written[0][0] is not None and not has_mask(entry.result_dir):
            # The run was within regions that are not the movie's saved
            # mask ("restrict to regions" switched off since): keep them,
            # so the row follows the bundles just written.
            save_mask(entry.result_dir, session.labels, session.regions)
        entry.refresh_mask_state()
        self.list_view.viewport().update()
        root = entry.result_dir.parent
        if len(written) == 1:
            _region, result_dir, *_counts = written[0]
            return f"saved {written[0][count]} {what} → {result_dir.relative_to(root).as_posix()}"
        return "saved " + ", ".join(
            f"{row[count]} {what} → {row[1].parent.name}/" for row in written
        )

    def _show_saved(self, item: ExperimentItem, written: list, note: str, **promote) -> None:
        """Put what was just saved on screen, if `item` is still the row
        shown. One bundle is the session as it stands: its preview layers
        take their final names. Several (one per region) can't be -- each
        is a bundle of its own, with its own analysis -- so the first is
        loaded in the session's place, and "Results shown" has the rest."""
        if self.list_view.currentItem() is not item:
            return
        if len(written) == 1:
            self._shown_bundle = written[0][1]
            self._promote_preview_layers(**promote)
            self._sync_bundle_picker()
        else:
            self._show_bundle(
                item, written[0][1], f"{note} — showing {written[0][0]!r}; \"Results shown\" picks another"
            )

    def _save_result(self, item: Optional[ExperimentItem] = None) -> bool:
        """Write the results of the stepwise session of `item` (default:
        the current row): every detection in points.parquet, the tracks
        that pass the Track tab's cuts in tracks.parquet, and both filter
        specs in manifest.json. A run over the whole field is the row's
        own bundle; a run restricted to regions is one bundle per region
        name, in that region's results folder (`_session_outputs`).
        Returns whether it was written.

        Explicit rather than automatic on a finished track run, so the
        filters can be tuned against a linked result before it's committed
        -- press it again after moving a handle and the same bundle is
        rewritten. `item` is passed by the leave-this-row prompt, which
        runs while the list's current row is already the one being moved
        to."""
        item = item if item is not None else self.list_view.currentItem()
        session = self._session if (item is not None and self._session_item is item) else None
        if session is None or session.tracks_df is None:
            self.params_panel.set_save_status("nothing to save — run tracking first", level="error")
            return False

        # The tracks were linked per region class under the names they carry;
        # a rename since could merge or split classes, so it needs a re-link.
        if self._renamed_regions(session, session.tracks_df) is not None:
            self.params_panel.set_save_status(
                "regions were renamed since Track — press Track again to link under the new names",
                level="error",
            )
            return False

        tracks_df = self._filtered_tracks()
        if tracks_df is None or tracks_df.height == 0:
            self.params_panel.set_save_status(
                "nothing to save — the track filters reject every track", level="error"
            )
            return False

        # Record what the save actually used, so `session_manifest_extra`
        # reports the cuts the bundle was written under rather than the
        # ones the link step happened to run with.
        session.track_filters_used = self.params_panel.get_track_filters() or None
        session.point_filters_used = self.params_panel.get_point_filters() or None

        unchanged: list = []
        try:
            written = self._write_session(item.entry, session, tracks_df, unchanged=unchanged)
        except Exception as exc:
            self.params_panel.set_save_status(f"error: {exc}", level="error")
            return False

        item.entry.has_unsaved_session = False
        note = self._after_save(item, session, written, "tracks")
        if unchanged:
            same = {result_dir for _region, result_dir in unchanged}
            note += (" (unchanged: left as saved)" if len(written) == 1 else
                     f" ({', '.join(repr(region) for region, _dir in unchanged)} unchanged: left as saved)")
            written_new = [row for row in written if row[1] not in same]
        else:
            written_new = written
        stale = _stale_analyses(written_new)
        if stale:
            stale = self._reanalyze_after_save(written_new) or stale
        self.params_panel.set_save_status(note + stale, level="caution" if stale else "ok")
        # This bundle's points.parquet is now exactly what a "Save
        # detections" would write anyway; disabled, as there is nothing new to save.
        self.params_panel.set_detect_save_enabled(False)
        self._show_saved(item, written, note)
        return True

    def _reanalyze_after_save(self, written: list) -> str:
        """Re-run, in the background, the diffusion analysis of the bundles just `written` whose saved one no
        longer matches their tracks -- with the project's settings, when the folder has a project
        (`project.find_project`) that asks for it (`reanalyze_on_save`). Returns the note for the save's
        status line, or "" when it started nothing (the caller then says the analysis is out of date)."""
        from napari_gemscape2.batch import BatchJob
        from napari_gemscape2.pooling import analysis_problem
        from napari_gemscape2.project import find_project, load_project

        folder = self.list_view.folder_path
        path = find_project(folder) if folder is not None else None
        if path is None:
            return ""
        try:
            settings = load_project(path)
        except ValueError as exc:
            return f" — its diffusion analysis is out of date, and the project settings can't be read: {exc}"
        if not settings.reanalyze_on_save or self._worker is not None:
            return ""
        item = self._session_item
        if item is None:
            return ""
        jobs = [
            BatchJob(item.entry.image_path, result_dir, region, item.entry.result_dir if region else None)
            for region, result_dir, *_counts in written
            if (result_dir / DIFFUSION_SUMMARY_FILENAME).exists() and analysis_problem(result_dir)
        ]
        if not jobs:
            return ""
        plan = BatchPlan(
            template=None, results_root=self.list_view.results_root, jobs=jobs, detect_track=False,
            diffusion=True, write_config=False, project=settings,
            title="Re-analysis of the re-saved tracks",
        )
        # Once the save has finished putting its bundles on screen.
        QTimer.singleShot(0, lambda: self._start_batch(plan) if self._worker is None else None)
        names = ", ".join(repr(job.region) for job in jobs if job.region) or "its"
        return f" — re-running the diffusion analysis of {names} with the project's settings"

    def _save_detection_result(self, item: Optional[ExperimentItem] = None) -> bool:
        """Write points.parquet + manifest.json alone for the stepwise
        session of `item` (default: the current row) -- the Detect tab's
        own save, usable as soon as detect has run, independent of whether
        tracking has too. They go where `_save_result` would put them: the
        row's own bundle, or one per region. Returns whether it was
        written.

        Never takes saved tracks away: a bundle that already has them is
        left as it is (`_write_session`), tracks, analysis and all, and
        "Save results" (`_save_result`), once tracking has been (re-)run,
        replaces it whole. So the detections go only to bundles that have
        no tracks yet."""
        item = item if item is not None else self.list_view.currentItem()
        session = self._session if (item is not None and self._session_item is item) else None
        if session is None or session.points_df is None:
            self.params_panel.set_detect_save_status(
                "nothing to save — run detect first", level="error"
            )
            return False

        session.point_filters_used = self.params_panel.get_point_filters() or None
        self._take_region_names(session)

        kept: list = []
        try:
            written = self._write_session(item.entry, session, None, kept=kept)
        except Exception as exc:
            self.params_panel.set_detect_save_status(f"error: {exc}", level="error")
            return False

        keep_note = ""
        if kept:
            named = [repr(region) for region, _dir in kept if region is not None]
            keep_note = (
                f"left {', '.join(named) if named else 'the saved bundle'} as saved, tracks and all"
                " — Track, then \"Save results\" replaces them"
            )
        if not written:
            self.params_panel.set_detect_save_status("nothing written: " + keep_note, level="caution")
            return False

        # An unsaved link result, if any, is still unsaved -- only the
        # detections just got written.
        still_unsaved = session.tracks_df is not None and session.tracks_df.height > 0
        item.entry.has_unsaved_session = still_unsaved
        note = self._after_save(item, session, written, "detections")
        stale = _stale_analyses(written)
        if keep_note:
            note = f"{note}; {keep_note}"
        self.params_panel.set_detect_save_status(note + stale, level="caution" if stale else "ok")
        if len(written) == 1 or not still_unsaved:
            self._show_saved(item, written, note, tracks=False)
        else:
            # Several bundles, and tracks not saved yet: the session stays
            # up for them rather than give way to one region's bundle.
            self._sync_bundle_picker()
        return True

    def _promote_preview_layers(self, *, points: bool = True, tracks: bool = True) -> None:
        """Give the session's "(preview)" layers the final "points"/"tracks"
        names the saved bundle loads under.

        A rename rather than a rebuild. The layers already show exactly what
        was written -- every detection, filtered through the same `shown`
        cuts, and the tracks passing the Track tab's filters (the redraw is
        flushed first, in case a drag's debounce is still pending) -- so
        rebuilding them only threw state away: their layer-control
        settings, their place in the layer list, and the diffusion panel's
        fits, which it drops when the Tracks layer it is reading goes away.

        A "points"/"tracks" pair from this row's previously saved bundle is
        superseded by the one just written, so it is removed. The regions layer
        is left alone -- they were this run's input and are already on
        screen.

        `points`/`tracks` pick which pair was actually just written --
        `_save_detection_result` passes `tracks=False` so an unsaved (or
        nonexistent) Tracks layer is left named "(preview)" rather than
        promoted alongside detections it wasn't asked to save."""
        if points:
            self._update_points_layer()
        if tracks:
            self._update_tracks_layer()
        metadata = self._session_layer_metadata()
        pairs = []
        if points:
            pairs.append((self._points_layer, "points"))
        if tracks:
            pairs.append((self._tracks_layer, "tracks"))
        for layer, final_name in pairs:
            layer = self._live(layer)
            if layer is None:
                continue
            if final_name in self.viewer.layers and self.viewer.layers[final_name] is not layer:
                del self.viewer.layers[final_name]
            layer.metadata.update(metadata)
            layer.name = final_name

    def _restore_filters_from_bundle(self, loaded: ResultDisplay) -> None:
        """Put a saved bundle's recorded filter ranges back on the
        histograms when its row is selected -- the manifest is the record
        of which cuts produced it, so re-opening it should show those cuts
        rather than an empty panel. Sources come from the bundle's own
        tables, so the histograms are the distributions those ranges were
        chosen against.

        A restored *track* filter will usually read as inactive, and that
        is correct rather than a failure: tracks.parquet holds only the
        tracks that passed it, so within the saved table the recorded
        range covers everything. The row is still put back at its recorded
        bounds, so what the cut was stays visible. Point filters do survive
        as live cuts, because points.parquet keeps the detections they
        rejected."""
        points_df, tracks_df = loaded.points_df, loaded.tracks_df
        params = loaded.manifest.get("params", {}) or {}
        pixel_size_um = params.get("pixel_size_um") or 1.0
        dt_s = params.get("dt_s") or 1.0
        # The bundle's own recorded conversion factors, which are what its
        # tables are in -- not necessarily what the file would parse as
        # today (a re-saved bundle may have been run with an override, and
        # a reader fix can change what the file yields). Showing the
        # manifest's values while a saved bundle is on screen keeps the
        # banner describing the data actually displayed.
        self.params_panel.set_image_metadata(
            None,
            source="bundle",
            pixel_size_um=params.get("pixel_size_um"),
            dt_s=params.get("dt_s"),
            exposure_s=params.get("exposure_s"),
        )

        self.params_panel.set_point_filter_source(points_df if points_df.height else None)
        metrics = (
            track_metrics_df(tracks_df, pixel_size_um, dt_s)
            if tracks_df.height and "track_id" in tracks_df.columns
            else None
        )
        self.params_panel.set_track_filter_source(metrics)
        self.params_panel.set_point_filters(_filter_spec(params.get("point_filters")))
        self.params_panel.set_track_filters(_filter_spec(params.get("track_filters")))
        # And the detect and track settings it was made with, in place of the last movie's.
        self.params_panel.set_run_settings(loaded.manifest)
        n_tracks = params.get("n_tracks")
        self.params_panel.set_save_status(
            f"saved bundle — {n_tracks} tracks" if n_tracks is not None else "saved bundle",
            level="ok",
        )


def split_region_names(labels: np.ndarray, regions: Regions) -> list[str]:
    """The region names a save of results within `labels` writes a bundle
    for (`batch.split_by_region`): those of the labels painted, in label
    order."""
    painted = set(present_labels(labels))
    return list(dict.fromkeys(r.class_ for label, r in sorted(regions.table.items()) if label in painted))


def _filter_spec(recorded: Optional[dict]) -> Optional[dict]:
    """A manifest's `{column: [lo, hi]}` back as `{column: (lo, hi)}` --
    JSON has no tuples, and `pipeline.FilterSpec` is written in them. A
    null side stays None (unbounded)."""
    if not recorded:
        return None
    def side(value):
        return None if value is None else float(value)

    return {col: (side(lo), side(hi)) for col, (lo, hi) in recorded.items()}


def _debounce_timer(parent: QObject, slot: Callable[[], None], msec: int = 40) -> QTimer:
    """A single-shot timer that calls `slot` once `msec` after the last of
    a burst of `start()` calls -- restarting a running QTimer pushes its
    timeout back."""
    timer = QTimer(parent)
    timer.setSingleShot(True)
    timer.setInterval(msec)
    timer.timeout.connect(slot)
    return timer


# Every worker here has its `errored` connected by the widget (cancellation
# included), so `ignore_errors` keeps napari from also re-raising the error
# as an unhandled exception.
@thread_worker(start_thread=False, ignore_errors=True)
def _load_item_worker(image_path: Path, bundle_dir: Optional[Path], mask_dir: Path):
    """A row's saved bundle `bundle_dir`, or without one its raw image and
    any mask saved for it (`(labels, regions)`, both None without) -- read
    off the GUI thread, shown by `ExperimentListWidget._on_item_loaded`.
    The movie's mask is in `mask_dir`, the row's own result folder."""
    if bundle_dir is not None:
        return load_result_display(bundle_dir, mask_dir)
    return load_image_display(image_path), load_mask(mask_dir)


@thread_worker(start_thread=False, ignore_errors=True)
def _run_detect_worker(
    session: PipelineSession,
    sigma: float,
    camera_kwargs: dict,
    detect_kwargs: dict,
    frame_range: Optional[tuple[int, int]],
    mask: Optional[np.ndarray],
    cancel_event: threading.Event,
    emitter: _ProgressEmitter,
    n_threads: Optional[int] = None,
    detector: str = "mixtures",
) -> PipelineSession:
    def progress_cb(done: int, total: int, stage: str) -> None:
        emitter.updated.emit(done, total, stage)

    return run_detect_step(
        session,
        sigma=sigma,
        camera_kwargs=camera_kwargs,
        detect_kwargs=detect_kwargs,
        frame_range=frame_range,
        mask=mask,
        progress_callback=progress_cb,
        cancel_event=cancel_event,
        n_threads=n_threads,
        detector=detector,
    )


@thread_worker(start_thread=False, ignore_errors=True)
def _estimate_gain_worker(
    session: PipelineSession,
    sigma: float,
    offset: float,
    frame_range: Optional[tuple[int, int]],
    mask: Optional[np.ndarray],
    width: Optional[tuple[float, float]],
    n_threads: Optional[int],
) -> float:
    kw = {} if width is None else dict(width=width)
    return estimate_gain(session, sigma, offset, frame_range, mask, n_threads=n_threads, **kw)


@thread_worker(start_thread=False, ignore_errors=True)
def _run_track_worker(
    session: PipelineSession,
    search_radius: Optional[float],
    switch_cost: float,
    min_track_length: int,
    exclude_flags: int,
    point_filters: dict,
    emitter: _ProgressEmitter,
    network: Optional[path1d.PathNetwork] = None,
) -> PipelineSession:
    def progress_cb(done: int, total: int, stage: str) -> None:
        emitter.updated.emit(done, total, stage)

    session = run_track_step(
        session,
        search_radius,
        switch_cost,
        min_track_length=min_track_length,
        exclude_flags=exclude_flags,
        point_filters=point_filters,
        progress_callback=progress_cb,
    )
    # Along a path: every track projected onto the spline.
    session.path_network = network
    session.path_record = network.record(session.pixel_size_um) if network is not None else None
    if network is not None:
        session.tracks_df = path1d.project_tracks(session.tracks_df, network, session.regions)
        if not path1d.has_path_columns(session.tracks_df):  # every track in a region set to 2D
            session.path_network = session.path_record = None
    return session


@thread_worker(start_thread=False, ignore_errors=True)
def _path_enhance_worker(image_path: Path, settings: path1d.PathSettings) -> path1d.PathEnhancement:
    """The path image read and thresholded (`path1d.enhance_path_image`): the slow part of tracing it."""
    return path1d.enhance_path_image(path1d.load_path_image(image_path), settings)
