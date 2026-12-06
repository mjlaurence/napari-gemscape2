"""The Detect tab's regions controls: which painted Labels layer restricts
and labels a run, and what each of its labels means.

A region is one label value on a napari Labels layer (see
`napari_gemscape2.regions`). Painting is napari's own job -- brush, fill,
polygon and eraser on the layer -- and this panel adds what the image
can't hold by itself: a name per label (its class), edited in a small
table that follows the layer as it is painted (`_on_layer_painted`,
debounced). Every pixel belongs to one label, so a nucleus painted over
its cell is cut out of that cell without anything else to do.

The `Regions` table is kept on the layer itself
(`layer.metadata["regions"]`), so it follows the layer through renames,
switching layers in the picker, and a bundle reload (`viewer.show_result`
puts it back there).

The table is the layer's label list: selecting a row paints with that
label, "+" reserves the next free label and switches to the paint tool,
and "-" (or Delete) erases the selected label's pixels -- through the
layer's undo history -- and drops its row. A label painted any other way
(napari's own label spinbox, say) turns up as `region <label>`, to be
renamed in its row. Names may repeat: each label is still its own
region, and a name pools them as one class.

A layer given a name of its own in napari's layer list ("cell body") names
its regions too (`name_default_regions`): every region still carrying its
`region <label>` placeholder takes the layer's name, now and as it is
painted. Renaming the layer used to leave the regions as "region 1", which
is the name a batch, and its results folder, then went by. A name typed in
the table always wins; the layer's own default names ("regions",
"Labels") name nothing.

Like `params_panel`, this stays viewer-agnostic: `ExperimentListWidget`
fills the layer picker (`set_layer_choices`), creates new layers on
`newLayerRequested`, and hands the chosen layer back with `set_layer`.
`regionsEdited` tells it the regions changed -- painted, erased or
renamed -- so it can save the movie's mask.

"restrict to 1D", beside "restrict to regions", analyzes diffusion along a
path (`napari_gemscape2.path1d`): it asks the host for a second image, the
path the particles move along (`pathImageRequested`), and the regions
painted over the dendrite on it are then both what detection is
restricted to and where the spline is traced. Switching it on switches
"restrict to regions" on too. Its rows hold the path image's name, the
tracer (skeleton or centre line, `path1d.PathSettings.tracer`), the
settings worth reaching for with it (`path_settings`) and a status line;
`oneDToggled` and `pathSettingsChanged` tell the host, and "Fit"
(`refitRequested`) has it trace and save the spline.

With "restrict to 1D" on, the table gains a last column, "1D"/"2D" per
row: a region set to 2D (a cell body beside its dendrites, say) is
detected and linked like the rest but kept off the path -- no spline is
traced in it, and its tracks are analyzed in 2D (`Region.two_d`). The
choice belongs to the name, as the bundle does: every row of one name
shows and sets the same one, and a row renamed to a name already in use
takes that name's.
"""

from __future__ import annotations

import re
from dataclasses import replace
from typing import Optional

import numpy as np
from qtpy.QtCore import Qt, QTimer, Signal
from qtpy.QtGui import QColor
from qtpy.QtWidgets import (
    QAbstractItemView,
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QPushButton,
    QSizePolicy,
    QSpinBox,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from napari_gemscape2.path1d import PathSettings
from napari_gemscape2.regions import Region, Regions, default_class, present_labels, sync_table

METADATA_KEY = "regions"


# Names a Labels layer gets without being named: the app's ("regions", "regions 2") and napari's ("Labels",
# "Labels [1]").
_UNNAMED_LAYER = re.compile(r"^(regions|labels)(\s*\[?\d+\]?)?$", re.IGNORECASE)


def layer_class_name(layer) -> Optional[str]:
    """The region name a Labels layer's own name gives its regions, or None
    for a layer still under a default name."""
    name = str(getattr(layer, "name", "") or "").strip()
    return None if not name or _UNNAMED_LAYER.match(name) else name


def name_default_regions(layer, regions: Regions) -> bool:
    """Give each region of `regions` (the table of `layer`) that still has
    its `region <label>` placeholder the layer's name, if it has one of its
    own (`layer_class_name`). Returns whether any was renamed."""
    name = layer_class_name(layer)
    if name is None:
        return False
    changed = False
    for label, region in regions.table.items():
        if region.class_ == default_class(label):
            region.class_ = name
            changed = True
    return changed


def layer_regions(layer) -> Regions:
    """The `Regions` table a Labels layer carries, created if missing."""
    regions = layer.metadata.get(METADATA_KEY)
    if not isinstance(regions, Regions):
        regions = Regions()
        layer.metadata[METADATA_KEY] = regions
    return regions


class _RegionsTable(QTableWidget):
    """The label table, with Delete/Backspace asking to remove the
    selected row."""

    removeRequested = Signal()

    def keyPressEvent(self, event) -> None:
        if event.key() in (Qt.Key.Key_Delete, Qt.Key.Key_Backspace):
            self.removeRequested.emit()
            return
        super().keyPressEvent(event)


class RegionsPanel(QWidget):
    newLayerRequested = Signal()
    layerChosen = Signal(str)
    regionsEdited = Signal()
    # "restrict to 1D": switched on or off by the user, the "Path image…"
    # button, the spline settings edited, and "Fit" pressed.
    oneDToggled = Signal(bool)
    pathImageRequested = Signal()
    pathSettingsChanged = Signal()
    refitRequested = Signal()

    def __init__(self) -> None:
        super().__init__()
        self._layer = None
        self._shown_labels: list[int] = []
        # Each row's 1D/2D as shown before its name was last edited (`_set_class`).
        self._own_two_d: dict[int, bool] = {}
        self._refresh_timer = QTimer(self)
        self._refresh_timer.setSingleShot(True)
        self._refresh_timer.setInterval(150)
        self._refresh_timer.timeout.connect(self.refresh)

        self.use_mask = QCheckBox("restrict to regions")
        self.use_mask.setToolTip(
            "Only place emitters on painted pixels of the regions layer\n"
            "(spotsolve's roi argument), and label each detection with the\n"
            "region it fell in (region and region_class columns).\n"
            "Tracking links each region on its own, so no track crosses a\n"
            "boundary, with link parameters fitted per class. Check it to show\n"
            "the regions layer picker and table."
        )
        self.use_1d = QCheckBox("restrict to 1D")
        self.use_1d.setToolTip(
            "Diffusion along a path. Asks for a second image of the path the particles\n"
            "move along (a dendrite's red channel), from the movie's folder; paint the\n"
            "dendrite over on the regions layer. Detection is restricted to the painted\n"
            "regions, a spline is traced along the dendrite within them and saved with the\n"
            "mask, and each track is projected onto it: the diffusion analysis is then 1D,\n"
            "along the path, and the saved results carry kymographs of every segment."
        )
        self.use_1d.toggled.connect(self._on_1d_toggled)
        self.path_label = QLabel("no path image")
        self.path_label.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        self.path_button = QPushButton("Path image…")
        self.path_button.setToolTip("Choose the image the path is traced on (opens in the movie's folder).")
        self.path_button.clicked.connect(self.pathImageRequested.emit)
        self.tracer_box = QComboBox()
        self.tracer_box.addItem("skeleton", "skeleton")
        self.tracer_box.addItem("centre line", "centerline")
        self.tracer_box.setToolTip(
            "skeleton: the dendrite thinned to a graph of branches and junctions, short gaps\n"
            "bridged, each strand centred on a Gaussian fitted across the dendrite.\n"
            "centre line: strip centroids along each piece's longer axis and a smoothing\n"
            "spline (gems_pvddendrites_workflow.py)."
        )
        self.bridge_box = QDoubleSpinBox()
        self.bridge_box.setRange(0.0, 500.0)
        self.bridge_box.setDecimals(0)
        self.bridge_box.setSingleStep(10.0)
        self.bridge_box.setToolTip(
            "The longest gap in the thresholded dendrite bridged (px); 0 bridges none.\n"
            "A gap is bridged only along a straight, bright route that continues the pieces\n"
            "either side; bridged stretches are drawn orange on the splines layer."
        )
        self.smoothing_box = QDoubleSpinBox()
        self.smoothing_box.setRange(0.0, 1.0e6)
        self.smoothing_box.setDecimals(0)
        self.smoothing_box.setSingleStep(50.0)
        self.smoothing_box.setToolTip("The spline's smoothing (scipy splprep's s): higher is smoother.")
        self.gap_box = QDoubleSpinBox()
        self.gap_box.setRange(0.1, 50.0)
        self.gap_box.setDecimals(1)
        self.gap_box.setSingleStep(0.5)
        self.gap_box.setToolTip(
            "The spline is cut where it strays farther than this (px) from the\n"
            "thresholded dendrite: a gap in the dendrite splits it into segments."
        )
        self.band_box = QSpinBox()
        self.band_box.setRange(1, 41)
        self.band_box.setToolTip("Kymographs: the brightest pixel across a band this wide (px) around the spline.")
        self.fit_button = QPushButton("Fit")
        self.fit_button.setToolTip(
            "Trace the spline on the regions as painted now, with these settings. Painting\n"
            "and editing the settings only mark it out of date (dimmed), so painting is not\n"
            "held up; Detect traces it too, on the mask as it is then."
        )
        self.fit_button.clicked.connect(self.refitRequested.emit)
        self.path_status = QLabel("")
        self.path_status.setWordWrap(True)
        self.path_status.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        self.path_status.setStyleSheet("color: gray; font-size: 11px;")
        self._path_settings = PathSettings()
        self.set_path_settings(self._path_settings)
        for box in (self.smoothing_box, self.gap_box, self.band_box, self.bridge_box):
            box.valueChanged.connect(self.pathSettingsChanged.emit)
        self.tracer_box.currentIndexChanged.connect(self._on_tracer_changed)

        self.layer_picker = QComboBox()
        self.layer_picker.setToolTip(
            "Which Labels layer holds the regions (one is used per run). Picking one\n"
            "selects it in napari's layer list, ready to paint; selecting a Labels\n"
            "layer there picks it here. For several kinds of region (primary and\n"
            "secondary dendrites, say), paint them on one layer with \"+\"."
        )
        self.layer_picker.currentTextChanged.connect(self._on_picker_changed)
        self.new_layer_button = QPushButton("New layer")
        self.new_layer_button.setToolTip(
            "Add an empty 2D Labels layer the size of a frame, with the paint\n"
            "tool active -- 2D so the regions show on every frame."
        )
        self.new_layer_button.clicked.connect(self.newLayerRequested.emit)

        self.add_button = QPushButton("+")
        self.add_button.setToolTip(
            "Paint with the next free label, as a new region to name in its row --\n"
            "e.g. primary and secondary dendrites on one layer, each its own region\n"
            "(its own results folder, and in 1D its own spline segments)."
        )
        self.add_button.clicked.connect(self._add_region)
        self.remove_button = QPushButton("\u2212")
        self.remove_button.setToolTip(
            "Erase the selected label's pixels and drop its row (Delete in\n"
            "the table does the same; Ctrl-Z on the layer brings the pixels back)."
        )
        self.remove_button.clicked.connect(self._remove_selected)

        self.table = _RegionsTable(0, 4)
        self.table.setHorizontalHeaderLabels(["", "label", "name", "dim"])
        self.table.horizontalHeaderItem(3).setToolTip(
            "With \"restrict to 1D\": analyze this region along the path (1D), or\n"
            "in 2D -- no spline traced in it, its tracks left as they are. Set per\n"
            "name: every region of one name is analyzed the same way."
        )
        self.table.verticalHeader().setVisible(False)
        self.table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.table.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        self.table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        header = self.table.horizontalHeader()
        header.setSectionResizeMode(0, QHeaderView.ResizeMode.ResizeToContents)
        header.setSectionResizeMode(1, QHeaderView.ResizeMode.ResizeToContents)
        header.setSectionResizeMode(2, QHeaderView.ResizeMode.Stretch)
        header.setSectionResizeMode(3, QHeaderView.ResizeMode.ResizeToContents)
        self.table.setMaximumHeight(8 * self.table.fontMetrics().height() + 24)
        self.table.itemSelectionChanged.connect(self._on_row_selected)
        self.table.removeRequested.connect(self._remove_selected)

        # Two short rows rather than one: checkbox + picker + button side
        # by side set the whole Detect page's minimum width.
        top = QHBoxLayout()
        top.setContentsMargins(0, 0, 0, 0)
        top.addWidget(self.layer_picker, 1)
        top.addWidget(self.new_layer_button)
        buttons = QHBoxLayout()
        buttons.setContentsMargins(0, 0, 0, 0)
        buttons.addWidget(self.add_button)
        buttons.addWidget(self.remove_button)
        buttons.addStretch()
        # Everything under the checkbox folds away while it is off: a run
        # without regions has no use for the picker or the table.
        self._body = QWidget()
        body = QVBoxLayout(self._body)
        body.setContentsMargins(0, 0, 0, 0)
        body.setSpacing(2)
        body.addLayout(top)
        body.addLayout(buttons)
        body.addWidget(self.table)
        # The 1D row: the path image, then the spline's settings.
        self._path_body = QWidget()
        path_layout = QVBoxLayout(self._path_body)
        path_layout.setContentsMargins(0, 0, 0, 0)
        path_layout.setSpacing(2)
        image_row = QHBoxLayout()
        image_row.setContentsMargins(0, 0, 0, 0)
        image_row.addWidget(self.path_label, 1)
        image_row.addWidget(self.path_button)
        tracer_row = QHBoxLayout()
        tracer_row.setContentsMargins(0, 0, 0, 0)
        tracer_row.addWidget(QLabel("tracer"))
        tracer_row.addWidget(self.tracer_box)
        tracer_row.addWidget(self.fit_button)
        tracer_row.addStretch()
        spline_row = QHBoxLayout()
        spline_row.setContentsMargins(0, 0, 0, 0)
        self._tracer_labels = {}
        for text, box in (("bridge ≤ px", self.bridge_box), ("smooth", self.smoothing_box), ("gap px", self.gap_box),
                          ("band px", self.band_box)):
            label = QLabel(text)
            self._tracer_labels[box] = label
            spline_row.addWidget(label)
            spline_row.addWidget(box)
        spline_row.addStretch()
        path_layout.addLayout(image_row)
        path_layout.addLayout(tracer_row)
        path_layout.addLayout(spline_row)
        path_layout.addWidget(self.path_status)
        checks = QHBoxLayout()
        checks.setContentsMargins(0, 0, 0, 0)
        checks.addWidget(self.use_mask)
        checks.addWidget(self.use_1d)
        checks.addStretch()
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(2)
        layout.addLayout(checks)
        layout.addWidget(self._path_body)
        layout.addWidget(self._body)
        self.use_mask.toggled.connect(self._on_mask_toggled)
        self._show_tracer_boxes()
        self._sync_enabled()

    # -- what the host reads --

    def get_use_mask(self) -> bool:
        return self.use_mask.isChecked()

    def set_use_mask(self, enabled: bool) -> None:
        self.use_mask.setChecked(enabled)

    # -- restrict to 1D --

    def get_use_1d(self) -> bool:
        return self.use_1d.isChecked()

    def set_use_1d(self, enabled: bool) -> None:
        """Set "restrict to 1D" without telling the host (`oneDToggled` is the user's switch); on also
        switches "restrict to regions" on."""
        blocked = self.use_1d.blockSignals(True)
        self.use_1d.setChecked(enabled)
        self.use_1d.blockSignals(blocked)
        if enabled:
            self.use_mask.setChecked(True)
        self._sync_enabled()

    def path_settings(self) -> PathSettings:
        """The spline settings: the boxes' values over the rest of the movie's saved ones."""
        settings = PathSettings.from_record(self._path_settings.record())
        settings.tracer = str(self.tracer_box.currentData())
        settings.max_bridge_px = float(self.bridge_box.value())
        settings.spline_smoothing = float(self.smoothing_box.value())
        settings.gap_threshold_px = float(self.gap_box.value())
        settings.kymograph_band_px = int(self.band_box.value())
        return settings

    def set_path_settings(self, settings: PathSettings) -> None:
        self._path_settings = PathSettings.from_record(settings.record())
        for box, value in ((self.smoothing_box, settings.spline_smoothing), (self.gap_box, settings.gap_threshold_px),
                           (self.band_box, settings.kymograph_band_px), (self.bridge_box, settings.max_bridge_px)):
            blocked = box.blockSignals(True)
            box.setValue(value)
            box.blockSignals(blocked)
        blocked = self.tracer_box.blockSignals(True)
        self.tracer_box.setCurrentIndex(max(self.tracer_box.findData(settings.tracer), 0))
        self.tracer_box.blockSignals(blocked)
        self._show_tracer_boxes()

    def _show_tracer_boxes(self) -> None:
        """Only the boxes the chosen tracer reads: the bridge for the skeleton, smoothing and gap for the
        centre line."""
        skeleton = self.tracer_box.currentData() == "skeleton"
        labels = getattr(self, "_tracer_labels", {})  # not yet made while __init__ sets the defaults
        for box, visible in ((self.bridge_box, skeleton), (self.smoothing_box, not skeleton),
                             (self.gap_box, not skeleton)):
            box.setVisible(visible)
            if box in labels:
                labels[box].setVisible(visible)

    def _on_tracer_changed(self) -> None:
        self._show_tracer_boxes()
        self.pathSettingsChanged.emit()

    def set_path_image(self, path) -> None:
        """Name the path image in the 1D row (None: none chosen)."""
        if path is None:
            self.path_label.setText("no path image")
            self.path_label.setToolTip("")
        else:
            self.path_label.setText(f"path: {path.name}")
            self.path_label.setToolTip(str(path))

    def set_path_status(self, text: str, level: str = "neutral") -> None:
        color = {"error": "#ef4444", "caution": "#f59e0b", "ok": "#22c55e"}.get(level, "gray")
        self.path_status.setStyleSheet(f"color: {color}; font-size: 11px;")
        self.path_status.setText(text)

    def _on_1d_toggled(self, enabled: bool) -> None:
        if enabled and not self.use_mask.isChecked():
            self.use_mask.setChecked(True)
        self._sync_enabled()
        self.oneDToggled.emit(enabled)

    def _on_mask_toggled(self, enabled: bool) -> None:
        # 1D is within regions: without them it goes off too.
        if not enabled and self.use_1d.isChecked():
            self.use_1d.setChecked(False)
        self._sync_enabled()

    def layer_name(self) -> Optional[str]:
        return self.layer_picker.currentText() or None

    def layer(self):
        return self._layer

    def regions(self) -> Optional[Regions]:
        """A copy of the current layer's table, synced to what is painted,
        with the layer's name on any region not named otherwise.

        A copy, so the layer's own table is left as it is: syncing drops a
        row named before anything was painted with its label (via "+"),
        and the mask's autosave reads this between the naming and the
        painting -- the name would be lost, the label painted afterwards
        coming back as "region 1" while its row still showed the name."""
        if self._layer is None:
            return None
        live = layer_regions(self._layer)
        regions = Regions(table={label: replace(region) for label, region in live.table.items()})
        sync_table(np.asarray(self._layer.data), regions)
        name_default_regions(self._layer, regions)
        return regions

    # -- what the host sets --

    def set_layer_choices(self, names: list[str], current: Optional[str]) -> None:
        """Replace the picker's entries with the viewer's Labels layer
        names, selecting `current` (or the first, if it's gone)."""
        blocked = self.layer_picker.blockSignals(True)
        self.layer_picker.clear()
        self.layer_picker.addItems(names)
        if current in names:
            self.layer_picker.setCurrentText(current)
        self.layer_picker.blockSignals(blocked)
        self._sync_enabled()

    def set_layer(self, layer) -> None:
        """Follow `layer` (a napari Labels layer, or None): its paint and
        data events refresh the table."""
        if layer is self._layer:
            self.refresh()
            return
        if self._layer is not None:
            for emitter in self._layer_emitters(self._layer):
                emitter.disconnect(self._on_layer_painted)
            self._layer.events.name.disconnect(self._on_layer_renamed)
        self._layer = layer
        if layer is not None:
            layer_regions(layer)
            for emitter in self._layer_emitters(layer):
                emitter.connect(self._on_layer_painted)
            layer.events.name.connect(self._on_layer_renamed)
        self.refresh(force=True)

    @staticmethod
    def _layer_emitters(layer) -> list:
        return [getattr(layer.events, name) for name in ("paint", "data") if hasattr(layer.events, name)]

    # -- table --

    def _on_layer_painted(self, event=None) -> None:
        self._refresh_timer.start()
        self.regionsEdited.emit()

    def _on_layer_renamed(self, event=None) -> None:
        """The layer was renamed in napari's layer list: its unnamed regions
        take the name (`name_default_regions`, in `refresh`), and the mask
        is saved."""
        self.refresh()

    def refresh(self, force: bool = False) -> None:
        """Rebuild the table from the layer: one row per painted label,
        plus the label about to be painted if "+" reserved it. Skipped
        when those labels are unchanged, unless `force`."""
        self._sync_enabled()
        layer = self._layer
        if layer is None:
            self._shown_labels = []
            self.table.setRowCount(0)
            return
        data = np.asarray(layer.data)
        regions = layer_regions(layer)
        pending = int(layer.selected_label)
        reserved = regions.table.get(pending)
        sync_table(data, regions)
        # Whoever calls first after the layer is renamed (the host follows
        # renames too) names the regions, so the rebuild and the save are
        # decided here rather than in `_on_layer_renamed`.
        renamed = name_default_regions(layer, regions)
        if reserved is not None and pending not in regions.table:
            regions.table[pending] = reserved  # reserved, not painted yet
        shown = sorted(set(present_labels(data)) | ({pending} if reserved else set()))
        if renamed:
            self.regionsEdited.emit()
        if shown == self._shown_labels and not force and not renamed:
            return
        self._shown_labels = shown
        blocked = self.table.blockSignals(True)
        self.table.setRowCount(len(shown))
        for row, label in enumerate(shown):
            region = regions.table[label]
            swatch = QTableWidgetItem()
            swatch.setBackground(self._label_color(label))
            self.table.setItem(row, 0, swatch)
            self.table.setItem(row, 1, QTableWidgetItem(str(label)))
            # Editable, offering the names already in use, so a repeated
            # name is picked rather than retyped.
            combo = QComboBox()
            combo.setEditable(True)
            combo.setInsertPolicy(QComboBox.InsertPolicy.NoInsert)
            combo.addItems(regions.class_names())
            combo.setCurrentText(region.class_)
            combo.currentTextChanged.connect(lambda text, label=label: self._set_class(label, text))
            combo.lineEdit().editingFinished.connect(self._refresh_name_choices)
            self.table.setCellWidget(row, 2, combo)
            self._own_two_d[label] = regions.is_two_d(region.class_)
            self.table.setCellWidget(row, 3, self._dims_box(label, self._own_two_d[label]))
            if label == pending:
                self.table.selectRow(row)
        self.table.blockSignals(blocked)

    def _label_color(self, label: int) -> QColor:
        try:
            rgba = np.asarray(self._layer.colormap.map(np.array([label]))).reshape(-1)[:4]
            return QColor.fromRgbF(*[float(c) for c in rgba])
        except Exception:
            return QColor(Qt.GlobalColor.transparent)

    def _selected_label(self) -> Optional[int]:
        rows = self.table.selectionModel().selectedRows()
        if not rows:
            return None
        return self._shown_labels[rows[0].row()]

    def _on_row_selected(self) -> None:
        label = self._selected_label()
        if label is not None and self._layer is not None:
            self._layer.selected_label = label

    def _set_class(self, label: int, name: str) -> None:
        name = name.strip()
        if name and self._layer is not None and label in layer_regions(self._layer).table:
            table = layer_regions(self._layer).table
            region = table[label]
            # Joining a name already in use takes its 1D/2D, so one name is never both.
            # Typing passes through other names on the way, so a name of its own gives the row back its own.
            others = [r for other, r in table.items() if other != label and r.class_ == name]
            own = self._own_two_d.setdefault(label, region.two_d)
            region.two_d = any(r.two_d for r in others) if others else own
            region.class_ = name
            self._sync_dims_boxes()
            self.regionsEdited.emit()

    # -- 1D / 2D per region --

    def _dims_box(self, label: int, two_d: bool) -> QComboBox:
        box = QComboBox()
        box.addItem("1D", False)
        box.addItem("2D", True)
        box.setCurrentIndex(1 if two_d else 0)
        box.setToolTip(
            "1D: analyzed along the path traced in this region.\n"
            "2D: no spline traced here; its tracks are analyzed in 2D."
        )
        box.currentIndexChanged.connect(lambda _index, label=label, box=box: self._set_two_d(label, box.currentData()))
        return box

    def _set_two_d(self, label: int, two_d: bool) -> None:
        if self._layer is None:
            return
        regions = layer_regions(self._layer)
        region = regions.table.get(label)
        if region is None:
            return
        regions.set_two_d(region.class_, bool(two_d))
        for other, r in regions.table.items():
            if r.class_ == region.class_:
                self._own_two_d[other] = bool(two_d)
        self._sync_dims_boxes()
        self.regionsEdited.emit()

    def _sync_dims_boxes(self) -> None:
        """Show every row its name's 1D/2D, after one row changed it (or its name)."""
        if self._layer is None:
            return
        regions = layer_regions(self._layer)
        for row, label in enumerate(self._shown_labels):
            box = self.table.cellWidget(row, 3)
            region = regions.table.get(label)
            if box is None or region is None:
                continue
            blocked = box.blockSignals(True)
            box.setCurrentIndex(1 if regions.is_two_d(region.class_) else 0)
            box.blockSignals(blocked)

    def two_d_classes(self) -> set[str]:
        """The names set to 2D in the current layer's table."""
        return layer_regions(self._layer).two_d_classes() if self._layer is not None else set()

    def _refresh_name_choices(self) -> None:
        """Offer every row the names in use now, after one was edited."""
        if self._layer is None:
            return
        names = layer_regions(self._layer).class_names()
        for row in range(self.table.rowCount()):
            combo = self.table.cellWidget(row, 2)
            if combo is None:
                continue
            blocked = combo.blockSignals(True)
            current = combo.currentText()
            combo.clear()
            combo.addItems(names)
            combo.setCurrentText(current)
            combo.blockSignals(blocked)

    # -- buttons --

    def _add_region(self) -> None:
        layer = self._layer
        if layer is None:
            return
        regions = layer_regions(layer)
        label = regions.next_label(np.asarray(layer.data))
        name = layer_class_name(layer) or default_class(label)
        regions.table[label] = Region(name, regions.is_two_d(name))
        layer.selected_label = label
        layer.mode = "paint"
        self.refresh(force=True)

    def _remove_selected(self) -> None:
        layer = self._layer
        label = self._selected_label()
        if layer is None or label is None:
            return
        row = self._shown_labels.index(label)
        layer_regions(layer).table.pop(label, None)
        # data_setitem, not a plain assignment: it goes on the layer's undo
        # history, and its paint event refreshes whatever else follows it.
        indices = np.nonzero(np.asarray(layer.data) == label)
        if indices[0].size:
            layer.data_setitem(indices, 0)
        self.refresh(force=True)
        # Stay put, so repeated Deletes walk down the list. The rebuild may
        # already have moved the selection there with signals blocked, so
        # the layer is told directly rather than through _on_row_selected.
        if self._shown_labels:
            row = min(row, len(self._shown_labels) - 1)
            self.table.selectRow(row)
            layer.selected_label = self._shown_labels[row]

    def _on_picker_changed(self, name: str) -> None:
        if name:
            self.layerChosen.emit(name)

    def _sync_enabled(self) -> None:
        self._body.setVisible(self.use_mask.isChecked())
        self._path_body.setVisible(self.use_1d.isChecked())
        # 1D or 2D per region only means something in a run along a path.
        self.table.setColumnHidden(3, not self.use_1d.isChecked())
        has_layer = self._layer is not None
        self.layer_picker.setEnabled(self.layer_picker.count() > 0)
        for widget in (self.add_button, self.remove_button, self.table):
            widget.setEnabled(has_layer)
