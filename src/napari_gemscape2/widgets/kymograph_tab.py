"""The diffusion widget's Kymograph tab: the first look at tracks along a path (`napari_gemscape2.path1d`).

A 1D run's Tracks layer carries its spline (the session's layer metadata `path_network`, or the bundle's
`splines.h5`), and the particle movie is the image under it. "Show" samples the movie along a segment --
the brightest pixel across a band around the spline, one row per frame -- and draws it with the tracks on
that segment over it, in a window whose toolbar saves the figure. "Save to bundle" rewrites the bundle's
`kymographs/` (a .tif and a .png per segment, and `kymographs.csv`), as saving the results already did.
For a 2D Tracks layer the tab says there is nothing to show.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Optional

import numpy as np
from napari.layers import Image
from qtkit.plot import PlotWindow
from qtpy.QtWidgets import (
    QCheckBox,
    QComboBox,
    QFormLayout,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QSpinBox,
    QVBoxLayout,
    QWidget,
)

from napari_gemscape2 import path1d
from napari_gemscape2.widgets.msd_widgets import fit_window_to_figure

if TYPE_CHECKING:
    from napari_gemscape2.widgets.diffusion_panel import DiffusionAnalysisWidget

ALL_SEGMENTS = "all segments"
# "all segments" draws at most this many, longest first.
MAX_PANELS = 8


class KymographTab(QWidget):
    def __init__(self, host: "DiffusionAnalysisWidget") -> None:
        super().__init__()
        self.host = host
        self._network: Optional[path1d.PathNetwork] = None
        self._window: Optional[PlotWindow] = None
        self._hint = QLabel(
            "For tracks along a path (\"restrict to 1D\" in the Detect tab): the particle movie sampled "
            "along each spline segment, time down, with the tracks drawn over it."
        )
        self._hint.setWordWrap(True)
        self._hint.setStyleSheet("color: gray;")
        self._segment = QComboBox()
        self._band = QSpinBox()
        self._band.setRange(1, 41)
        self._band.setValue(path1d.PathSettings().kymograph_band_px)
        self._band.setToolTip("The brightest pixel across a band this wide (px) around the spline.")
        self._tracks = QCheckBox("tracks")
        self._tracks.setChecked(True)
        self._tracks.setToolTip("Draw the tracks on each segment over it.")
        self._show_button = QPushButton("Show")
        self._show_button.clicked.connect(self._show)
        self._save_button = QPushButton("Save to bundle")
        self._save_button.setToolTip("Rewrite the bundle's kymographs/ with this band (a .tif and .png per segment).")
        self._save_button.clicked.connect(self._save)
        self._status = QLabel("")
        self._status.setWordWrap(True)

        form = QFormLayout()
        form.setContentsMargins(0, 0, 0, 0)
        form.addRow("segment", self._segment)
        band_row = QHBoxLayout()
        band_row.addWidget(self._band)
        band_row.addWidget(self._tracks)
        band_row.addStretch()
        form.addRow("band px", band_row)
        buttons = QHBoxLayout()
        buttons.addWidget(self._show_button)
        buttons.addWidget(self._save_button)
        buttons.addStretch()
        layout = QVBoxLayout(self)
        layout.setContentsMargins(6, 6, 6, 6)
        layout.addWidget(self._hint)
        layout.addLayout(form)
        layout.addLayout(buttons)
        layout.addWidget(self._status)
        layout.addStretch()
        self.reset()

    # -- what the host drives --

    def reset(self) -> None:
        self._network = None
        self._segment.clear()
        for widget in (self._segment, self._band, self._tracks, self._show_button, self._save_button):
            widget.setEnabled(False)
        self._status.setText("")
        if self._window is not None:
            self._window.hide()

    def refresh(self, layer=None) -> None:
        """Follow the loaded Tracks layer (`layer`, else the host's): its spline's segments in the picker."""
        layer = layer if layer is not None else getattr(self.host, "_tracks_layer", None)
        network = layer.metadata.get("path_network") if layer is not None else None
        result_dir = getattr(self.host, "_result_dir", None)
        if network is None and result_dir is not None:
            try:
                network = path1d.bundle_network(result_dir)
            except Exception:
                network = None
        tracks = getattr(self.host, "_tracks_df_px", None)
        if network is None or not network.segments or tracks is None or not path1d.has_path_columns(tracks):
            self.reset()
            if layer is not None:
                self._status.setText("these tracks are 2D -- no path to draw kymographs along")
            return
        current = self._segment.currentText()
        self._network = network
        self._band.setValue(int(network.settings.kymograph_band_px))
        self._segment.blockSignals(True)
        self._segment.clear()
        self._segment.addItem(ALL_SEGMENTS)
        for seg in network.segments:
            region = f" · {seg.region_class}" if seg.region_class else ""
            self._segment.addItem(f"segment {seg.segment_id}{region} · {seg.length_px:.0f} px", seg.segment_id)
        index = self._segment.findText(current)
        self._segment.setCurrentIndex(max(index, 0))
        self._segment.blockSignals(False)
        for widget in (self._segment, self._band, self._tracks, self._show_button):
            widget.setEnabled(True)
        self._save_button.setEnabled(result_dir is not None)
        n_on = tracks.filter(tracks["path_s_px"].is_not_null())["track_id"].n_unique()
        self._status.setText(f"{len(network)} segments · {n_on} tracks along them")

    # -- the movie and the figures --

    def _movie(self) -> Optional[np.ndarray]:
        """The particle movie: the viewer's (T, H, W) image the size of the spline's frame."""
        shape = self._network.frame_shape if self._network is not None else None
        for layer in self.host.viewer.layers:
            if not isinstance(layer, Image) or layer.data.ndim != 3:
                continue
            if shape is None or tuple(layer.data.shape[-2:]) == tuple(shape):
                return np.asarray(layer.data)
        return None

    def _segments(self) -> list[path1d.PathSegment]:
        segment_id = self._segment.currentData()
        if segment_id is None:
            return sorted(self._network.segments, key=lambda s: -s.length_px)[:MAX_PANELS]
        return [self._network.segment(int(segment_id))]

    def _show(self) -> None:
        if self._network is None:
            return
        movie = self._movie()
        if movie is None:
            self._status.setText("the particle movie is not in the viewer -- select its row in the experiment list")
            return
        segments = self._segments()
        tracks = self.host._tracks_df_px if self._tracks.isChecked() else None
        figure = kymographs_figure(
            movie, segments, tracks, self.host.pixel_size_um if self.host.units_known else None,
            self.host.dt_s if self.host.units_known else None, int(self._band.value()),
        )
        if self._window is None:
            self._window = PlotWindow("Kymographs", parent=self)
        fit_window_to_figure(self._window, figure)
        self._window.show_figure(figure)
        if self._segment.currentData() is None and len(self._network) > MAX_PANELS:
            self._status.setText(f"showing the {MAX_PANELS} longest of {len(self._network)} segments")

    def _save(self) -> None:
        result_dir = self.host._result_dir
        movie = self._movie()
        if self._network is None or result_dir is None or movie is None:
            self._status.setText("needs a saved bundle and its movie in the viewer")
            return
        try:
            index = path1d.write_kymographs(
                result_dir, movie, self._network, self.host._tracks_df_px,
                self.host.pixel_size_um if self.host.units_known else None,
                self.host.dt_s if self.host.units_known else None,
                title=result_dir.name, band_px=int(self._band.value()),
            )
        except Exception as exc:
            self._status.setText(f"could not save the kymographs: {exc}")
            return
        self._status.setText(f"saved {index.height} kymographs → {result_dir.name}/{path1d.KYMOGRAPH_DIRNAME}/")


def kymographs_figure(movie, segments, tracks, pixel_size_um, dt_s, band_px):
    """One panel per segment, stacked, each `path1d.kymograph_figure`'s drawing."""
    import polars as pl
    from matplotlib.figure import Figure

    sx, st = pixel_size_um or 1.0, dt_s or 1.0
    n = len(segments)
    fig = Figure(figsize=(7.5, min(2.0 + 2.6 * n, 18.0)), layout="constrained")
    axes = np.atleast_1d(fig.subplots(n, 1, squeeze=False)[:, 0])
    for ax, seg in zip(axes, segments):
        kymo = path1d.segment_kymograph(movie, seg, band_px)
        n_t, n_s = kymo.shape
        lo, hi = np.percentile(kymo, [1.0, 99.7])
        ax.imshow(kymo, cmap="gray", vmin=lo, vmax=hi if hi > lo else lo + 1, aspect="auto",
                  interpolation="nearest", extent=(-0.5 * sx, (n_s - 0.5) * sx, (n_t - 0.5) * st, -0.5 * st))
        if tracks is not None and path1d.has_path_columns(tracks):
            rows = tracks.filter(pl.col("path_segment") == seg.segment_id).sort("track_id", "frame")
            for (_tid,), track in rows.group_by("track_id", maintain_order=True):
                ax.plot(track["path_s_local_px"].to_numpy() * sx, track["frame"].to_numpy() * st, lw=0.8, alpha=0.8)
        ax.set_xlim(-0.5 * sx, (n_s - 0.5) * sx)
        ax.set_ylabel("time (s)" if dt_s else "frame", fontsize=8)
        region = f" · {seg.region_class}" if seg.region_class else ""
        unit = "µm" if pixel_size_um else "px"
        ax.set_title(f"segment {seg.segment_id}{region} · {seg.length_px * sx:.1f} {unit}", fontsize=8, loc="left")
        ax.tick_params(labelsize=7)
    axes[-1].set_xlabel("distance along path (µm)" if pixel_size_um else "distance along path (px)", fontsize=8)
    fig.suptitle(f"Kymographs · brightest pixel across {band_px} px", fontsize=9, x=0.01, ha="left")
    return fig
