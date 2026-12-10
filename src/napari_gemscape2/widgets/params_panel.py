"""Pipeline parameter form for the interactive Run action, laid out as
two tabbed pages -- **Detect** and **Track** -- each of which is a small
detect -> filter -> finalize flow of its own, the shape Imaris and
TrackMate use for spot detection:

    Detect:  Detect -> Filter -> Save
             (camera + PSF width + detection knobs, [Run detect], then
             histogram filters on what it found)
    Track:   Link -> Filter -> Save
             (linking knobs, [Run tracking], histogram filters on the
             tracks it linked, then [Save results])

Each arrow there is a page, not a scroll: within a tab the steps are a
`qtkit.StepPager` -- one step visible at a time, `‹`/`›` to leaf between them,
the title a menu to jump. The dock is narrow and short, only one step is
ever being tuned, and a stacked column put that step's Run button
off-screen as often as not. See `qtkit.StepPager` for why the height actually
shrinks (a stacked widget otherwise reserves its tallest page). Stage
completions leaf for you: `ExperimentListWidget` calls
`show_tab("Detect", "Filter")` when a detect run lands, and
`show_tab("Track", "Filter")` after linking. A new movie opens on the
Detect tab's first page, and each Save page ends with "Next movie"
(`nextMovieRequested`), so a folder can be worked through one movie at a
time without leafing back by hand.

The filters are `widgets/feature_filters.FeatureFilterPanel` in both
places, and neither deletes anything: a filter decides what the next stage
sees (linking, for the Detect tab's) and what the saved bundle keeps
(tracks.parquet, for the Track tab's), as the Track tab's flag exclusion
does for fits spotsolve flagged. `points.parquet` holds every detection
either way and `manifest.json` records the ranges, so what a run kept is
readable off the bundle afterwards.

**There is no calibration or preview step.** The PSF width (`sigma`) is a
setting on the Detect page: run detect on a few frames (the frame range),
read the `fit_sigma` histogram on the Filter page, adjust sigma, run
again. The distribution is on screen throughout, so a bimodal or ragged
width -- two focal planes, junk fitted as signal -- is seen rather than
averaged into one number. Fits cannot go narrower than `sigma`, so an
overestimated sigma shows as a pile-up at the histogram's low edge.

The camera is two numbers: `offset` and `gain`, the pixel variance per ADU
of light, which scales every likelihood ratio and standard error. The gain
box reads "auto" until it holds a number, and a run then estimates it from
the movie; its "Estimate" button (`estimateGainRequested`) measures it from
the current movie now, so the number is on screen and stays fixed across
runs. `PipelineParamsWidget.get_camera_kwargs` is the single source of
truth `ExperimentListWidget` forwards to every stage.

Above both tabs sits `_ImageInfoPanel`: a one-line readout of the
*image's own* metadata -- frame count, pixel size, frame interval -- over
a folded section holding where each value came from and two spinboxes
that override them. It is outside the tabs because those two numbers are
not a parameter of either stage: they are read off the file and
multiplied through everything both stages produce, and until this panel
existed they were applied without ever being shown. A missing one turns
the line red and unfolds the section, since `pipeline.load_session` will
refuse to run without it and the box to fix it is right there.

A note on units, since two different ones are in play: `sigma` is in
**pixels**, while `width` is a **multiple of sigma** (`spotsolve` reports
`sigma_ratio = fit_sigma / sigma`), so moving `sigma` moves the window with
it. The expert section prints the current px window under that row.

Each tab shows only the handful of knobs that matter for day-to-day
tuning; the rest collapse under a per-tab "Expert settings"
(`qtkit.CollapsibleSection`, collapsed by default). Tabs across stages and
pages within one keep the dock panel's height bounded to a single step
rather than to the whole form.

`spotsolve`'s detector has one threshold, the least probability that a
reported spot is real (`p_real`), and its linker one trade-off
(`switch_cost`, links against identity swaps) and a search radius it reads
from the movie unless given, so what's left to expose is the camera
(offset and gain), the PSF width, those numbers, and the "detector" choice: mixtures (several emitters per
window, the default) or single fits (one per window, faster for
well-separated spots), with mixtures' "motion blur" switch for exposures
long enough that emitters streak.

Each tab owns its stage's "Run" button and a one-line status label, wired
to `PipelineParamsWidget`'s `detectRequested`/`trackRequested`/
`saveRequested` signals -- `ExperimentListWidget` connects these to run
that single stage (via `pipeline.py`'s `run_detect_step`/`run_track_step`) against whatever the earlier stages
already produced, instead of always re-running the whole pipeline as one
atomic unit. The status labels are read-only; the widget calls
`set_detect_status`/`set_track_status` back with each
stage's result.

The Detect tab also exposes *scope* controls -- which frames and which
pixels get analyzed, not how -- kept in its core section since these are
exactly what make "explore one image incrementally" (this widget's whole
point, vs. blindly running a batch job) practical: a frame-range pair
(`get_frame_range`) and the regions controls (`regions_panel`, a
`widgets.regions_panel.RegionsPanel`): a "restrict to regions" checkbox,
the Labels layer the regions are painted on, and the table naming each
label's name (see `napari_gemscape2.regions`). The "cores" spinbox
(`get_n_threads`, under Expert) is `localize_stack`'s `n_threads`,
defaulted to every core (see `pipeline.run_detect_step`'s
docstring for why this speeds up even the interactively-watched run, not
just a headless batch).

This widget stays viewer-agnostic (no napari `Viewer` reference), so
`ExperimentListWidget` (which owns the viewer) is responsible for adding
a regions layer when asked, keeping the layer picker in step with the
viewer's Labels layers, and turning the chosen layer into the boolean
mask `spotsolve`'s `roi` argument expects and the labels each detection
is stamped with.
"""

from __future__ import annotations

import math
import os
from typing import Optional

import polars as pl
import spotsolve
from qtpy.QtCore import Signal
from qtpy.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QFormLayout,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QSpinBox,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)
from qtkit import CollapsibleSection, StepPager, double_spinbox, hline, note_label, style_status_label, wrapping_label

from napari_gemscape2 import units
from napari_gemscape2.io_formats import StackMetadata
from napari_gemscape2.pipeline import (
    DEFAULT_CAMERA_KWARGS,
    DEFAULT_DETECT_KWARGS,
    DEFAULT_EXCLUDE_FLAGS,
    SWITCH_COST,
    TRACK_METRIC_COLUMNS,
    FilterSpec,
    detect_track_params_from_manifest,
)
from napari_gemscape2.widgets.feature_filters import FeatureFilterPanel
from napari_gemscape2.widgets.regions_panel import RegionsPanel


# A dock this narrow has no room for a numeric field to claim more width
# than its digits need -- QFormLayout's default AllNonFixedFieldsGrow
# policy stretches every field to fill the row regardless, which is where
# most of the wasted width actually comes from. `_compact_form` turns that
# off; `_SPIN_WIDTH` caps each field at what its digits need so the label
# column isn't squeezed into wrapping.
_SPIN_WIDTH = 72
# Decimal spinboxes need more: napari's theme gives every spinbox wide +/-
# buttons, and at 72 px a value like "100.00" was clipped to "100.(".
_DSPIN_WIDTH = 104
_UNIT_SPIN_WIDTH = 140  # wide enough for a spinbox that also carries a unit suffix


def _compact_form(form: QFormLayout) -> QFormLayout:
    form.setFieldGrowthPolicy(QFormLayout.FieldGrowthPolicy.FieldsStayAtSizeHint)
    form.setHorizontalSpacing(6)
    form.setVerticalSpacing(2)
    return form


def _ispin(value: int, minimum: int, maximum: int, tooltip: str, width: int = _SPIN_WIDTH) -> QSpinBox:
    box = QSpinBox()
    box.setRange(minimum, maximum)
    box.setValue(value)
    box.setToolTip(tooltip)
    box.setMaximumWidth(width)
    return box


def _dspin(
    value: float,
    minimum: float,
    maximum: float,
    step: float,
    decimals: int,
    tooltip: str = "",
    suffix: str = "",
    width: Optional[int] = None,
) -> QDoubleSpinBox:
    box = double_spinbox(value, minimum, maximum, step, decimals, tooltip=tooltip, suffix=suffix)
    box.setMaximumWidth(width if width is not None else (_UNIT_SPIN_WIDTH if suffix else _DSPIN_WIDTH))
    return box


def _allow_wrapped_height(label: QLabel) -> QLabel:
    """Let a `qtkit.wrapping_label` claim the height its wrapped text
    actually needs.

    `wrapping_label` gives the label an `Ignored` horizontal policy so a
    long line can never widen the dock -- but a word-wrapped `QLabel`
    still reports its *unwrapped* single-line height as its size hint, so
    in a tight column the second and third wrapped lines are simply
    clipped. Turning on `heightForWidth` makes the layout ask how tall the
    text is at the width it was given, which is the whole point of
    wrapping it. Worth it only for the labels that genuinely run to
    several lines -- a file's metadata provenance, here."""
    policy = label.sizePolicy()
    policy.setHeightForWidth(True)
    label.setSizePolicy(policy)
    return label


def _expert_section(form: QFormLayout) -> CollapsibleSection:
    body = QWidget()
    body.setLayout(form)
    return CollapsibleSection("Expert settings", body)


def _run_row(button_text: str) -> tuple[QPushButton, QLabel, QHBoxLayout]:
    """A "Run <stage>" button + a status label sharing one row."""
    button = QPushButton(button_text)
    status = wrapping_label("")
    style_status_label(status)
    row = QHBoxLayout()
    row.setContentsMargins(0, 0, 0, 0)
    row.addWidget(button)
    row.addWidget(status, stretch=1)
    return button, status, row


def _save_page(button_text: str, tooltip: str) -> tuple[QPushButton, QLabel, QPushButton, QWidget]:
    """A stage's "Save" page: its save button (off until there is
    something to save) and status label, then "Next movie", as one page
    body held to the top. The pager hands its page the spare height, and
    without the closing stretch the save row sat halfway down an empty
    page."""
    button, status, row = _run_row(button_text)
    button.setEnabled(False)
    button.setToolTip(tooltip)
    next_button = QPushButton("Next movie ›")
    next_button.setEnabled(False)
    next_button.setToolTip(
        "Open the next movie in the list, on the Detect tab's first page,\n"
        "with these settings kept. Asks first if this one has unsaved results."
    )
    next_row = QHBoxLayout()
    next_row.setContentsMargins(0, 0, 0, 0)
    next_row.addWidget(next_button)
    next_row.addStretch()
    body = QWidget()
    layout = QVBoxLayout(body)
    layout.setContentsMargins(0, 0, 0, 0)
    layout.setSpacing(2)
    layout.addLayout(row)
    layout.addWidget(hline())
    layout.addLayout(next_row)
    layout.addStretch()
    return button, status, next_button, body


class _DetectTab(QWidget):
    """Three pages -- Detect, Filter, Save -- leafed through with the
    `qtkit.StepPager` header: the PSF width, the detector choice and its
    knobs plus scope and the Run button, then a filter stack over what it
    found (where `fit_sigma` is read to settle the PSF width), then Save.

    Core: `sigma`, the camera's `offset` and `gain` (with its "Estimate"
    button; read noise is measured from the background), the `detector` dropdown
    (mixtures or single fits) with mixtures' `motion_blur` checkbox,
    `p_real` -- the one threshold, the least probability that a reported
    spot is real, restated as a noise fraction underneath -- a frame range
    and the regions controls. Expert: `width`, the reported widths as a multiple of `sigma`
    (echoed in px), and the thread count."""

    runRequested = Signal()
    cancelRequested = Signal()
    filtersChanged = Signal()
    saveRequested = Signal()
    nextMovieRequested = Signal()
    estimateGainRequested = Signal()

    def __init__(self) -> None:
        super().__init__()
        self._running = False
        self.offset = _dspin(
            DEFAULT_CAMERA_KWARGS["offset"], 0.0, 1e6, 1.0, decimals=2,
            tooltip="Camera offset / baseline, ADU -- subtracted before fitting.",
        )
        # 0 is "auto": no gain given, so each run estimates one from its
        # movie. `Estimate` fills in a number instead.
        self.gain = _dspin(
            0.0, 0.0, 1e5, 0.1, decimals=3,
            tooltip="Camera gain: pixel variance per ADU of light above the offset --\n"
            "the conversion gain (ADU per photoelectron) times any excess-noise\n"
            "factor (2 for an EMCCD). It scales every detection test and\n"
            "localization error, so it should be right to about 10%.\n\n"
            "Take it from the camera's calibration, or press Estimate to measure\n"
            "it from this movie's bright spots. 'auto' estimates it at each run.",
        )
        self.gain.setSpecialValueText("auto")
        self.estimate_gain_button = QPushButton("Estimate")
        self.estimate_gain_button.setToolTip(
            "Measure the gain from the current movie (its frame range and\n"
            "regions), from the residuals of its bright spots. Without bright\n"
            "spots this is the background's variance per unit level, an\n"
            "upper bound."
        )
        self.estimate_gain_button.clicked.connect(self.estimateGainRequested.emit)
        gain_row = QHBoxLayout()
        gain_row.setContentsMargins(0, 0, 0, 0)
        gain_row.addWidget(self.gain)
        gain_row.addWidget(self.estimate_gain_button)
        gain_row.addStretch()
        d = DEFAULT_DETECT_KWARGS
        width_lo, width_hi = d["width"]

        # --- detector choice --------------------------------------------
        self.detector = QComboBox()
        self.detector.addItem("Mixtures", "mixtures")
        self.detector.addItem("Single", "single")
        self.detector.setToolTip(
            "Mixtures (default): several emitters per fit window, so a\n"
            "neighbour is fitted rather than biasing the spot. Right for\n"
            "crowded and sparse fields alike.\n\n"
            "Single: one emitter per window. Faster; use it only where spots\n"
            "are farther apart than about 6 sigma."
        )
        # Mixtures only: spotsolve ignores it for single fits, so it is
        # greyed out there.
        self.motion_blur = QCheckBox("motion blur")
        self.motion_blur.setChecked(bool(d["motion_blur"]))
        self.motion_blur.setToolTip(
            "Mixtures only. On: a close pair is reported as one elongated\n"
            "spot (flagged ELONGATED) unless two round spots fit better --\n"
            "for exposures long enough that a moving emitter streaks.\n\n"
            "Off (default): close pairs are resolved; right where emitters\n"
            "stay round within the exposure. Pairs closer than about\n"
            "2 sigma are merged when it is on."
        )
        self.detector.currentIndexChanged.connect(self._update_motion_blur)
        self._update_motion_blur()

        # --- PSF width ----------------------------------------------------
        self.sigma = _dspin(
            1.3, 0.3, 10.0, 0.1, decimals=3,
            tooltip="In-focus PSF sigma in PIXELS -- the width the search runs\n"
            "at. Each emitter still gets its own fitted width (fit_sigma);\n"
            "this sets where the search starts and what width is a\n"
            "multiple of.\n\n"
            "To settle it: run detect on a few frames, read the narrow,\n"
            "in-focus end of fit_sigma's main peak on the Filter page, set\n"
            "it here, run again. Fits can't go below sigma, so a pile-up at\n"
            "the histogram's low edge means sigma is set too high.",
        )
        self.sigma.valueChanged.connect(self._update_width_note)

        # --- detection knob --------------------------------------------
        # The detector's one threshold: the least probability that a
        # reported spot is real rather than noise, which spotsolve fits to
        # the movie's own detection scores. `_update_p_note` restates it as
        # the noise fraction it admits.
        self.p_real = _dspin(
            d["p_real"], 0.5, 0.999, 0.01, decimals=3,
            tooltip="Least probability that a reported spot is real rather than\n"
            "noise -- the detector's one threshold, fitted to each movie's\n"
            "own detection scores. Higher is stricter.\n\n"
            f"spotsolve's default: {spotsolve.P_REAL:g}.",
        )
        self._p_note = note_label("")
        self.p_real.valueChanged.connect(self._update_p_note)
        self._update_p_note()

        self.core_form = core_form = _compact_form(QFormLayout())
        core_form.setContentsMargins(0, 0, 0, 0)
        core_form.addRow("sigma (px)", self.sigma)
        core_form.addRow("detector", self.detector)
        core_form.addRow("", self.motion_blur)
        core_form.addRow("offset (ADU)", self.offset)
        core_form.addRow("gain (ADU²/ADU)", gain_row)
        core_form.addRow("P(real) at least", self.p_real)
        core_form.addRow(self._p_note)

        # What gets analyzed, not how -- kept in core (not expert) since
        # these are exactly the knobs that let one image be explored
        # incrementally (a few frames, painted regions) instead of always
        # committing to the whole stack. `set_frame_bounds` is called by
        # `ExperimentListWidget` once an image's frame count is known;
        # 0/0 means "process everything" (the common case, and the only
        # sane default before any image has been selected).
        self.frame_start = _ispin(0, 0, 1_000_000, tooltip="First frame to process (0-based).")
        self.frame_end = _ispin(
            0, 0, 1_000_000,
            tooltip="Frame to stop before (exclusive). 0 = through the last frame.",
        )
        self.frame_end.setSpecialValueText("last")
        frame_row = QHBoxLayout()
        frame_row.setContentsMargins(0, 0, 0, 0)
        frame_row.addWidget(QLabel("frames"))
        frame_row.addWidget(self.frame_start)
        frame_row.addWidget(QLabel("to"))
        frame_row.addWidget(self.frame_end)

        # How many native threads `localize_stack` hands frames to (both
        # the headless CLI and, chunked, the interactively-watched run --
        # see `pipeline.run_detect_step`'s docstring). Capped at the
        # machine's own core count; defaulting to it is what "use every
        # core" means without a spinbox arrow-key marathon to get there.
        cpu_count = os.cpu_count() or 1
        self.n_threads = _ispin(
            cpu_count, 1, cpu_count,
            tooltip="Worker threads the detector hands frames to.\n"
            "Defaults to every core on this machine. Lower it to leave some\n"
            "cores free for other work while a long run is going.",
        )
        frame_row.addStretch()

        self.regions_panel = RegionsPanel()

        # `width` is the range of reported widths, as a multiple of
        # `sigma`, not absolute pixels -- so `_update_width_note` prints
        # what it currently comes to in px.
        self.width_lo = _dspin(
            width_lo, 0.1, 10.0, 0.05, decimals=3,
            tooltip="Narrowest reported width, as a MULTIPLE OF SIGMA.",
        )
        self.width_hi = _dspin(
            width_hi, 0.1, 10.0, 0.05, decimals=3,
            tooltip="Widest reported width, as a MULTIPLE OF SIGMA (capped near 2).\n"
            "Wider light is fitted as out-of-focus background, not reported.\n"
            "Equal bounds fix every width.",
        )
        for box in (self.width_lo, self.width_hi):
            box.valueChanged.connect(self._update_width_note)

        width_row = QHBoxLayout()
        width_row.setContentsMargins(0, 0, 0, 0)
        width_row.addWidget(self.width_lo)
        width_row.addWidget(QLabel("to"))
        width_row.addWidget(self.width_hi)

        self._width_note = note_label("")
        self.expert_form = expert_form = _compact_form(QFormLayout())
        expert_form.setContentsMargins(0, 0, 0, 0)
        expert_form.addRow("width (× sigma)", width_row)
        expert_form.addRow(self._width_note)
        expert_form.addRow("cores", self.n_threads)
        self._update_width_note()

        self.run_button, self.status_label, run_row = _run_row("Run detect")
        self.run_button.clicked.connect(self._on_run_button_clicked)

        # --- filter -----------------------------------------------------
        self.filters = FeatureFilterPanel(
            noun="points",
            hint="Run detect (a few frames is enough) — then filter on what it found. "
            "fit_sigma's peak is the PSF width to set on the Detect page.",
        )
        self.filters.filtersChanged.connect(self.filtersChanged)

        # --- save (detections alone, independent of tracking) -----------
        self.save_button, self.save_status, self.next_button, save_body = _save_page(
            "Save detections",
            "Write points.parquet (every detection, unfiltered) and\n"
            "manifest.json alone -- usable as soon as detect has run, before\n"
            "tracking. Removes any tracks.parquet this bundle already had,\n"
            "since it was linked from whatever points.parquet said before.\n"
            "A run over several regions leaves the bundles of regions that\n"
            "already have saved tracks alone; Save results rewrites them.\n\n"
            "Nothing is written until you press this.",
        )
        self.save_button.clicked.connect(self.saveRequested.emit)
        self.next_button.clicked.connect(self.nextMovieRequested.emit)

        detect_body = QWidget()
        detect_layout = QVBoxLayout(detect_body)
        detect_layout.setContentsMargins(0, 0, 0, 0)
        detect_layout.setSpacing(2)
        detect_layout.addLayout(core_form)
        detect_layout.addWidget(hline())
        detect_layout.addLayout(frame_row)
        detect_layout.addWidget(self.regions_panel)
        detect_layout.addWidget(_expert_section(expert_form))
        detect_layout.addWidget(hline())
        detect_layout.addLayout(run_row)

        self.pager = StepPager()
        self.pager.add_page("Detect", detect_body)
        self.pager.add_page("Filter", self.filters)
        self.pager.add_page("Save", save_body)

        layout = QVBoxLayout()
        layout.setContentsMargins(4, 4, 4, 4)
        layout.setSpacing(4)
        layout.addWidget(self.pager)
        layout.addStretch()
        self.setLayout(layout)

    def show_step(self, title: str) -> None:
        self.pager.show_step(title)

    # -- PSF width ---------------------------------------------------------

    def _update_width_note(self) -> None:
        """Restate `width` in pixels at the current `sigma`."""
        sigma = self.sigma.value()
        self._width_note.setText(
            f"× sigma, not px: at sigma = {sigma:.3f} px emitters are reported at "
            f"{self.width_lo.value() * sigma:.2f}–{self.width_hi.value() * sigma:.2f} px."
        )

    def get_sigma(self) -> float:
        return self.sigma.value()

    # -- detect -----------------------------------------------------------

    def get_detector(self) -> str:
        return self.detector.currentData()

    def _update_motion_blur(self) -> None:
        self.motion_blur.setEnabled(self.get_detector() == "mixtures")

    def _update_p_note(self) -> None:
        """Restate `p_real` as the share of reported spots that may be
        noise."""
        self._p_note.setText(
            f"at most {1 - self.p_real.value():.1%} of reported spots expected "
            "to be noise; higher is stricter."
        )

    def _on_run_button_clicked(self) -> None:
        if self._running:
            self.cancelRequested.emit()
        else:
            self.runRequested.emit()

    def set_running(self, running: bool) -> None:
        """Repurposes the run button into a Cancel button for the duration
        of a run -- see `ExperimentListWidget._cancel_active_run` for what
        cancelling actually does (cooperative, not instant). Deliberately
        doesn't embed the running file's name in the button text: a QPushButton
        can't wrap, so an unbounded filename here would force the button --
        and the row/dock around it -- wider, same as the bug fixed on
        `ExperimentListWidget.progress_label`. The experiment list's own
        progress label already shows which file is running."""
        self._running = running
        self.run_button.setText("Run detect" if not running else "Cancel")
        self.run_button.setEnabled(True)
        if running:
            # A previous run may have left this label green/amber/red
            # (set_status's level) -- reset to neutral so in-flight
            # progress text doesn't read as a stale result.
            style_status_label(self.status_label)

    def set_status(self, text: str, level: str = "neutral") -> None:
        style_status_label(self.status_label, level)
        self.status_label.setText(text)

    def set_progress(self, done: int, total: int, stage: str) -> None:
        """Live frame-by-frame progress while a detect run is active --
        shown right next to the Run/Cancel button, since this row stays in
        view even when the dock's own progress bar has scrolled out of
        sight."""
        self.status_label.setText(f"{stage} -- {done}/{total}" if total else stage)

    def set_save_status(self, text: str, level: str = "neutral") -> None:
        style_status_label(self.save_status, level)
        self.save_status.setText(text)

    def set_save_enabled(self, enabled: bool) -> None:
        self.save_button.setEnabled(enabled)

    def set_frame_bounds(self, n_frames: int) -> None:
        """Called once an image's frame count is known -- clamps the
        frame-range spinboxes' maxima without disturbing
        values the user already chose (Qt clamps the current value down
        automatically if it now exceeds the new maximum)."""
        self.frame_start.setMaximum(max(n_frames - 1, 0))
        self.frame_end.setMaximum(n_frames)

    def get_frame_range(self) -> Optional[tuple[int, int]]:
        """`(start, end)`, or `None` for "whole stack" (both spinboxes at
        their default 0). `end` is passed through as entered -- including
        its `0`/"last" sentinel value -- rather than resolved here, where
        the frame count may not be known yet (a run started before the
        row's image finished loading on this widget). Resolving
        `end <= 0` into the real last frame is `pipeline._resolve_frame_
        range`'s job: it always has the actual stack length in hand."""
        start = self.frame_start.value()
        end = self.frame_end.value()
        if start == 0 and end == 0:
            return None
        return (start, end)

    def get_n_threads(self) -> int:
        return self.n_threads.value()

    def get_camera_kwargs(self) -> dict:
        gain = self.gain.value()
        return dict(offset=self.offset.value(), gain=gain if gain > 0 else None)

    def set_gain(self, gain: float) -> None:
        self.gain.setValue(gain)

    def set_estimating_gain(self, running: bool) -> None:
        self.estimate_gain_button.setEnabled(not running)
        self.estimate_gain_button.setText("Estimating…" if running else "Estimate")

    def get_detect_kwargs(self) -> dict:
        return dict(
            p_real=self.p_real.value(),
            width=(self.width_lo.value(), self.width_hi.value()),
            motion_blur=self.motion_blur.isChecked(),
        )


class _ImageInfoPanel(QWidget):
    """The image's own physical metadata: what the file says, and what to
    use instead when the file is wrong or silent.

    Two rows above the stage tabs, because these are not a parameter of
    either stage -- they are the scale everything both stages produce is
    expressed in:

      - a one-line summary that is always visible (frame count, pixel
        size, frame interval, each with its unit), coloured neutral /
        amber / red so a file with no calibration is obvious before a
        button is pressed rather than as a `ValueError` after one;
      - a folded "Image metadata" section holding the provenance (which
        metadata field each value was read from, plus whatever the reader
        flagged) and the two override spinboxes.

    Folded by default, because the overwhelmingly common case is a file
    that records both correctly and a user who never needs to think about
    it. It unfolds **itself** exactly when it is needed: when the file is
    missing one of the two, which is the one moment the panel is the next
    thing to interact with.

    The override is deliberately sticky across images: a folder is usually
    one acquisition session, so a pixel size typed for the first file is
    almost always right for its neighbours, and re-typing it per file
    would be its own source of error. It can never be silent about that,
    though -- while it is on, the summary line says `overridden` in amber
    and names what the file itself said, and `manifest.json` records the
    value as `given explicitly (file said: ...)`.

    The camera exposure sits beside them, with two differences. No stage
    here needs it, so a file that doesn't record it (every Andor Fusion
    .ims, for one) is amber, not red, and the section doesn't unfold for
    it; the diffusion analysis does need it -- its blur model -- and reads
    it off the layers (`viewer.layer_units_metadata`). And it is not
    behind the override checkbox: that switch replaces the pixel size and
    frame interval with the spinboxes' rounded values, which is the wrong
    price for supplying a number the file simply lacks. Typing an exposure
    is its own override, sticky across images like the other one, and
    undone by "Reset to file". "Not set" is its own state below 0 rather
    than 0 itself, since 0 is a real claim (an instantaneous exposure)
    that would bias D and z if it were only a default.
    """

    changed = Signal()

    # The exposure spinbox's "not set" value, shown as text: one step
    # below the smallest real exposure (0).
    _EXPOSURE_UNSET = -0.0001

    def __init__(self) -> None:
        super().__init__()
        self._metadata: Optional[StackMetadata] = None
        self._file_pixel_size_um: Optional[float] = None
        self._file_dt_s: Optional[float] = None
        self._file_exposure_s: Optional[float] = None
        # Whether the exposure box holds a value typed here (sticky, like
        # the override) rather than the file's own.
        self._exposure_typed = False
        # Where the values being displayed came from ("file", or "bundle"
        # for a saved result's recorded ones), kept so every line this
        # panel writes names the same thing the values actually are.
        self._source = "file"

        self._summary = _allow_wrapped_height(wrapping_label(""))
        style_status_label(self._summary)

        self._detail = _allow_wrapped_height(note_label(""))

        self._override = QCheckBox("use these values instead of the file's")
        self._override.setToolTip(
            "Analyze with the pixel size and frame interval below rather than\n"
            "with what the file records -- for an acquisition whose metadata is\n"
            "missing, or known to be wrong.\n\n"
            "Stays on when you move to another image, since a folder is usually\n"
            "one session; the line above says so while it is in force, and the\n"
            "saved manifest records the value as given explicitly."
        )
        self._override.toggled.connect(self._on_override_toggled)

        # Ranges wide enough for any light microscope: ~1 nm/px (a
        # simulated or upsampled image) to 100 um/px, and 1 us to an hour
        # per frame. Decimals are set for the small end, where the real
        # values live -- a 108 nm pixel is 0.108, and rounding it to two
        # decimals would be a 10% error in every physical column.
        self._pixel_size = _dspin(
            0.1, 0.0001, 100.0, 0.001, decimals=4, suffix=f" {units.UM}/px",
            tooltip="Pixel size at the sample. Everything physical is this number\n"
            "multiplied through: x_um, mean_step_um, and D as its square.",
        )
        self._dt = _dspin(
            0.03, 0.0001, 3600.0, 0.001, decimals=4, suffix=" s/frame",
            tooltip="Time between consecutive frames. Sets the MSD lag times, so D\n"
            "is inversely proportional to it.",
        )
        self._exposure = _dspin(
            self._EXPOSURE_UNSET, self._EXPOSURE_UNSET, 3600.0, 0.001, decimals=4, suffix=" s",
            tooltip="Camera exposure per frame -- how long the shutter is open, not\n"
            "the frame interval (which also counts readout/dead time).\n\n"
            "Only the diffusion analysis uses it: its MLE models the motion\n"
            "blur of a continuous exposure. Leaving it at 0 when the camera\n"
            "was really exposing for 20 ms biases D by about -25% and shifts\n"
            "the non-Brownian score z by +0.3 to +0.7 -- so 'not set' is kept\n"
            "distinct from 0, and the Diffusion panel asks for it.",
        )
        self._exposure.setSpecialValueText("not set")
        self._exposure.valueChanged.connect(self._on_exposure_changed)
        for box in (self._pixel_size, self._dt):
            box.valueChanged.connect(self._on_value_changed)

        self._reset = QPushButton("Reset to file")
        self._reset.setToolTip("Put the boxes back to what this file's own metadata says.")
        self._reset.clicked.connect(self._reset_to_file)

        form = _compact_form(QFormLayout())
        form.setContentsMargins(0, 0, 0, 0)
        form.addRow("pixel size", self._pixel_size)
        form.addRow("frame interval", self._dt)

        exposure_form = _compact_form(QFormLayout())
        exposure_form.setContentsMargins(0, 0, 0, 0)
        exposure_form.addRow("exposure", self._exposure)

        body = QWidget()
        body_layout = QVBoxLayout(body)
        body_layout.setContentsMargins(0, 0, 0, 0)
        body_layout.setSpacing(2)
        body_layout.addWidget(self._detail)
        body_layout.addWidget(hline())
        reset_row = QHBoxLayout()
        reset_row.setContentsMargins(0, 0, 0, 0)
        reset_row.addWidget(self._reset)
        reset_row.addStretch()

        body_layout.addLayout(exposure_form)
        body_layout.addWidget(self._override)
        body_layout.addLayout(form)
        body_layout.addLayout(reset_row)

        self._section = CollapsibleSection("Image metadata", body, expanded=False)

        layout = QVBoxLayout()
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(2)
        layout.addWidget(self._summary)
        layout.addWidget(self._section)
        self.setLayout(layout)
        self._sync_enabled()
        self.set_metadata(None)

    # -- what the file says ----------------------------------------------

    def set_metadata(
        self,
        metadata: Optional[StackMetadata],
        source: str = "file",
        pixel_size_um: Optional[float] = None,
        dt_s: Optional[float] = None,
        exposure_s: Optional[float] = None,
    ) -> None:
        """Show the values for the image now being worked on.

        `metadata` is a freshly-read file's (`io_formats.StackMetadata`).
        `source="bundle"` with explicit `pixel_size_um`/`dt_s` instead
        shows a saved bundle's recorded numbers -- which is what its
        tables are actually in, whether they came from the file or from an
        override at the time.
        """
        self._metadata = metadata
        self._source = source
        if metadata is not None:
            self._file_pixel_size_um = metadata.pixel_size_um
            self._file_dt_s = metadata.dt_s
            self._file_exposure_s = metadata.exposure_s
        else:
            self._file_pixel_size_um = pixel_size_um
            self._file_dt_s = dt_s
            self._file_exposure_s = exposure_s
        if not self._override.isChecked():
            self._load_file_values()
        self._refresh()

    def _load_file_values(self) -> None:
        """Park the spinboxes on the file's own values, so turning the
        override on starts from what the file said rather than from
        whatever was last typed for a different image."""
        for box, value in ((self._pixel_size, self._file_pixel_size_um), (self._dt, self._file_dt_s)):
            if value is None:
                continue
            blocked = box.blockSignals(True)
            box.setValue(float(value))
            box.blockSignals(blocked)
        # A typed exposure stays (see the class docstring); otherwise the
        # box follows the file, and one the file doesn't record goes back
        # to "not set" rather than to the last image's value.
        if self._exposure_typed:
            return
        blocked = self._exposure.blockSignals(True)
        self._exposure.setValue(
            self._file_exposure_s if self._file_exposure_s is not None else self._EXPOSURE_UNSET
        )
        self._exposure.blockSignals(blocked)

    # -- the override -----------------------------------------------------

    def pixel_size_um(self) -> Optional[float]:
        """The pixel size to analyze with, or None to use the file's."""
        return self._pixel_size.value() if self._override.isChecked() else None

    def dt_s(self) -> Optional[float]:
        return self._dt.value() if self._override.isChecked() else None

    def exposure_s(self) -> Optional[float]:
        """The exposure typed here, or None to use the file's."""
        return self._exposure.value() if self._exposure_typed else None

    def _on_override_toggled(self, checked: bool) -> None:
        if not checked:
            self._load_file_values()
        self._sync_enabled()
        self._refresh()
        self.changed.emit()

    def _on_value_changed(self, _value: float) -> None:
        if self._override.isChecked():
            self._refresh()
            self.changed.emit()

    def _on_exposure_changed(self, value: float) -> None:
        # Back to "not set" is not a typed value -- it means "use the
        # file's", which is what the box then shows again.
        self._exposure_typed = value >= 0
        if not self._exposure_typed:
            self._load_file_values()
        self._sync_enabled()
        self._refresh()
        self.changed.emit()

    def _reset_to_file(self) -> None:
        was_typed = self._exposure_typed
        self._exposure_typed = False
        self._load_file_values()
        self._sync_enabled()
        self._refresh()
        if self._override.isChecked() or was_typed:
            self.changed.emit()

    def _sync_enabled(self) -> None:
        overriding = self._override.isChecked()
        self._pixel_size.setEnabled(overriding)
        self._dt.setEnabled(overriding)
        self._reset.setEnabled((overriding and self._has_file_values()) or self._exposure_typed)

    def _has_file_values(self) -> bool:
        return (
            self._file_pixel_size_um is not None
            or self._file_dt_s is not None
            or self._file_exposure_s is not None
        )

    # -- display ----------------------------------------------------------

    def effective(self) -> tuple[Optional[float], Optional[float]]:
        """`(pixel_size_um, dt_s)` that a run would actually use: the
        override where it is in force, the file's otherwise, None where
        neither has one."""
        pixel = self.pixel_size_um()
        dt = self.dt_s()
        return (
            pixel if pixel is not None else self._file_pixel_size_um,
            dt if dt is not None else self._file_dt_s,
        )

    def effective_exposure_s(self) -> Optional[float]:
        """The exposure a run would record: the override's when it is in
        force and set, the file's otherwise, None where neither has one."""
        exposure = self.exposure_s()
        return exposure if exposure is not None else self._file_exposure_s

    def _refresh(self) -> None:
        if self._metadata is None and not self._has_file_values() and not self._override.isChecked():
            self._summary.setText("no image loaded")
            self._summary.setToolTip("")
            self._detail.setText("")
            style_status_label(self._summary)
            self._section.set_title("Image metadata")
            return

        pixel, dt = self.effective()
        exposure = self.effective_exposure_s()
        frames = f"{self._metadata.n_frames} {units.FRAMES} · " if self._metadata is not None else ""
        shown = " · ".join(
            (
                units.fmt_unit(pixel, units.UM + "/px") if pixel is not None else "pixel size ?",
                units.fmt_unit(dt, "s/frame") if dt is not None else "frame interval ?",
                f"exposure {units.fmt_unit(exposure, units.SECONDS)}"
                + (" (entered)" if self._exposure_typed else "")
                if exposure is not None
                else "exposure ?",
            )
        )
        missing = [
            name for name, value in (("pixel size", pixel), ("frame interval", dt)) if value is None
        ]
        notes = self._metadata.notes if self._metadata is not None else ()

        if self._override.isChecked():
            prefix = "overridden: "
            said = self._file_summary()
            if said:
                suffix = f" — {self._source} says {said}"
            elif self._metadata is not None:
                suffix = f" — {self._source} records neither"
            else:
                # Between images (the row's load is debounced) there is no
                # file to compare against yet; claiming it records nothing
                # would be a flash of something untrue.
                suffix = ""
            level = "caution"
        else:
            prefix = "from file: " if self._source == "file" else f"from saved {self._source}: "
            suffix = ""
            level = "neutral"
        if missing:
            suffix = f" — no {' or '.join(missing)}: set them below to run"
            level = "error"
        elif exposure is not None and dt is not None and exposure > dt:
            suffix = " — exposure is longer than the frame interval; check both"
            level = "error"
        elif exposure is None:
            # Not an error: detect and track don't need it. But the
            # diffusion analysis will ask, so say so while it is cheap.
            suffix = " — no exposure time: set it below before diffusion analysis"
            level = "caution"
        elif (
            self._exposure_typed
            and self._file_exposure_s is not None
            and self._file_exposure_s != exposure
        ):
            suffix = (
                f" — {self._source} says exposure "
                f"{units.fmt_unit(self._file_exposure_s, units.SECONDS)}"
            )
            level = "caution"
        elif notes and not self._override.isChecked():
            suffix = " — see the details below"
            level = "caution"

        style_status_label(self._summary, level)
        self._summary.setText(f"{prefix}{frames}{shown}{suffix}")
        if self._metadata is not None:
            self._summary.setToolTip(self._metadata.detail())
            self._detail.setText(self._metadata.provenance())
        else:
            self._summary.setToolTip("")
            self._detail.setText(
                f"Recorded in this {self._source}: {self._file_summary() or 'nothing'}."
            )
        self._section.set_title(
            "Image metadata — overridden" if self._override.isChecked() else "Image metadata"
        )
        # Unfold itself only to ask for something it needs: a file missing
        # a value cannot be analyzed until one is typed here, so the panel
        # opens on that and on nothing else. It is never folded back
        # automatically -- that would fight whoever opened it.
        if missing and not self._section.is_expanded():
            self._section.set_expanded(True)

    def _file_summary(self) -> str:
        parts = [
            units.fmt_unit(value, unit)
            for value, unit in (
                (self._file_pixel_size_um, units.UM + "/px"),
                (self._file_dt_s, "s/frame"),
            )
            if value is not None
        ]
        if self._file_exposure_s is not None:
            parts.append(f"exposure {units.fmt_unit(self._file_exposure_s, units.SECONDS)}")
        return " · ".join(parts)


# What each `spotsolve.FitFlag` means (spotsolve's
# docs/LOCALIZATION_QUALITY.md), as the Track tab's checkbox tooltips.
_FLAG_TOOLTIPS = {
    spotsolve.FitFlag.EDGE: "Three fitted sigmas extend beyond an image edge.",
    spotsolve.FitFlag.NOT_CONVERGED: "Final refinement did not meet its gradient tolerance.",
    spotsolve.FitFlag.STALLED: "The optimizer stopped without an acceptable step\n"
    "(also not converged).",
    spotsolve.FitFlag.COVARIANCE_UNAVAILABLE: "No positive finite variance for some parameter.\n"
    "Fits without a usable position error are never linked anyway.",
    spotsolve.FitFlag.AT_BOUND: "The fitted level, flux or position sits on an\n"
    "optimization bound.",
    spotsolve.FitFlag.ELONGATED: "One elongated spot (motion blur) rather than the\n"
    "close pair that tiled it; its width is the geometric mean of the axes.",
}


class _TrackingTab(QWidget):
    """Three pages -- Link, Filter, Save: the linker's settings and what
    to feed it, then a filter stack over the tracks it produced, then the
    save that finalizes the bundle.

    `spotsolve.link` scores each link between consecutive frames by the
    step density the track predicts from its own steps, against the cost
    of ending the track, which it reads from the movie. Two settings:

      - `search_radius` (px): how far it looks for a particle's next
        detection. "auto" (0, the default) reads it from the movie at each
        run (`spotsolve.search_radius`: next-frame against own-frame pair
        distances give the fastest diffusion the movie holds). It is soft
        -- within it, each track's own scale and the price of a wrong link
        decide -- so a value larger than needed costs little. A given one
        should be at least three times the fastest particles' rms step;
        the note under it restates it in µm and as that fastest D, and the
        status line after a run reports the radius used and the linked
        steps' rms.
      - `switch_cost`: the log odds a link must reach against ending the
        track there. A wrong link swaps two particles' identities, priced
        at exp(switch_cost) missed links: lower links more and swaps more.
        The status line reports the mean `link_p`, the share of links
        expected right, and the Filter page can cut on each track's
        `min_link_p`.

    What the linker is fed: one checkbox per `spotsolve.FitFlag`, each
    excluding the fits carrying it (by default AT_BOUND and ELONGATED,
    `pipeline.DEFAULT_EXCLUDE_FLAGS`: fits that are not one in-focus
    emitter; `pipeline.run_track_step` always drops fits with no usable
    position error regardless).

    `min_track_length` filters the final `tracks_df` (see
    `pipeline.run_track_step`) -- default 2 drops bare singletons (a
    length-1 "track" has no displacement of its own, so it's pure clutter
    downstream, not a meaningful trajectory). Linking is frame-to-frame
    only, so a missed detection ends a track rather than being bridged;
    that fragments trajectories instead of swapping identity, which is
    why this filter matters more here than with a gap-closing linker. It
    stays a spinbox rather than folding into the filter stack below
    because it is applied *inside* the link step -- it changes what
    `estimate_D_um2_s` and the resolvability check are computed over,
    which a post-hoc filter cannot.

    The filter stack is over `pipeline.track_metrics_df` -- one row per
    track, so "412 of 1893 tracks pass" means what it says. The same panel
    will take diffusionkit's per-track fit results (`D`, ...) once
    they've been computed onto the track table, which is the point of
    filtering per-track metrics here rather than per-vertex ones."""

    runRequested = Signal()
    saveRequested = Signal()
    nextMovieRequested = Signal()
    filtersChanged = Signal()

    def __init__(self) -> None:
        super().__init__()
        self.min_track_length = _ispin(
            2, 1, 10_000,
            tooltip="Drop tracks with fewer localizations than this from the final\n"
            "result. Counted in POINTS, not seconds: linking is frame-to-frame,\n"
            "so an n-point track spans n-1 intervals and its duration_s is\n"
            "(n-1) x dt. 1 = keep everything, including singletons.",
        )
        # 0 is "auto": read from the movie at each run.
        self.search_radius = _dspin(
            0.0, 0.0, 1000.0, 0.5, decimals=1,
            tooltip="How far, in PIXELS, the linker looks for a particle's next\n"
            "detection. 'auto' reads it from the movie at each run: the\n"
            "distances between detections in consecutive frames, against\n"
            "those within one frame, give the fastest diffusion the movie\n"
            "holds, and the radius is 1.5x three of its rms steps.\n\n"
            "It is soft: within it, each track's own step size and the price\n"
            "of a wrong link decide, so a larger value changes the links little.\n"
            "Give one to override -- at least 3x the rms step of the fastest\n"
            "particles of interest. The status line reports the radius used.",
        )
        self.search_radius.setSpecialValueText("auto")
        self._scale: tuple[Optional[float], Optional[float]] = (None, None)
        self._radius_note = note_label("")
        self.search_radius.valueChanged.connect(self._update_radius_note)
        self._update_radius_note()
        self.switch_cost = _dspin(
            SWITCH_COST, 0.0, 10.0, 0.25, decimals=2,
            tooltip="The log odds a link must reach against ending the track there.\n"
            "A wrong link swaps two particles' identities and is priced at\n"
            "exp(switch cost) missed links (2.5: about 12).\n\n"
            "Lower keeps more links, with more swaps; higher, fewer of both.\n"
            "In crowded simulated movies the default keeps wrong links to a\n"
            "few percent. A low link_p filter afterwards drops doubtful links\n"
            "but cannot add any: only a lower switch cost does.",
        )
        self._switch_note = note_label("")
        self.switch_cost.valueChanged.connect(self._update_switch_note)
        self._update_switch_note()
        # One box per FitFlag, laid out two to a row. Checked = linking
        # does not see fits carrying that flag.
        self._flag_boxes: dict[spotsolve.FitFlag, QCheckBox] = {}
        flag_grid = QGridLayout()
        flag_grid.setContentsMargins(0, 0, 0, 0)
        flag_grid.setHorizontalSpacing(8)
        flag_grid.setVerticalSpacing(0)
        for i, (flag, tip) in enumerate(_FLAG_TOOLTIPS.items()):
            box = QCheckBox(flag.name.lower().replace("_", " "))
            box.setToolTip(tip)
            box.setChecked(bool(int(flag) & DEFAULT_EXCLUDE_FLAGS))
            self._flag_boxes[flag] = box
            flag_grid.addWidget(box, i // 2, i % 2)
        flags_body = QWidget()
        flags_body.setLayout(flag_grid)
        self._flags_section = CollapsibleSection("Exclude fits flagged", flags_body)
        form = _compact_form(QFormLayout())
        form.setContentsMargins(0, 0, 0, 0)
        form.addRow("search radius (px)", self.search_radius)
        form.addRow(self._radius_note)
        form.addRow("switch cost", self.switch_cost)
        form.addRow(self._switch_note)
        form.addRow("min track length (points)", self.min_track_length)

        self.run_button, self.status_label, run_row = _run_row("Run tracking")
        self.run_button.clicked.connect(self.runRequested.emit)

        link_body = QWidget()
        link_layout = QVBoxLayout(link_body)
        link_layout.setContentsMargins(0, 0, 0, 0)
        link_layout.setSpacing(2)
        link_layout.addLayout(form)
        link_layout.addWidget(self._flags_section)
        link_layout.addWidget(
            _allow_wrapped_height(
                note_label(
                    "The Detect tab's filters and the flags above decide which "
                    "detections the linker sees."
                )
            )
        )
        link_layout.addWidget(hline())
        link_layout.addLayout(run_row)

        self.filters = FeatureFilterPanel(
            noun="tracks",
            hint="Run tracking first — then filter on track length, duration or mean step.",
        )
        self.filters.filtersChanged.connect(self.filtersChanged)

        self.save_button, self.save_status, self.next_button, save_body = _save_page(
            "Save results",
            "Write the bundle: points.parquet (every detection, unfiltered),\n"
            "tracks.parquet (the tracks that pass the filters above),\n"
            "manifest.json (what every stage ran with, including both filter\n"
            "specs) and labels.tif + regions.json if regions were used.\n\n"
            "Nothing is written until you press this -- adjust the filters and\n"
            "press it again to rewrite the same bundle.",
        )
        self.save_button.clicked.connect(self.saveRequested.emit)
        self.next_button.clicked.connect(self.nextMovieRequested.emit)

        self.pager = StepPager()
        self.pager.add_page("Link", link_body)
        self.pager.add_page("Filter", self.filters)
        self.pager.add_page("Save", save_body)

        layout = QVBoxLayout()
        layout.setContentsMargins(4, 4, 4, 4)
        layout.setSpacing(4)
        layout.addWidget(self.pager)
        layout.addStretch()
        self.setLayout(layout)

    def show_step(self, title: str) -> None:
        self.pager.show_step(title)

    def set_status(self, text: str, level: str = "neutral") -> None:
        style_status_label(self.status_label, level)
        self.status_label.setText(text)

    def set_save_status(self, text: str, level: str = "neutral") -> None:
        style_status_label(self.save_status, level)
        self.save_status.setText(text)

    def set_save_enabled(self, enabled: bool) -> None:
        self.save_button.setEnabled(enabled)

    def get_min_track_length(self) -> int:
        return self.min_track_length.value()

    def get_exclude_flags(self) -> int:
        """The checked `FitFlag`s, as the bitmask `run_track_step` takes."""
        return sum(int(flag) for flag, box in self._flag_boxes.items() if box.isChecked())

    def get_search_radius(self) -> Optional[float]:
        """The given radius, px, or None for "auto" (read from the movie)."""
        value = self.search_radius.value()
        return None if value <= 0 else value

    def get_switch_cost(self) -> float:
        return self.switch_cost.value()

    def set_image_scale(self, pixel_size_um: Optional[float], dt_s: Optional[float]) -> None:
        """The pixel size and frame interval a run would use -- for
        `_update_radius_note`."""
        self._scale = (pixel_size_um, dt_s)
        self._update_radius_note()

    def _update_radius_note(self) -> None:
        """A given radius in µm, and the fastest D it leaves room for at
        three rms steps: rms step = radius / 3 = sqrt(4 D dt), localization
        error neglected (which makes that D an upper estimate)."""
        radius = self.get_search_radius()
        if radius is None:
            self._radius_note.setText("Read from the movie at each run; soft, so rarely worth setting.")
            return
        pixel_size_um, dt_s = self._scale
        if pixel_size_um is None or dt_s is None:
            self._radius_note.setText("At least 3× the fastest particles' rms step.")
            return
        step_um = radius * pixel_size_um
        d_max = (step_um / 3.0) ** 2 / (4.0 * dt_s)
        self._radius_note.setText(
            f"= {units.fmt_unit(step_um, units.UM)}/frame: at 3 rms steps, "
            f"D up to ≈ {units.fmt(d_max, 'D_est_um2_s')}."
        )

    def _update_switch_note(self) -> None:
        """What a swap is priced at, in missed links."""
        price = math.exp(self.switch_cost.value())
        self._switch_note.setText(
            f"A swap costs ≈ {price:.3g} missed links. Lower: more links, more swaps."
        )


class PipelineParamsWidget(QWidget):
    """Tabbed `DetectTrackParams` form -- Detect / Track, each a
    detect -> filter -> finalize flow (see this module's docstring).

    For the stepwise per-tab buttons: `detectRequested`/`trackRequested`/
    `saveRequested` fire on click; `set_detect_status`/`set_track_status`/`set_save_status` report each
    step's result back once `ExperimentListWidget` has run it.
    `pointFiltersChanged`/`trackFiltersChanged` fire whenever a histogram
    handle moves, so the viewer overlay can follow the cut live.

    `saveRequested` is the Track tab's "Save results" (points + tracks
    together); `saveDetectionsRequested` is the Detect tab's own "Save
    detections" (points alone, no tracking required) -- two files, two
    independent saves, since a linked track table only ever makes sense
    once there are detections to have linked, not the other way round."""

    detectRequested = Signal()
    detectCancelRequested = Signal()
    estimateGainRequested = Signal()
    trackRequested = Signal()
    saveRequested = Signal()
    saveDetectionsRequested = Signal()
    # "Next movie" on either Save page: move the list on one row.
    nextMovieRequested = Signal()
    pointFiltersChanged = Signal()
    trackFiltersChanged = Signal()
    # The pixel size / frame interval override was turned on, off or
    # retyped. Everything physical already computed for the current image
    # was computed at the old scale, so the host has work to do -- see
    # `ExperimentListWidget._on_image_scale_changed`.
    imageScaleChanged = Signal()

    def __init__(self) -> None:
        super().__init__()
        self._detect = _DetectTab()
        self._tracking = _TrackingTab()

        self._detect.runRequested.connect(self.detectRequested)
        self._detect.cancelRequested.connect(self.detectCancelRequested)
        self._detect.estimateGainRequested.connect(self.estimateGainRequested)
        self._detect.filtersChanged.connect(self.pointFiltersChanged)
        self._detect.saveRequested.connect(self.saveDetectionsRequested)
        self._tracking.runRequested.connect(self.trackRequested)
        self._tracking.saveRequested.connect(self.saveRequested)
        self._tracking.filtersChanged.connect(self.trackFiltersChanged)
        self._detect.nextMovieRequested.connect(self.nextMovieRequested)
        self._tracking.nextMovieRequested.connect(self.nextMovieRequested)

        self._tabs = QTabWidget()
        self._tabs.addTab(self._detect, "Detect")
        self._tabs.addTab(self._tracking, "Track")

        # Above the tabs, not inside either one: the pixel size and frame
        # interval are not a detection or a linking setting, they are the
        # two facts every physical number on both tabs (and every `_um`
        # column in the saved bundle) is derived from. They were previously
        # read out of the file and applied without ever being shown, so a
        # wrong or absent calibration only surfaced as an odd D. See
        # `_ImageInfoPanel`, which also owns the override for a file whose
        # metadata is missing or wrong.
        self._image_info = _ImageInfoPanel()
        self._image_info.changed.connect(self.imageScaleChanged)
        self._image_info.changed.connect(self._sync_image_scale)

        layout = QVBoxLayout()
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(2)
        layout.addWidget(self._image_info)
        layout.addWidget(self._tabs)
        self.setLayout(layout)

    def set_image_metadata(
        self,
        metadata: Optional[StackMetadata],
        source: str = "file",
        pixel_size_um: Optional[float] = None,
        dt_s: Optional[float] = None,
        exposure_s: Optional[float] = None,
    ) -> None:
        """Show what the image now being worked on says about itself --
        see `_ImageInfoPanel.set_metadata`."""
        self._image_info.set_metadata(metadata, source, pixel_size_um, dt_s, exposure_s)
        self._sync_image_scale()

    def _sync_image_scale(self) -> None:
        self._tracking.set_image_scale(*self._image_info.effective())

    def get_pixel_size_um(self) -> Optional[float]:
        """The pixel size a run should use, or None to take the file's.

        `ExperimentListWidget` passes both this and `get_dt_s` to
        `pipeline.load_session`, whose own arguments
        have always accepted an explicit value -- until now only the
        headless config could supply one."""
        return self._image_info.pixel_size_um()

    def get_dt_s(self) -> Optional[float]:
        return self._image_info.dt_s()

    def get_exposure_s(self) -> Optional[float]:
        """The exposure to record, or None to take the file's -- passed to
        `load_session` beside `get_dt_s`."""
        return self._image_info.exposure_s()

    def get_effective_exposure_s(self) -> Optional[float]:
        return self._image_info.effective_exposure_s()

    def get_effective_image_scale(self) -> tuple[Optional[float], Optional[float]]:
        """`(pixel_size_um, dt_s)` a run would actually use: the override
        where it is in force, otherwise what the current image's file
        recorded. Either is None when neither has one."""
        return self._image_info.effective()

    def show_tab(self, name: str, step: Optional[str] = None) -> None:
        """Bring one stage's tab -- and optionally one step page within it
        -- to the front. Called when a stage finishes, so the filters over
        what it just produced are the thing in view rather than something
        to go leafing for: the pages don't scroll past each other now, so
        landing on the right one matters more than it did."""
        for index in range(self._tabs.count()):
            if self._tabs.tabText(index).lower() == name.lower():
                self._tabs.setCurrentIndex(index)
                if step is not None:
                    self._tabs.widget(index).show_step(step)
                return

    def set_next_movie_enabled(self, enabled: bool) -> None:
        """Whether there is a row after the current one for "Next movie"."""
        self._detect.next_button.setEnabled(enabled)
        self._tracking.next_button.setEnabled(enabled)

    # -- detect stage -----------------------------------------------------

    def get_sigma(self) -> float:
        return self._detect.get_sigma()

    def get_camera_kwargs(self) -> dict:
        """The one source of truth for `offset` and `gain` (None: estimate
        it at run time)."""
        return self._detect.get_camera_kwargs()

    def set_gain(self, gain: float) -> None:
        self._detect.set_gain(gain)

    def set_estimating_gain(self, running: bool) -> None:
        self._detect.set_estimating_gain(running)

    def get_detect_kwargs(self) -> dict:
        return self._detect.get_detect_kwargs()

    def get_detector(self) -> str:
        return self._detect.get_detector()

    def get_frame_range(self) -> Optional[tuple[int, int]]:
        return self._detect.get_frame_range()

    def get_n_threads(self) -> int:
        return self._detect.get_n_threads()

    @property
    def regions_panel(self) -> RegionsPanel:
        return self._detect.regions_panel

    def set_detect_status(self, text: str, level: str = "neutral") -> None:
        self._detect.set_status(text, level)

    def set_detect_progress(self, done: int, total: int, stage: str) -> None:
        self._detect.set_progress(done, total, stage)

    def set_detect_running(self, running: bool) -> None:
        self._detect.set_running(running)

    def set_detect_save_status(self, text: str, level: str = "neutral") -> None:
        self._detect.set_save_status(text, level)

    def set_detect_save_enabled(self, enabled: bool) -> None:
        self._detect.set_save_enabled(enabled)

    # -- track stage ------------------------------------------------------

    def get_min_track_length(self) -> int:
        return self._tracking.get_min_track_length()

    def get_exclude_flags(self) -> int:
        return self._tracking.get_exclude_flags()

    def get_search_radius(self) -> Optional[float]:
        return self._tracking.get_search_radius()

    def get_switch_cost(self) -> float:
        return self._tracking.get_switch_cost()

    def set_track_status(self, text: str, level: str = "neutral") -> None:
        self._tracking.set_status(text, level)

    def set_save_status(self, text: str, level: str = "neutral") -> None:
        self._tracking.set_save_status(text, level)

    def set_save_enabled(self, enabled: bool) -> None:
        self._tracking.set_save_enabled(enabled)

    # -- filters ----------------------------------------------------------

    def set_point_filter_source(self, df: Optional[pl.DataFrame]) -> None:
        """Give the Detect tab's filter panel a detections table to draw
        histograms from -- a finished run's."""
        self._detect.filters.set_source(df)

    def set_track_filter_source(self, df: Optional[pl.DataFrame]) -> None:
        """Give the Track tab's filter panel a per-track metrics table
        (`pipeline.track_metrics_df`), restricted to the metric columns so
        the picker doesn't also offer `y`/`x` centroids."""
        columns = [c for c in TRACK_METRIC_COLUMNS if df is not None and c in df.columns]
        self._tracking.filters.set_source(df, columns)

    def get_point_filters(self) -> FilterSpec:
        return self._detect.filters.filters()

    def get_track_filters(self) -> FilterSpec:
        return self._tracking.filters.filters()

    def set_point_filters(self, spec: Optional[FilterSpec]) -> None:
        self._detect.filters.set_filters(spec)

    def set_track_filters(self, spec: Optional[FilterSpec]) -> None:
        self._tracking.filters.set_filters(spec)

    def clear_filters(self) -> None:
        """Drop every cut on both tabs -- for a selection change, where the
        ranges belong to a table that is no longer loaded."""
        self._detect.filters.set_filters(None)
        self._tracking.filters.set_filters(None)

    def set_run_settings(self, manifest: dict) -> list[str]:
        """Put the detect and track settings a saved bundle was made with back on the Detect and Track tabs
        (`pipeline.detect_track_params_from_manifest`), so a reopened movie shows -- and a re-run uses -- what
        made it, not whatever the last movie left there. A setting the manifest doesn't record (an older
        bundle) is left as it is. A gain estimated from the movie at the run goes back to "auto", as it was
        set; a search radius read from the movie, likewise. Call `set_stack_shape` first: the frame range is
        bounded by it. Returns the names of the settings put back. The filters are `set_point_filters` /
        `set_track_filters`'."""
        params = manifest.get("params", {}) or {}
        try:
            saved = detect_track_params_from_manifest(manifest)
        except ValueError:  # a detector this version doesn't know: leave the tabs as they are
            return []
        detect, track = self._detect, self._tracking
        restored = []
        if "sigma" in saved:
            detect.sigma.setValue(float(saved["sigma"]))
            restored.append("sigma")
        index = detect.detector.findData(saved.get("detector"))
        if index >= 0:
            detect.detector.setCurrentIndex(index)
            restored.append("detector")
        camera = saved.get("camera_kwargs") or {}
        if camera.get("offset") is not None:
            detect.offset.setValue(float(camera["offset"]))
            restored.append("offset")
        if "gain" in camera:
            estimated = params.get("gain_source") == "estimated" or camera["gain"] is None
            detect.gain.setValue(0.0 if estimated else float(camera["gain"]))
            restored.append("gain")
        kwargs = saved.get("detect_kwargs") or {}
        if kwargs.get("p_real") is not None:
            detect.p_real.setValue(float(kwargs["p_real"]))
            restored.append("P(real)")
        if kwargs.get("width") is not None:
            lo, hi = kwargs["width"]
            detect.width_lo.setValue(float(lo))
            detect.width_hi.setValue(float(hi))
            restored.append("width")
        if kwargs.get("motion_blur") is not None:
            detect.motion_blur.setChecked(bool(kwargs["motion_blur"]))
        frame_range = params.get("frame_range")
        if frame_range:
            # The whole movie was "0 to last"; a window, as it was.
            whole = int(frame_range[0]) == 0 and int(frame_range[1]) >= detect.frame_end.maximum()
            detect.frame_start.setValue(0 if whole else int(frame_range[0]))
            detect.frame_end.setValue(0 if whole else int(frame_range[1]))
            restored.append("frames")
        if saved.get("min_track_length") is not None:
            track.min_track_length.setValue(int(saved["min_track_length"]))
            restored.append("min points")
        if params.get("search_radius_source") is not None:
            track.search_radius.setValue(float(saved.get("search_radius") or 0.0))
            restored.append("search radius")
        if saved.get("switch_cost") is not None:
            track.switch_cost.setValue(float(saved["switch_cost"]))
            restored.append("switch cost")
        if saved.get("exclude_flags") is not None:
            flags = int(saved["exclude_flags"])
            for flag, box in track._flag_boxes.items():
                box.setChecked(bool(flags & int(flag)))
            restored.append("excluded flags")
        return restored

    def set_stack_shape(self, shape: Optional[tuple[int, int, int]]) -> None:
        """The current image's `(T, H, W)`, or None between images: `T`
        bounds the frame range."""
        if shape is None:
            return
        self._detect.set_frame_bounds(shape[0])
