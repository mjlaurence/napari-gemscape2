"""The experiment list's "Batch from this movie…": run the saved
settings of one analyzed movie (the template) over other movies in the
same folder, in the background.

`BatchDialog` picks the movies and the steps; `run_batch_worker` runs
them through `batch.detect_track_bundle` and
`diffusion_batch.analyze_bundle` -- the same calls `gemscape2
detect-track`/`diffusion` make -- so a bundle written here is the one
the CLI would write from the config `batch.write_batch_config` records.

Only what the template *saved* is reused: detection, linking and
point/track filters from its manifest, and the diffusion analysis
settings from its `diffusion_summary.json` (written by the Diffusion
analysis widget's "Save analysis"). Regions are per movie, not the
template's: a movie with a mask saved in its result dir (painted in the
widget, see `results.save_mask`) is restricted to it, and one without
is analyzed over the whole field -- the movie list marks which is which.

A template analyzed within regions ("restrict to regions" on) asks more
of the others (`batch.template_region_classes`, `batch.movie_mask`):
only a movie whose own mask has a region of each of the template's
region names can be run, and it is run within those regions alone. The
rest are listed, greyed out, with what they lack.

Movies with no results, and those whose mask changed since their results
were saved (`results.mask_is_stale`), are ticked to start with. A movie
whose results are already what the ticked steps would write
(`batch.detect_track_is_current`, `diffusion_batch.analysis_is_current`)
is marked "up to date" and left out while "Skip movies that are up to
date" is on; the worker checks again step by step, so a movie whose
tracks are current but whose analysis is not only has the analysis run.
"""

from __future__ import annotations

import html
import threading
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

from napari.qt.threading import thread_worker
from qtpy.QtCore import QObject, Qt, Signal
from qtpy.QtWidgets import (
    QCheckBox,
    QDialog,
    QDialogButtonBox,
    QHBoxLayout,
    QLabel,
    QListWidget,
    QListWidgetItem,
    QPushButton,
    QVBoxLayout,
)

from napari_gemscape2.batch import detect_track_is_current, missing_classes, quoted, template_region_classes
from napari_gemscape2.pipeline import (
    SWITCH_COST,
    DetectTrackParams,
    PipelineCancelled,
    detect_track_params_from_manifest,
)
from napari_gemscape2.results import (
    has_mask,
    has_result,
    mask_class_names,
    mask_is_stale,
    load_diffusion_summary,
    load_manifest,
    package_provenance,
    result_class_names,
)


@dataclass
class BatchJob:
    image_path: Path
    result_dir: Path


@dataclass
class BatchPlan:
    template: Path
    results_root: Path
    jobs: list[BatchJob]
    detect_track: bool
    diffusion: bool
    write_config: bool
    # Leave a step out for a movie whose results are already what it
    # would write (`batch.detect_track_is_current`,
    # `diffusion_batch.analysis_is_current`).
    skip_current: bool = True
    # The template's region names, when it was analyzed within regions:
    # each movie is run within its own regions of those names only.
    region_classes: Optional[list[str]] = None


@dataclass
class _Movie:
    """One row of the dialog's list: what is on disk for it."""

    image_path: Path
    result_dir: Path
    skipped: bool
    has_bundle: bool = False
    masked: bool = False
    stale: bool = False
    # Region names of its mask as painted now, and of its saved results.
    mask_names: list[str] = field(default_factory=list)
    result_names: list[str] = field(default_factory=list)
    # Its results are already what each step would write.
    detect_current: bool = False
    analysis_current: bool = False


def _detect_track_summary(params: dict) -> str:
    if params.get("sigma") is None:
        return "no PSF width (sigma) saved -- detect+track can't be batched from it"
    radius = params.get("search_radius")
    parts = [
        f"σ {params['sigma']:g} px",
        params.get("detector", "mixtures"),
        f"search radius {radius:g} px" if radius is not None else "search radius from each movie",
        f"switch cost {params.get('switch_cost', SWITCH_COST):g}",
    ]
    if params.get("min_track_length"):
        parts.append(f"tracks ≥ {params['min_track_length']} frames")
    for key, label in (("point_filters", "point"), ("track_filters", "track")):
        if params.get(key):
            parts.append(f"{label} filters: {', '.join(sorted(params[key]))}")
    return " · ".join(parts)


def _diffusion_summary_text(settings: dict) -> str:
    parts = [f"min_frames {settings.get('min_frames', '?')}"]
    grid = settings.get("grid") or {}
    if "D_min_um2_s" in grid and "D_max_um2_s" in grid:
        parts.append(f"D grid {grid['D_min_um2_s']:g}–{grid['D_max_um2_s']:g} µm²/s")
    from napari_gemscape2.diffusion import MSDWindow

    parts.append(f"MSD {MSDWindow.from_settings(settings).text()}")
    if settings.get("alpha_D_tau_ref_s") is not None:
        parts.append(f"α · D at τ_ref {settings['alpha_D_tau_ref_s']:g} s")
    if settings.get("filters"):
        parts.append(f"filters: {', '.join(sorted(settings['filters']))}")
    return " · ".join(parts)


class BatchDialog(QDialog):
    """Pick which movies to run and which steps. `entries` are the other
    rows of the list, as `(image_path, result_dir, skipped)`."""

    def __init__(
        self,
        template: Path,
        results_root: Path,
        entries: list[tuple[Path, Path, bool]],
        parent=None,
    ) -> None:
        super().__init__(parent)
        from napari_gemscape2.diffusion_batch import DiffusionSettings, analysis_is_current, settings_from_summary

        self.setWindowTitle("Batch from this movie")
        self.setMinimumWidth(520)
        self._template = template
        self._results_root = results_root

        self._detect_params = detect_track_params_from_manifest(load_manifest(template))
        saved = load_diffusion_summary(template)
        self._diffusion_settings = settings_from_summary(saved) if saved is not None else None
        can_detect = self._detect_params.get("sigma") is not None
        self._region_classes = template_region_classes(template)

        title = QLabel(f"<b>Template:</b> {template.name}")
        title.setWordWrap(True)
        note = QLabel(
            "Runs this movie's <i>saved</i> settings -- save it first if you changed anything. "
            + (
                f"It was analyzed within its regions named {html.escape(quoted(self._region_classes))}: only movies "
                "with a region of that name painted are run, and only within it."
                if self._region_classes
                else "Each movie uses its own painted mask, if it has one, and the whole field otherwise."
            )
        )
        note.setWordWrap(True)
        note.setStyleSheet("color: gray;")

        self.detect_check = QCheckBox("Detect + track")
        self.detect_check.setChecked(can_detect)
        self.detect_check.setEnabled(can_detect)
        detect_label = QLabel(_detect_track_summary(self._detect_params))
        detect_label.setWordWrap(True)
        detect_label.setStyleSheet("color: gray; margin-left: 22px;")

        self.diffusion_check = QCheckBox("Diffusion analysis")
        has_diffusion = self._diffusion_settings is not None
        self.diffusion_check.setChecked(has_diffusion)
        self.diffusion_check.setEnabled(has_diffusion)
        diffusion_label = QLabel(
            _diffusion_summary_text(self._diffusion_settings)
            if has_diffusion
            else "no saved analysis -- run it on this movie in the Diffusion analysis "
            "widget and press Save analysis to batch it"
        )
        diffusion_label.setWordWrap(True)
        diffusion_label.setStyleSheet("color: gray; margin-left: 22px;")

        detect_params = DetectTrackParams(**self._detect_params) if can_detect else None
        diffusion_settings = (
            DiffusionSettings(**{**self._diffusion_settings, "region_classes": self._region_classes})
            if has_diffusion
            else None
        )
        self.file_list = QListWidget()
        for image_path, result_dir, skipped in entries:
            movie = _Movie(
                image_path,
                result_dir,
                skipped,
                has_bundle=has_result(result_dir),
                masked=has_mask(result_dir),
                stale=mask_is_stale(result_dir),
                mask_names=mask_class_names(result_dir),
                result_names=result_class_names(result_dir),
            )
            if movie.has_bundle:
                movie.detect_current = detect_params is not None and detect_track_is_current(
                    result_dir, detect_params, self._region_classes
                )
                movie.analysis_current = diffusion_settings is not None and analysis_is_current(
                    result_dir, diffusion_settings
                )
            item = QListWidgetItem()
            item.setData(Qt.ItemDataRole.UserRole, movie)
            item.setToolTip(str(image_path))
            item.setFlags(item.flags() | Qt.ItemFlag.ItemIsUserCheckable)
            item.setCheckState(Qt.CheckState.Unchecked)
            self.file_list.addItem(item)

        all_button = QPushButton("All")
        all_button.clicked.connect(lambda: self._check_all(True))
        none_button = QPushButton("None")
        none_button.clicked.connect(lambda: self._check_all(False))
        select_row = QHBoxLayout()
        select_row.addWidget(QLabel("Movies:"))
        select_row.addStretch(1)
        select_row.addWidget(all_button)
        select_row.addWidget(none_button)

        self.config_check = QCheckBox("Also write the batch config (results folder)")
        self.config_check.setChecked(True)
        self.config_check.setToolTip(
            "A TOML config naming this template and these movies, so\n"
            "`gemscape2 detect-track` / `gemscape2 diffusion` can re-run it headless."
        )

        self.skip_check = QCheckBox("Skip movies that are up to date")
        self.skip_check.setChecked(True)
        self.skip_check.setToolTip(
            "Leave out a movie whose saved results were already made with these\n"
            "settings (and its mask as it is now), and any single step that is.\n"
            "Untick to run them again anyway."
        )

        self.warning = QLabel("")
        self.warning.setWordWrap(True)
        self.warning.setStyleSheet("color: #f59e0b;")

        self.buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Cancel)
        self.run_button = self.buttons.addButton("Run", QDialogButtonBox.ButtonRole.AcceptRole)
        self.buttons.accepted.connect(self.accept)
        self.buttons.rejected.connect(self.reject)

        layout = QVBoxLayout(self)
        layout.addWidget(title)
        layout.addWidget(note)
        layout.addWidget(self.detect_check)
        layout.addWidget(detect_label)
        layout.addWidget(self.diffusion_check)
        layout.addWidget(diffusion_label)
        layout.addLayout(select_row)
        layout.addWidget(self.file_list, 1)
        layout.addWidget(self.skip_check)
        layout.addWidget(self.config_check)
        layout.addWidget(self.warning)
        layout.addWidget(self.buttons)

        self.detect_check.toggled.connect(self._refresh)
        self.diffusion_check.toggled.connect(self._refresh)
        self.skip_check.toggled.connect(self._refresh)
        self.file_list.itemChanged.connect(self._refresh)
        self._refresh()
        # Unanalyzed, unskipped movies are the usual batch, and so are
        # those masked since they were analyzed; re-running any other
        # analyzed one is a deliberate tick.
        self.file_list.blockSignals(True)
        for item in self._items():
            movie = item.data(Qt.ItemDataRole.UserRole)
            if (
                item.flags() & Qt.ItemFlag.ItemIsEnabled
                and not movie.skipped
                and (not movie.has_bundle or movie.stale)
            ):
                item.setCheckState(Qt.CheckState.Checked)
        self.file_list.blockSignals(False)
        self._refresh()

    def _items(self) -> list[QListWidgetItem]:
        return [self.file_list.item(i) for i in range(self.file_list.count())]

    def _check_all(self, checked: bool) -> None:
        state = Qt.CheckState.Checked if checked else Qt.CheckState.Unchecked
        for item in self._items():
            if item.flags() & Qt.ItemFlag.ItemIsEnabled:
                item.setCheckState(state)

    def _blocked(self, movie: _Movie, detect: bool) -> str:
        """Why `movie` can't be run with the ticked steps, or ""."""
        if not detect and not movie.has_bundle:
            # Diffusion alone needs tracks already on disk.
            return "no results yet"
        if self._region_classes:
            # Detect + track reads the movie's mask; diffusion alone, the
            # regions its saved tracks were made within.
            if detect:
                missing = missing_classes(movie.mask_names, self._region_classes)
                if missing:
                    return f"no {quoted(missing)} region painted"
            else:
                missing = missing_classes(movie.result_names, self._region_classes)
                if missing:
                    return f"results not made within {quoted(missing)}"
        return ""

    def _current(self, movie: _Movie, detect: bool, diffusion: bool) -> bool:
        """Whether `movie`'s results are already what the ticked steps would write."""
        if not movie.has_bundle or not (detect or diffusion):
            return False
        return (not detect or movie.detect_current) and (not diffusion or movie.analysis_current)

    def _refresh(self, *_args) -> None:
        detect = self.detect_check.isChecked()
        diffusion = self.diffusion_check.isChecked()
        skip = self.skip_check.isChecked()
        self.file_list.blockSignals(True)
        for item in self._items():
            movie = item.data(Qt.ItemDataRole.UserRole)
            blocked = self._blocked(movie, detect)
            current = self._current(movie, detect, diffusion)
            if blocked:
                state = blocked
            elif current:
                state = "up to date"
            elif movie.stale:
                state = "mask changed since results"
            elif movie.has_bundle:
                state = "has results, not up to date"
            else:
                state = ""
            tags = [tag for tag in ("masked" if movie.masked else "", state) if tag]
            item.setText(movie.image_path.name + (f"   ({', '.join(tags)})" if tags else ""))
            usable = not blocked and not (skip and current)
            flags = item.flags()
            item.setFlags(
                flags | Qt.ItemFlag.ItemIsEnabled if usable else flags & ~Qt.ItemFlag.ItemIsEnabled
            )
            if not usable:
                item.setCheckState(Qt.CheckState.Unchecked)
        self.file_list.blockSignals(False)

        jobs = self.jobs()
        steps = detect or diffusion
        self.run_button.setEnabled(bool(jobs) and steps)
        self.run_button.setText(f"Run {len(jobs)}" if jobs else "Run")
        overwritten = sum(
            movie.has_bundle and not (skip and movie.detect_current) for movie in self._checked_movies()
        )
        n_blocked = sum(bool(self._blocked(item.data(Qt.ItemDataRole.UserRole), detect)) for item in self._items())
        notes = []
        if detect and overwritten:
            notes.append(f"{overwritten} of these already have results -- detect+track replaces them.")
        if not steps:
            notes.append("Pick at least one step.")
        if self._region_classes and n_blocked:
            notes.append(
                f"{n_blocked} movie{'s' if n_blocked != 1 else ''} can't be run: paint a region named "
                f"{quoted(self._region_classes)} on each first."
                if detect
                else f"{n_blocked} movie{'s' if n_blocked != 1 else ''} can't be run without detect + track."
            )
        self.warning.setText(" ".join(notes))

    def _checked_movies(self) -> list[_Movie]:
        return [
            item.data(Qt.ItemDataRole.UserRole)
            for item in self._items()
            if item.checkState() == Qt.CheckState.Checked
        ]

    def jobs(self) -> list[BatchJob]:
        return [BatchJob(movie.image_path, movie.result_dir) for movie in self._checked_movies()]

    def plan(self) -> BatchPlan:
        return BatchPlan(
            template=self._template,
            results_root=self._results_root,
            jobs=self.jobs(),
            detect_track=self.detect_check.isChecked(),
            diffusion=self.diffusion_check.isChecked(),
            write_config=self.config_check.isChecked(),
            skip_current=self.skip_check.isChecked(),
            region_classes=self._region_classes,
        )


class BatchEmitter(QObject):
    """Reports from the batch thread; Qt queues each onto the GUI thread."""

    job_started = Signal(int, str)
    # (done, total, stage) within the current movie.
    progress = Signal(int, int, str)
    # (job index, n_tracks): the movie's bundle is on disk now.
    bundle_written = Signal(int, int)
    # (job index, ok, message)
    job_finished = Signal(int, bool, str)


@thread_worker(start_thread=False)
def run_batch_worker(plan: BatchPlan, cancel_event: threading.Event, emitter: BatchEmitter) -> bool:
    """Run `plan` one movie at a time. A movie that fails is reported and
    the batch moves on; a cancel stops after the current step's next
    checkpoint. Returns whether it ran to the end."""
    from napari_gemscape2 import units
    from napari_gemscape2.batch import detect_track_bundle
    from napari_gemscape2.diffusion_batch import (
        DiffusionSettings,
        analysis_is_current,
        analyze_bundle,
        settings_from_summary,
    )

    detect_params = (
        DetectTrackParams(**detect_track_params_from_manifest(load_manifest(plan.template)))
        if plan.detect_track
        else None
    )
    diffusion_settings = (
        DiffusionSettings(
            **{
                **settings_from_summary(load_diffusion_summary(plan.template) or {}),
                "region_classes": plan.region_classes,
            }
        )
        if plan.diffusion
        else None
    )
    if plan.detect_track:
        import spotsolve
        import napari_gemscape2

        packages = package_provenance(spotsolve, napari_gemscape2)
    else:
        packages = {}

    def detect_progress(done: int, total: int, stage: str) -> None:
        emitter.progress.emit(done, total, stage)

    def diffusion_progress(done: int, total: int) -> None:
        # analyze_bundle has no cancel of its own; raising here stops it
        # before it writes anything.
        if cancel_event.is_set():
            raise PipelineCancelled("cancelled")
        emitter.progress.emit(done, total, "diffusion likelihoods")

    for index, job in enumerate(plan.jobs):
        if cancel_event.is_set():
            return False
        emitter.job_started.emit(index, job.image_path.name)
        notes: list[str] = []
        try:
            tracked = False
            if detect_params is not None and plan.skip_current and detect_track_is_current(
                job.result_dir, detect_params, plan.region_classes
            ):
                notes.append("detect+track up to date")
            elif detect_params is not None:
                extra = detect_track_bundle(
                    job.image_path,
                    job.result_dir,
                    detect_params,
                    packages=packages,
                    progress_callback=detect_progress,
                    cancel_event=cancel_event,
                    region_classes=plan.region_classes,
                )
                tracked = True
                emitter.bundle_written.emit(index, extra["n_tracks"])
                notes.append(f"{extra['n_points']} points, {extra['n_tracks']} tracks")
                notes.extend(f"! {note}" for note in extra.get("metadata_notes") or ())
            # New tracks always need a new analysis; saved ones may have it already.
            if diffusion_settings is not None and plan.skip_current and not tracked and analysis_is_current(
                job.result_dir, diffusion_settings
            ):
                notes.append("diffusion analysis up to date")
            elif diffusion_settings is not None:
                emitter.progress.emit(0, 0, "diffusion likelihoods")
                report = analyze_bundle(job.result_dir, diffusion_settings, progress=diffusion_progress)
                notes.append(
                    f"{report.n_fitted} of {report.n_tracks} tracks fitted, "
                    f"{report.n_passing} pass the filters "
                    f"(exposure {units.fmt(report.exposure_s, 'exposure_s')})"
                )
                if not report.units_known:
                    notes.append("! no pixel size / frame interval recorded: units are px and frames")
        except PipelineCancelled:
            emitter.job_finished.emit(index, False, "cancelled")
            return False
        except Exception as exc:
            emitter.job_finished.emit(index, False, f"{type(exc).__name__}: {exc}")
            continue
        emitter.job_finished.emit(index, True, "; ".join(notes))
    return True


def batch_config_path(results_root: Path, template: Path) -> Path:
    """Where a GUI batch's config goes: the results folder, named after
    the template, numbered rather than overwriting an earlier batch's."""
    stem = f"batch_{template.name}"
    path = results_root / f"{stem}.toml"
    n = 2
    while path.exists():
        path = results_root / f"{stem}_{n}.toml"
        n += 1
    return path

