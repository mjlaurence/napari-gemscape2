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
of the others (`batch.template_region_classes`, `batch.movie_mask`).
Each of its region names is run on its own: a movie is run for a region
only if its own mask has a region of that name, within that region
alone, and the bundle goes into a results folder named after the region
(`batch.region_results_root`: `results/cell body/<movie>/`), so a
movie with two of the template's regions gets two bundles. The movie's
mask is still read from its usual result folder. Movies with none of the
regions are listed, greyed out, with what they lack.

The template is usually such a bundle itself: a movie run on its own
within a region is saved to that region's folder (see
`widgets/experiment_list.py`). It is listed with the rest and can be run
over too: its settings are read once, before the batch writes anything, so
re-running it reproduces it with the same settings.

**Redo all** is the way to rebuild a region from scratch -- after a bundle
was damaged, or tracks re-saved under an analysis (`bundle_check`): it ticks
both steps and every movie that can be run, the template too, and unticks
"Skip movies that are up to date", so every movie is detected, tracked and
analyzed again with the template's settings.

The template must have a saved diffusion analysis: without one the
dialog lists the movies but won't run. A batch from it would re-track
movies without analyzing them, leaving them with nothing Pool can use --
and any analysis they had out of date. With the analysis step unticked,
a run that re-tracks bundles with a saved analysis says how many it
leaves out of date, and asks before running.

Movies with no results, and those whose mask changed since their results
were saved (`results.mask_is_stale`), are ticked to start with. A movie
whose results are already what the ticked steps would write
(`batch.detect_track_is_current`, `batch.analysis_current`)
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
    QMessageBox,
    QPushButton,
    QVBoxLayout,
)

from napari_gemscape2.path1d import SPLINES_FILENAME, movie_path_image
from napari_gemscape2.batch import (
    BatchJob,
    detect_track_is_current,
    mask_changed,
    quoted,
    region_folders,
    template_region_classes,
)
from napari_gemscape2.pipeline import (
    SWITCH_COST,
    DetectTrackParams,
    PipelineCancelled,
    detect_track_params_from_manifest,
)
from napari_gemscape2.results import (
    DIFFUSION_SUMMARY_FILENAME,
    TRACKS_FILENAME,
    has_mask,
    has_result,
    mask_class_names,
    mask_two_d_classes,
    mask_is_stale,
    load_diffusion_summary,
    load_manifest,
    package_provenance,
)


@dataclass
class BatchPlan:
    # The bundle whose saved settings are run, or None for a project's (`project`).
    template: Optional[Path]
    results_root: Path
    jobs: list[BatchJob]
    detect_track: bool
    diffusion: bool
    write_config: bool
    # Leave a step out for a movie whose results are already what it
    # would write (`batch.detect_track_is_current`,
    # `batch.analysis_current`).
    skip_current: bool = True
    # A project's settings (`project.ProjectSettings`), in place of the template's: each region's own
    # (one of its 2D regions is run in 2D).
    project: Optional[object] = None
    # What the run is called in its messages.
    title: str = "Batch from this movie"


@dataclass
class _Output:
    """One bundle a movie's run would write, and what is there now."""

    job: BatchJob
    has_bundle: bool = False
    # The movie's mask has, for this run, changed since the bundle was made.
    stale: bool = False
    # The movie has no region of the job's name painted.
    unpainted: bool = False
    # A run along a path (a 1D template), and the movie has no path image (nor
    # a saved spline) to trace it on, or no mask to trace it within.
    no_path: str = ""
    # The bundle has tracks saved (a "Save detections" removes them).
    has_tracks: bool = False
    # The bundle has a saved diffusion analysis, which re-tracking leaves out of date.
    has_analysis: bool = False
    # The bundle is already what each step would write.
    detect_current: bool = False
    analysis_current: bool = False

    def blocked(self, detect: bool) -> str:
        """Why this can't be run with the ticked steps, or ""."""
        if detect and self.unpainted:
            return "not painted"
        if detect and self.no_path:
            return self.no_path
        if not detect and not self.has_bundle:
            # Diffusion alone needs tracks already on disk.
            return "no results yet"
        if not detect and not self.has_tracks:
            return "no tracks saved"
        return ""

    def current(self, detect: bool, diffusion: bool) -> bool:
        """Whether the bundle is already what the ticked steps would write."""
        if not self.has_bundle or not (detect or diffusion):
            return False
        return (not detect or self.detect_current) and (not diffusion or self.analysis_current)

    def state(self, detect: bool, diffusion: bool) -> str:
        if self.blocked(detect):
            return self.blocked(detect)
        if self.current(detect, diffusion):
            return "up to date"
        if self.stale:
            return "mask changed since results"
        return "has results, not up to date" if self.has_bundle else ""

    def runnable(self, detect: bool, diffusion: bool, skip: bool) -> bool:
        return not self.blocked(detect) and not (skip and self.current(detect, diffusion))


@dataclass
class _Movie:
    """One row of the dialog's list: a movie and the bundles its run
    would write -- one, or one per region of the template."""

    image_path: Path
    skipped: bool
    masked: bool = False
    is_template: bool = False
    outputs: list[_Output] = field(default_factory=list)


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
    if settings.get("spatial"):
        n = settings.get("spatial_n_classes")
        parts.append(f"{n} spatial classes" if n else "spatial classes: each movie's suggested number")
    if settings.get("filters"):
        parts.append(f"filters: {', '.join(sorted(settings['filters']))}")
    return " · ".join(parts)


class BatchDialog(QDialog):
    """Pick which movies to run and which steps. `entries` are the rows
    of the list as `(image_path, result_dir, skipped)`, `result_dir` each
    movie's own result folder (where its mask is); `template` is the
    bundle whose settings are run, in a region's results folder or not."""

    def __init__(
        self,
        template: Path,
        results_root: Path,
        entries: list[tuple[Path, Path, bool]],
        parent=None,
    ) -> None:
        super().__init__(parent)
        from napari_gemscape2.batch import analysis_current
        from napari_gemscape2.diffusion_batch import DiffusionSettings, settings_from_summary

        self.setWindowTitle("Batch from this movie")
        self.setMinimumWidth(520)
        self._template = template
        self._results_root = results_root

        self._detect_params = detect_track_params_from_manifest(load_manifest(template))
        saved = load_diffusion_summary(template)
        self._diffusion_settings = settings_from_summary(saved) if saved is not None else None
        can_detect = self._detect_params.get("sigma") is not None
        # A template analyzed along a path (1D): every movie is traced on its own path image.
        self._path_1d = self._detect_params.get("path_1d")
        self._region_classes = template_region_classes(template)
        # Raises for two region names that would share a results folder.
        folders = region_folders(self._region_classes or [])

        # With its region's folder, for a bundle in one: "cell body/movie_1".
        shown = template.relative_to(results_root).as_posix() if template.is_relative_to(results_root) else template.name
        title = QLabel(f"<b>Template:</b> {html.escape(shown)}")
        title.setWordWrap(True)
        note = QLabel(
            "Runs this movie's <i>saved</i> settings -- save it first if you changed anything. "
            + (
                f"It was analyzed within its regions named {html.escape(quoted(self._region_classes))}: "
                "a movie is run for each of those it has painted, within that region alone, and its results "
                f"go into a folder named after the region ({html.escape(results_root.name)}/"
                f"{html.escape(folders[self._region_classes[0]])}/…)."
                if self._region_classes
                else "Each movie uses its own painted mask, if it has one, and the whole field otherwise."
            )
            + (
                " <b>Along a path (1D):</b> each movie's spline is traced on its own path image (the one "
                "chosen for it, else a *red* file named after it) within its painted mask, with this "
                "template's settings, and its tracks are projected onto it; kymographs are saved with each."
                if self._path_1d
                else ""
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
            "widget and press Save analysis to batch from it"
        )
        diffusion_label.setWordWrap(True)
        diffusion_label.setStyleSheet("color: gray; margin-left: 22px;")

        detect_params = DetectTrackParams(**self._detect_params) if can_detect else None
        self.file_list = QListWidget()
        for image_path, result_dir, skipped in entries:
            if self._region_classes:
                # One bundle per region, in the region's own results folder;
                # the mask stays where the widget saves it.
                jobs = [
                    BatchJob(image_path, results_root / folders[region] / result_dir.name, region, result_dir)
                    for region in self._region_classes
                ]
            else:
                jobs = [BatchJob(image_path, result_dir)]
            movie = _Movie(
                image_path, skipped, masked=has_mask(result_dir), is_template=result_dir.name == template.name
            )
            painted = set(mask_class_names(result_dir))
            two_d = mask_two_d_classes(result_dir) if self._path_1d else set()
            for job in jobs:
                output = _Output(job, has_bundle=has_result(job.result_dir),
                                 has_tracks=(job.result_dir / TRACKS_FILENAME).exists(),
                                 has_analysis=(job.result_dir / DIFFUSION_SUMMARY_FILENAME).exists())
                output.unpainted = job.region is not None and job.region not in painted
                # A region the movie's mask marks as 2D is run in 2D: it needs no path.
                if self._path_1d and not (job.region is not None and job.region in two_d):
                    if not has_mask(result_dir):
                        output.no_path = "no mask painted on its path"
                    elif movie_path_image(result_dir, image_path) is None and not (
                        result_dir / SPLINES_FILENAME
                    ).exists():
                        output.no_path = "no path image"
                if output.has_bundle:
                    if job.region is None:
                        output.stale = mask_is_stale(job.result_dir)
                    elif not output.unpainted:
                        try:
                            output.stale = mask_changed(job.result_dir, job.region_classes, job.mask_dir)
                        except ValueError:
                            # Named in the mask's table, but with no pixels left.
                            output.unpainted = True
                    # A bundle that can't be read back (`bundle_check`) is not up to date: running it
                    # again is what fixes it.
                    try:
                        output.detect_current = detect_params is not None and detect_track_is_current(
                            job.result_dir, detect_params, job.region_classes, job.mask_dir
                        )
                    except Exception:
                        output.detect_current = False
                    try:
                        output.analysis_current = has_diffusion and analysis_current(
                            job.result_dir,
                            DiffusionSettings(**{**self._diffusion_settings, "region_classes": job.region_classes}),
                        )
                    except Exception:
                        output.analysis_current = False
                movie.outputs.append(output)
            item = QListWidgetItem()
            item.setData(Qt.ItemDataRole.UserRole, movie)
            item.setToolTip(
                "\n".join([str(image_path), *(f"→ {output.job.result_dir}" for output in movie.outputs)])
            )
            item.setFlags(item.flags() | Qt.ItemFlag.ItemIsUserCheckable)
            item.setCheckState(Qt.CheckState.Unchecked)
            self.file_list.addItem(item)

        all_button = QPushButton("All")
        all_button.clicked.connect(lambda: self._check_all(True))
        none_button = QPushButton("None")
        none_button.clicked.connect(lambda: self._check_all(False))
        self.redo_button = QPushButton("Redo all")
        self.redo_button.setToolTip(
            "Detect, track and analyze every movie listed again -- this one too -- with this\n"
            "movie's settings, up to date or not: ticks both steps and every movie that can be\n"
            "run, and unticks \"Skip movies that are up to date\". Replaces their results.\n"
            "The way to rebuild a region after Check… finds damaged or out-of-date bundles."
        )
        self.redo_button.setEnabled(can_detect and has_diffusion)
        self.redo_button.clicked.connect(self.redo_all)
        select_row = QHBoxLayout()
        select_row.addWidget(QLabel("Movies:"))
        select_row.addStretch(1)
        select_row.addWidget(self.redo_button)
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
                and any(not output.has_bundle or output.stale for output in self._runnable(movie))
            ):
                item.setCheckState(Qt.CheckState.Checked)
        self.file_list.blockSignals(False)
        self._refresh()

    def _items(self) -> list[QListWidgetItem]:
        return [self.file_list.item(i) for i in range(self.file_list.count())]

    def redo_all(self) -> None:
        """Every step, every runnable movie, up to date or not (see the module docstring)."""
        for box in (self.detect_check, self.diffusion_check):
            box.setChecked(box.isEnabled())
        self.skip_check.setChecked(False)
        self._refresh()
        self._check_all(True)

    def _check_all(self, checked: bool) -> None:
        state = Qt.CheckState.Checked if checked else Qt.CheckState.Unchecked
        for item in self._items():
            if item.flags() & Qt.ItemFlag.ItemIsEnabled:
                item.setCheckState(state)

    def _steps(self) -> tuple[bool, bool, bool]:
        return self.detect_check.isChecked(), self.diffusion_check.isChecked(), self.skip_check.isChecked()

    def _runnable(self, movie: _Movie) -> list[_Output]:
        """The bundles of `movie` a run with the ticked steps would write."""
        return [output for output in movie.outputs if output.runnable(*self._steps())]

    def _row_text(self, movie: _Movie) -> str:
        detect, diffusion, _skip = self._steps()
        tags = [tag for tag, on in (("template", movie.is_template), ("masked", movie.masked)) if on]
        if len(movie.outputs) == 1:
            output = movie.outputs[0]
            state = output.state(detect, diffusion)
            if output.unpainted and detect:
                state = f"no {quoted([output.job.region])} region painted"
            tags += [state] if state else []
        else:
            # One state per region: "cell body: up to date".
            tags += [f"{output.job.region}: {output.state(detect, diffusion) or 'to run'}" for output in movie.outputs]
        return movie.image_path.name + (f"   ({', '.join(tags)})" if tags else "")

    def _refresh(self, *_args) -> None:
        detect, diffusion, skip = self._steps()
        self.file_list.blockSignals(True)
        for item in self._items():
            movie = item.data(Qt.ItemDataRole.UserRole)
            item.setText(self._row_text(movie))
            usable = bool(self._runnable(movie))
            flags = item.flags()
            item.setFlags(
                flags | Qt.ItemFlag.ItemIsEnabled if usable else flags & ~Qt.ItemFlag.ItemIsEnabled
            )
            if not usable:
                item.setCheckState(Qt.CheckState.Unchecked)
        self.file_list.blockSignals(False)

        movies = self._checked_movies()
        outputs = [output for movie in movies for output in self._runnable(movie)]
        steps = detect or diffusion
        self.run_button.setEnabled(bool(outputs) and steps and self.has_analysis())
        self.run_button.setText(f"Run {len(movies)}" if movies else "Run")
        overwritten = sum(output.has_bundle and not (skip and output.detect_current) for output in outputs)
        every = [item.data(Qt.ItemDataRole.UserRole) for item in self._items()]
        n_blocked = sum(all(output.blocked(detect) for output in movie.outputs) for movie in every)
        notes = []
        if not self.has_analysis():
            notes.append(
                "This movie has no saved diffusion analysis, so it can't be a batch template: the movies "
                "would be re-tracked but not analyzed, leaving nothing Pool can use. Run the Diffusion "
                "analysis on it and press Save analysis, or batch from a movie that has one."
            )
        if detect and overwritten:
            notes.append(f"{overwritten} of these already have results -- detect+track replaces them.")
        outdated = self.analyses_left_outdated()
        if outdated:
            notes.append(
                f"{outdated} of these {'has' if outdated == 1 else 'have'} a saved diffusion analysis that "
                "re-tracking without the analysis step leaves out of date: Pool can't use "
                f"{'it' if outdated == 1 else 'them'} until analyzed again. Tick Diffusion analysis to redo "
                f"{'it' if outdated == 1 else 'them'} too."
            )
        if not steps:
            notes.append("Pick at least one step.")
        if self._region_classes and n_blocked:
            notes.append(
                f"{n_blocked} movie{'s' if n_blocked != 1 else ''} can't be run: paint a region named "
                + " or ".join(f'"{name}"' for name in self._region_classes) + " on each first."
                if detect
                else f"{n_blocked} movie{'s' if n_blocked != 1 else ''} can't be run without detect + track."
            )
        self.warning.setText(" ".join(notes))

    def has_analysis(self) -> bool:
        """Whether the template has a saved diffusion analysis: a batch needs one to run."""
        return self._diffusion_settings is not None

    def analyses_left_outdated(self) -> int:
        """How many bundles the ticked run would re-track without analyzing them again, out of the
        saved analyses they have: detect+track on, the analysis step off."""
        detect, diffusion, skip = self._steps()
        if not detect or diffusion:
            return 0
        return sum(
            output.has_analysis and not (skip and output.detect_current)
            for movie in self._checked_movies()
            for output in self._runnable(movie)
        )

    def accept(self) -> None:
        if not self.has_analysis():
            return
        outdated = self.analyses_left_outdated()
        if outdated and not self._confirm_outdated(outdated):
            return
        super().accept()

    def _confirm_outdated(self, outdated: int) -> bool:
        """Ask before a run that leaves `outdated` saved analyses out of date."""
        one = outdated == 1
        answer = QMessageBox.warning(
            self,
            "Batch from this movie",
            f"{outdated} of the movies to run {'has' if one else 'have'} a saved diffusion analysis. "
            f"This run re-tracks {'it' if one else 'them'} without analyzing again, so "
            f"{'that analysis' if one else 'those analyses'} will be out of date and Pool will leave "
            f"{'it' if one else 'them'} out until analyzed again.\n\n"
            "Tick Diffusion analysis to analyze them in this run.\n\nRun detect + track anyway?",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.Cancel,
            QMessageBox.StandardButton.Cancel,
        )
        return answer == QMessageBox.StandardButton.Yes

    def _checked_movies(self) -> list[_Movie]:
        return [
            item.data(Qt.ItemDataRole.UserRole)
            for item in self._items()
            if item.checkState() == Qt.CheckState.Checked
        ]

    def jobs(self) -> list[BatchJob]:
        """One per bundle to write: per ticked movie, or per region of it the run can use."""
        return [output.job for movie in self._checked_movies() for output in self._runnable(movie)]

    def plan(self) -> BatchPlan:
        return BatchPlan(
            template=self._template,
            results_root=self._results_root,
            jobs=self.jobs(),
            detect_track=self.detect_check.isChecked(),
            diffusion=self.diffusion_check.isChecked(),
            write_config=self.config_check.isChecked(),
            skip_current=self.skip_check.isChecked(),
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
    from napari_gemscape2.batch import run_job
    from napari_gemscape2.diffusion_batch import DiffusionSettings, settings_from_summary

    project = plan.project
    detect_params = diffusion_template = None
    if project is None and plan.detect_track:
        detect_params = DetectTrackParams(**detect_track_params_from_manifest(load_manifest(plan.template)))
    if project is None and plan.diffusion:
        diffusion_template = settings_from_summary(load_diffusion_summary(plan.template) or {})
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
        emitter.job_started.emit(index, job.label)
        try:
            if project is not None:
                detect_params = project.detect_params(job.region) if plan.detect_track else None
                diffusion_settings = project.diffusion_settings(job.region) if plan.diffusion else None
            else:
                # Within the job's region alone, when the template has regions.
                diffusion_settings = (
                    DiffusionSettings(**{**diffusion_template, "region_classes": job.region_classes})
                    if diffusion_template is not None
                    else None
                )
            notes, n_tracks = run_job(
                job.image_path, job.result_dir, detect_params, diffusion_settings, packages=packages,
                region_classes=job.region_classes, mask_dir=job.mask_dir, skip_current=plan.skip_current,
                detect_progress=detect_progress, diffusion_progress=diffusion_progress, cancel_event=cancel_event,
            )
            if n_tracks is not None:
                emitter.bundle_written.emit(index, n_tracks)
            if job.region:
                notes.append(f"in {job.result_dir}")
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

