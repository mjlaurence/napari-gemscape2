"""Bring a project up to date: every movie of it, within every region painted in its mask, tracked and analyzed
with the project's settings (`project.ProjectSettings`).

`plan_update` looks at each run a project asks for -- one per movie and region painted, in the region's results
folder (`results/<region>/<movie>/`, as a batch within that region writes it) -- and says what it needs:

- **current**: tracks made with the project's settings within the mask as painted now, and an analysis of those
  tracks with its diffusion settings. Left alone.
- **analyze**: the tracks are current, the analysis is missing, made from other tracks, or with other settings.
- **track**: no bundle, no tracks, a mask repainted since, or other detect+track settings. Tracked, then analyzed.
- **blocked**: can't be run as it stands (a 1D project's movie with no path image, a region named in the mask's
  table with no pixels, ...): said why, left alone.

Like `make`, then: `run_update` runs only what is not current, and nothing is ever removed before what replaces it
is written (`batch.run_job`, which writes each bundle whole). "Update all…" in the experiment list and
`gemscape2 update <folder>` both run it.
"""

from __future__ import annotations

import threading
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Iterator, Optional

from napari_gemscape2.batch import (
    BatchJob,
    analysis_current,
    detect_track_is_current,
    mask_changed,
    region_folders,
    run_job,
    settings_differences,
)
from napari_gemscape2.project import ProjectSettings
from napari_gemscape2.results import (
    TRACKS_FILENAME,
    has_mask,
    has_result,
    load_diffusion_summary,
    load_manifest,
    mask_class_names,
    mask_two_d_classes,
    result_dir_for,
)

CURRENT, ANALYZE, TRACK, BLOCKED = "current", "analyze", "track", "blocked"
ACTIONS = (TRACK, ANALYZE, BLOCKED, CURRENT)
# Folders under a results folder that hold no movie's bundles.
NOT_REGIONS = {"pooled", "extra"}


@dataclass
class UpdateItem:
    job: BatchJob
    action: str
    reason: str = ""

    @property
    def label(self) -> str:
        return self.job.label


@dataclass
class UpdatePlan:
    settings: ProjectSettings
    items: list[UpdateItem] = field(default_factory=list)
    # Movies left out: no mask painted (and the project skips those).
    unmasked: list[Path] = field(default_factory=list)

    def by_action(self, action: str) -> list[UpdateItem]:
        return [item for item in self.items if item.action == action]

    @property
    def to_run(self) -> list[UpdateItem]:
        return [item for item in self.items if item.action in (TRACK, ANALYZE)]

    def summary(self) -> str:
        counts = ", ".join(f"{len(self.by_action(a))} {a if a != CURRENT else 'up to date'}" for a in ACTIONS)
        line = f"{len(self.items)} runs: {counts}"
        if self.unmasked:
            line += f"; {len(self.unmasked)} movies with no mask painted, left out"
        return line

    def report(self, *, current: bool = False) -> str:
        """One line per run that is not current (and per current one too with `current`), by data folder."""
        lines = [self.summary()]
        shown = [item for item in self.items if current or item.action != CURRENT]
        folder = None
        for item in sorted(shown, key=lambda i: (str(i.job.image_path.parent), ACTIONS.index(i.action), i.label)):
            if item.job.image_path.parent != folder:
                folder = item.job.image_path.parent
                lines.append(f"\n{_shown(folder, self.settings.folder)}/")
            lines.append(f"  {item.action:<8} {item.label}" + (f" -- {item.reason}" if item.reason else ""))
        return "\n".join(lines)


def _shown(path: Path, base: Path) -> str:
    try:
        return path.relative_to(base).as_posix() or "."
    except ValueError:
        return str(path)


# -- Finding the movies ------------------------------------------------------------------------------------------
def data_folders(folder: Path) -> Iterator[Path]:
    """`folder` and every folder under it with movies in it (not inside a results folder, nor hidden)."""
    from napari_gemscape2.io_formats import SUPPORTED_SUFFIXES

    folder = Path(folder)
    stack = [folder]
    while stack:
        current = stack.pop()
        try:
            children = sorted(current.iterdir())
        except OSError:
            continue
        if any(p.is_file() and p.suffix.lower() in SUPPORTED_SUFFIXES and not p.name.startswith(".") for p in children):
            yield current
        stack.extend(
            reversed([p for p in children if p.is_dir() and not p.name.startswith(".") and p.name != "results"])
        )


def folder_movies(data_folder: Path) -> list[Path]:
    """The movies of one data folder, as the experiment list lists them: a path image ("restrict to 1D"), a
    `*red*` file that is another movie's namesake, only when a mask is painted on it."""
    from natsort import natsorted

    from napari_gemscape2 import path1d
    from napari_gemscape2.io_formats import SUPPORTED_SUFFIXES

    files = [
        p for p in natsorted(data_folder.iterdir())
        if p.is_file() and not p.name.startswith(".") and p.suffix.lower() in SUPPORTED_SUFFIXES
    ]
    path_images = {
        match for p in files if "red" not in p.stem.lower()
        for match in [path1d.find_matching_path_image(p, files)] if match is not None
    }
    results_root = data_folder / "results"
    return [p for p in files if p not in path_images or has_mask(result_dir_for(results_root, p))]


# -- Why a run is not current ------------------------------------------------------------------------------------
def _track_reason(job: BatchJob, params) -> str:
    """Why `detect_track_is_current` said no, in a few words."""
    result_dir = job.result_dir
    if not has_result(result_dir):
        return "never tracked"
    if not (result_dir / TRACKS_FILENAME).exists():
        return "tracks gone (detections saved alone)"
    try:
        if mask_changed(result_dir, job.region_classes, job.mask_dir):
            return "mask repainted since its tracks were made"
        manifest = load_manifest(result_dir)
    except (OSError, ValueError, KeyError) as exc:
        return f"unreadable: {exc}"
    differ = settings_differences(manifest, params)
    if differ:
        return "made with other settings: " + ", ".join(differ)
    saved = manifest.get("params") or {}
    n_frames = saved.get("n_frames_in_file")
    if n_frames is None or list(saved.get("frame_range") or ()) != [0, n_frames]:
        return "tracked over part of the movie only"
    return "not what a run would write (channel or plane)"


def _analysis_reason(job: BatchJob) -> str:
    summary = load_diffusion_summary(job.result_dir)
    if summary is None:
        return "never analyzed"
    from napari_gemscape2.pooling import analysis_problem

    problem = analysis_problem(job.result_dir)
    return problem or "analyzed with other settings"


def _job_state(job: BatchJob, settings: ProjectSettings) -> UpdateItem:
    from napari_gemscape2.path1d import SPLINES_FILENAME, movie_path_image

    params = settings.detect_params(job.region)
    path_1d = params.path_1d is not None
    mask_dir = job.mask_dir or job.result_dir
    # A region the mask marks as 2D is run in 2D: it needs no path.
    if path_1d and not (job.region is not None and job.region in mask_two_d_classes(mask_dir)):
        if not has_mask(mask_dir):
            return UpdateItem(job, BLOCKED, "1D project: no mask painted on its path")
        if movie_path_image(mask_dir, job.image_path) is None and not (mask_dir / SPLINES_FILENAME).exists():
            return UpdateItem(job, BLOCKED, "1D project: no path image found for it")
    if has_result(job.result_dir) and job.region is not None:
        try:
            mask_changed(job.result_dir, job.region_classes, job.mask_dir)
        except ValueError as exc:
            return UpdateItem(job, BLOCKED, f"region painted with no pixels: {exc}")
    if not detect_track_is_current(job.result_dir, params, job.region_classes, job.mask_dir):
        return UpdateItem(job, TRACK, _track_reason(job, params))
    if not analysis_current(job.result_dir, settings.diffusion_settings(job.region)):
        return UpdateItem(job, ANALYZE, _analysis_reason(job))
    return UpdateItem(job, CURRENT)


def plan_update(
    settings: ProjectSettings,
    folder: Optional[Path] = None,
    progress: Optional[Callable[[int, int, str], None]] = None,
) -> UpdatePlan:
    """What bringing `folder` (default: the whole project) up to date takes, run by run. Reads only."""
    plan = UpdatePlan(settings)
    jobs: list[BatchJob] = []
    for data_folder in data_folders(folder or settings.folder):
        results_root = data_folder / "results"
        for movie in folder_movies(data_folder):
            own = result_dir_for(results_root, movie)
            if has_mask(own):
                names = mask_class_names(own)
                try:
                    folders = region_folders(names)
                except ValueError as exc:
                    plan.items.append(UpdateItem(BatchJob(movie, own), BLOCKED, str(exc)))
                    continue
                jobs += [BatchJob(movie, results_root / folders[name] / own.name, name, own) for name in names]
            elif settings.unmasked == "whole field":
                jobs.append(BatchJob(movie, own))
            else:
                plan.unmasked.append(movie)
    for index, job in enumerate(jobs):
        if progress is not None:
            progress(index, len(jobs), job.label)
        try:
            plan.items.append(_job_state(job, settings))
        except Exception as exc:  # noqa: BLE001 -- one unreadable bundle must not stop the survey
            plan.items.append(UpdateItem(job, TRACK, f"unreadable ({type(exc).__name__}: {exc})"))
    return plan


# -- Running it --------------------------------------------------------------------------------------------------
def run_update(
    plan: UpdatePlan,
    *,
    on_item: Optional[Callable[[int, int, UpdateItem], None]] = None,
    on_done: Optional[Callable[[UpdateItem, bool, str], None]] = None,
    cancel_event: Optional[threading.Event] = None,
) -> tuple[int, int]:
    """Run every item of `plan` that is not current, one at a time; one that fails is reported (`on_done`) and
    the rest go on. Returns `(n_ok, n_failed)`."""
    import spotsolve

    import napari_gemscape2
    from napari_gemscape2.results import package_provenance

    settings = plan.settings
    packages = package_provenance(spotsolve, napari_gemscape2)
    todo = plan.to_run
    n_ok = n_failed = 0
    for index, item in enumerate(todo):
        if cancel_event is not None and cancel_event.is_set():
            break
        if on_item is not None:
            on_item(index, len(todo), item)
        job = item.job
        try:
            notes, _n_tracks = run_job(
                job.image_path, job.result_dir, settings.detect_params(job.region), settings.diffusion_settings(job.region),
                packages=packages, region_classes=job.region_classes, mask_dir=job.mask_dir,
                skip_current=True, cancel_event=cancel_event,
            )
        except Exception as exc:  # noqa: BLE001 -- reported, and the rest go on
            n_failed += 1
            if on_done is not None:
                on_done(item, False, f"{type(exc).__name__}: {exc}")
            continue
        n_ok += 1
        if on_done is not None:
            on_done(item, True, "; ".join(notes))
    return n_ok, n_failed
