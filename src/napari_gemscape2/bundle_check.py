"""Is a results bundle sound? Every file read back, and the files checked against each other.

A bundle can go wrong in two ways (see `results` for its files):

- **broken**: a file that can't be read, has lost a column it must have, or is missing beside the others
  that need it. A save cut short (a crash, a full disk, a drive pulled out) used to leave a truncated
  file; saves are whole-or-nothing since (`results.atomic_path`), but older bundles may still have one.
  A bundle can also lose a file to an ordinary save: "Save detections" removes the tracks, since they were
  linked from the detections it replaces, and leaves any diffusion analysis made from those tracks behind.
- **out of date**: every file reads, but the saved diffusion analysis was fitted on other tracks than
  those saved now (re-tracked or re-linked since). Re-run it and save it again.

- **no movie**: every file reads, but the movie the bundle is of is no longer in the folder -- renamed,
  moved or deleted since. It can't be re-run, and the experiment list (Batch, Pool) doesn't see it. A movie
  renamed after it was analyzed leaves its old bundle behind beside the one under its new name; the check
  says which bundle it looks like a copy of (`orphans`).

and a **note** for what's harmless: a temporary file an interrupted save left behind.

`check_bundle` checks one bundle, `check_folder` every bundle under a folder, or one region's (`regions`: each
region's results folder, `results/<region>/`, and the movies' own folders); neither writes anything.
`gemscape2 check` and the experiment list's "Check…" button show the same report.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Iterable, Optional

import polars as pl
import tifffile

from napari_gemscape2 import results as R

BROKEN = "broken"
ORPHAN = "no movie"
STALE = "out of date"
NOTE = "note"
LEVELS = (BROKEN, ORPHAN, STALE, NOTE)

# What fixes each kind of problem, said once in the report rather than on every line.
RERUN_TRACKS = ("re-run Track and Save results, then Run and Save analysis in the Diffusion widget "
                "(or Batch from this movie → Redo all, for the whole region)")
RERUN_ANALYSIS = "Run and Save analysis again in the Diffusion widget (or Batch → Redo all, for the whole region)"


@dataclass(frozen=True)
class Problem:
    level: str  # BROKEN, STALE or NOTE
    message: str
    file: str = ""  # the file it is about, relative to the bundle, if one

    def __str__(self) -> str:
        return f"{self.file}: {self.message}" if self.file else self.message


def _json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def _csv(path: Path) -> pl.DataFrame:
    return pl.read_csv(path, infer_schema_length=None)


def _splines(path: Path):
    from napari_gemscape2.path1d import read_splines

    return read_splines(path, laid_out=False)


# Every file a bundle may hold: how to read it, and the columns a table must have.
_FILES: tuple[tuple[str, Callable, tuple[str, ...]], ...] = (
    (R.MANIFEST_FILENAME, _json, ()),
    (R.POINTS_FILENAME, pl.read_parquet, ("frame", "y", "x")),
    (R.TRACKS_FILENAME, pl.read_parquet, ("track_id", "frame", "y", "x")),
    (R.TRACKS_1D_FILENAME, pl.read_parquet, ("track_id", "frame", "path_segment", "path_s_px")),
    (R.LABELS_FILENAME, tifffile.imread, ()),
    (R.REGIONS_FILENAME, _json, ()),
    (R.MASK_LABELS_FILENAME, tifffile.imread, ()),
    (R.MASK_REGIONS_FILENAME, _json, ()),
    ("path.json", _json, ()),  # path1d.PATH_FILENAME
    ("splines.h5", _splines, ()),  # path1d.SPLINES_FILENAME
    ("kymographs.csv", _csv, ()),  # path1d.KYMOGRAPH_INDEX_FILENAME
    (R.DIFFUSION_SUMMARY_FILENAME, _json, ()),
    (R.TRACKS_SUMMARY_FILENAME, _csv, ("track_id", "posterior_status")),
    (R.LOGLIK_D_FILENAME, pl.read_parquet, ("track_id", "D_um2_s", "loglik")),
    (R.LOGLIK_ALPHA_D_FILENAME, pl.read_parquet, ("track_id",)),
    (R.PROFILE_ALPHA_FILENAME, pl.read_parquet, ("track_id",)),
    (R.SPATIAL_CLASSES_FILENAME, pl.read_parquet, ("track_id",)),
    (R.SPATIAL_CLASS_MAP_FILENAME, tifffile.imread, ()),
    (R.SPATIAL_CLASS_PROBABILITY_FILENAME, tifffile.imread, ()),
    (R.POPULATIONS_FILENAME, _csv, ()),
    (R.DISTRIBUTIONS_D_FILENAME, _csv, ()),
    (R.DISTRIBUTIONS_ALPHA_FILENAME, _csv, ()),
)
# A folder holding any of these is a bundle (or a movie's mask folder), and is checked.
_MARKERS = (R.MANIFEST_FILENAME, R.POINTS_FILENAME, R.TRACKS_FILENAME, R.DIFFUSION_SUMMARY_FILENAME,
            R.MASK_REGIONS_FILENAME, R.MASK_LABELS_FILENAME)
_DATA = (R.POINTS_FILENAME, R.TRACKS_FILENAME, R.DIFFUSION_SUMMARY_FILENAME)
_KYMOGRAPH_DIR = "kymographs"  # path1d.KYMOGRAPH_DIRNAME


def _first_line(exc: Exception) -> str:
    text = str(exc).strip().splitlines()
    return (text[0] if text else type(exc).__name__)[:200]


def _is_partial(name: str) -> bool:
    # "._x" are the macOS metadata files an exFAT drive keeps beside every file: not ours.
    return (name.startswith(".") and not name.startswith("._") and R.PARTIAL_MARK in name) or name.endswith(".h5.tmp")


def movie_names(folder: str | Path) -> set[str]:
    """The names the movies in `folder` give their bundles (`results.result_dir_for`: the file's stem)."""
    from napari_gemscape2.io_formats import SUPPORTED_SUFFIXES

    folder = Path(folder)
    if not folder.is_dir():
        return set()
    return {p.stem for p in folder.iterdir()
            if p.is_file() and not p.name.startswith(".") and p.suffix.lower() in SUPPORTED_SUFFIXES}


def _counts_of(bundle: Path) -> Optional[tuple]:
    try:
        params = R.load_manifest(bundle).get("params") or {}
    except Exception:
        return None
    key = (params.get("n_points"), params.get("n_tracks"), params.get("sigma_px"))
    return None if key[0] is None else key


def orphan_problem(bundle: Path, movies: set[str]) -> Optional[Problem]:
    """An `ORPHAN` problem when `bundle`'s movie is not among `movies` (`movie_names` of the movies' folder),
    else None. Names the sibling bundle (same region folder, same worm and field) it looks like a copy of:
    the same detections, tracks and sigma -- the movie renamed after it was analyzed."""
    if bundle.name in movies:
        return None
    from napari_gemscape2.pooling import guess_replicate

    twin = None
    mine = _counts_of(bundle)
    if mine is not None and bundle.parent.is_dir():
        replicate = guess_replicate(bundle.name)
        for other in sorted(bundle.parent.iterdir()):
            if (other != bundle and other.name in movies and guess_replicate(other.name) == replicate
                    and _counts_of(other) == mine):
                twin = other.name
                break
    message = ("its movie is not in the folder (renamed, moved or deleted since): it can't be re-run, and "
               "Batch and Pool leave it out")
    if twin is not None:
        message += (f". It looks like {twin}'s results under the movie's old name (the same {mine[0]} "
                    f"detections and {mine[1]} tracks): delete this folder")
    return Problem(ORPHAN, message)


def orphans(root: str | Path) -> list[Path]:
    """The bundles under the results folder `root` whose movie is not in its movies' folder (`root.parent`)."""
    root = Path(root)
    movies = movie_names(root.parent)
    return [b for b in find_bundles(root) if b != root and (b / R.MANIFEST_FILENAME).exists()
            and b.name not in movies]


def check_bundle(result_dir: str | Path, movies: Optional[set[str]] = None) -> list[Problem]:
    """Every problem found in the bundle at `result_dir` (nothing when it is sound), broken ones first.
    `movies`, the names of the movies in the folder (`movie_names`), also checks that its movie is there."""
    d = Path(result_dir)
    found: list[Problem] = []
    if movies is not None:
        orphan = orphan_problem(d, movies)
        if orphan is not None:
            found.append(orphan)

    def add(level: str, message: str, file: str = "") -> None:
        found.append(Problem(level, message, file))

    present = {name for name, _reader, _cols in _FILES if (d / name).is_file()}
    read: dict[str, object] = {}
    for name, reader, required in _FILES:
        if name not in present:
            continue
        try:
            value = reader(d / name)
        except Exception as exc:  # whatever a damaged file raises: polars, tifffile, h5py, json
            add(BROKEN, f"can't be read ({_first_line(exc)}) -- damaged or cut short", name)
            continue
        missing = [c for c in required if isinstance(value, pl.DataFrame) and c not in value.columns]
        if missing:
            have = ", ".join(value.columns[:6]) + (", …" if len(value.columns) > 6 else "")
            add(BROKEN, f"has no {', '.join(missing)} column (it has {have or 'none'}) -- not the file it should be",
                name)
            continue
        read[name] = value
    kymo_dir = d / _KYMOGRAPH_DIR
    if kymo_dir.is_dir():
        for path in sorted(kymo_dir.glob("segment_*.tif")):
            try:
                tifffile.imread(path)
            except Exception as exc:
                add(BROKEN, f"can't be read ({_first_line(exc)})", f"{_KYMOGRAPH_DIR}/{path.name}")

    has_data = any(name in present for name in _DATA)
    if has_data and R.MANIFEST_FILENAME not in present:
        add(BROKEN, "is missing: the bundle's save never finished -- " + RERUN_TRACKS, R.MANIFEST_FILENAME)
    if (R.TRACKS_FILENAME in present or R.MANIFEST_FILENAME in present) and R.POINTS_FILENAME not in present:
        add(BROKEN, "is missing (the detections every other table was made from)", R.POINTS_FILENAME)

    # The pairs written together, one of which is no use without the other.
    for a, b in ((R.LABELS_FILENAME, R.REGIONS_FILENAME), (R.REGIONS_FILENAME, R.LABELS_FILENAME),
                 (R.MASK_LABELS_FILENAME, R.MASK_REGIONS_FILENAME)):
        if a in present and b not in present:
            add(BROKEN, f"is missing beside {a}", b)

    analysis = R.DIFFUSION_SUMMARY_FILENAME in present
    tracks_saved = R.TRACKS_FILENAME in present
    if analysis and not tracks_saved:
        add(BROKEN, "is gone, but a diffusion analysis of it is still saved here: \"Save detections\" removes "
                    "the tracks, since they were linked from the detections it replaces -- " + RERUN_TRACKS,
            R.TRACKS_FILENAME)
    if R.TRACKS_1D_FILENAME in present and not tracks_saved:
        add(BROKEN, "has no tracks.parquet beside it to belong to", R.TRACKS_1D_FILENAME)
    if R.TRACKS_1D_FILENAME in present and "splines.h5" not in present:
        add(BROKEN, "is missing: the tracks are on a path that isn't saved -- " + RERUN_TRACKS, "splines.h5")
    manifest = read.get(R.MANIFEST_FILENAME)
    path_1d = isinstance(manifest, dict) and (manifest.get("params") or {}).get("path_1d")
    if path_1d and tracks_saved and R.TRACKS_1D_FILENAME not in present:
        add(BROKEN, "is missing: a 1D run's tracks on its path -- " + RERUN_TRACKS, R.TRACKS_1D_FILENAME)
    tracks, tracks_1d = read.get(R.TRACKS_FILENAME), read.get(R.TRACKS_1D_FILENAME)
    if isinstance(tracks, pl.DataFrame) and isinstance(tracks_1d, pl.DataFrame):
        keys = ["track_id", "frame"]
        a = tracks.select(pl.col(k).cast(pl.Int64) for k in keys)
        b = tracks_1d.select(pl.col(k).cast(pl.Int64) for k in keys)
        if a.join(b, on=keys, how="anti").height or b.join(a, on=keys, how="anti").height:
            add(BROKEN, "and tracks.parquet are different tracks: one was saved without the other -- "
                + RERUN_TRACKS, R.TRACKS_1D_FILENAME)
    if analysis:
        for name in (R.TRACKS_SUMMARY_FILENAME, R.LOGLIK_D_FILENAME):
            if name not in present:
                add(BROKEN, "is missing: the saved analysis is incomplete -- " + RERUN_ANALYSIS, name)

    # Only once every file it reads is sound: is the analysis still of the tracks saved now?
    if analysis and tracks_saved and not any(p.level == BROKEN for p in found):
        from napari_gemscape2.pooling import STALE_ANALYSIS, analysis_problem

        problem = analysis_problem(d)
        if problem == STALE_ANALYSIS:
            add(STALE, "its diffusion analysis was fitted on other tracks than those saved now (re-tracked or "
                       "re-linked since) -- " + RERUN_ANALYSIS, R.DIFFUSION_SUMMARY_FILENAME)
        elif problem:
            add(BROKEN, problem, R.DIFFUSION_SUMMARY_FILENAME)

    for folder in (d, kymo_dir):
        if folder.is_dir():
            for path in sorted(folder.iterdir()):
                if _is_partial(path.name):
                    add(NOTE, "a save that never finished left this behind; the file it was replacing is as it "
                              "was (safe to delete)", path.relative_to(d).as_posix())
    return sorted(found, key=lambda p: LEVELS.index(p.level))


# The region of a movie's own folder (`results/<movie>/`): its whole-field results and its mask, as opposed to a
# region's folder (`results/<region>/<movie>/`).
OWN_FOLDERS = "movies' own folders (whole field, masks)"


def results_root(folder: str | Path) -> Path:
    """The results folder of `folder`: its `results/` when it is a folder of movies, else itself."""
    folder = Path(folder)
    inner = folder / "results"
    return inner if inner.is_dir() and not any((folder / name).exists() for name in _MARKERS) else folder


def bundle_region(bundle: Path, root: Path) -> str:
    """Which region `bundle` belongs to under the results folder `root`: the name of its region's folder for
    `<root>/<region>/<movie>/`, `OWN_FOLDERS` for a movie's own `<root>/<movie>/` (or `root` itself)."""
    parts = Path(bundle).relative_to(root).parts
    return parts[0] if len(parts) >= 2 else OWN_FOLDERS


def regions(root: str | Path) -> list[str]:
    """The regions with bundles under the results folder `root`, region folders by name, then `OWN_FOLDERS`
    when a movie's own folder holds anything."""
    root = Path(root)
    found = {bundle_region(b, root) for b in find_bundles(root)}
    return sorted(found - {OWN_FOLDERS}, key=str.lower) + ([OWN_FOLDERS] if OWN_FOLDERS in found else [])


def find_bundles(root: str | Path) -> list[Path]:
    """Every folder under `root` (itself included) that holds a bundle or a movie's mask, in path order.
    Pooled folders, kymographs and hidden folders are passed over."""
    root = Path(root)
    found = []
    for folder, dirs, files in os.walk(root):
        dirs[:] = sorted(x for x in dirs if not x.startswith(".") and x not in ("pooled", _KYMOGRAPH_DIR))
        if any(name in files for name in _MARKERS):
            found.append(Path(folder))
    return sorted(found)


def check_folder(
    root: str | Path,
    progress: Optional[Callable[[int, int, Path], bool]] = None,
    region: Optional[str] = None,
) -> dict[Path, list[Problem]]:
    """`check_bundle` of every bundle `find_bundles` finds under `root`, sound ones included (with no problems)
    -- or, given a `region` (one of `regions(root)`), of that region's alone. `progress(i, n, bundle)` is
    called before each; returning False stops the check there. A results folder named "results" is a folder
    of movies' (`results_root`), whose bundles are also checked for their movie (`orphan_problem`)."""
    root = Path(root)
    bundles = find_bundles(root)
    if region is not None:
        bundles = [b for b in bundles if bundle_region(b, root) == region]
    movies = movie_names(root.parent) if root.name == "results" else None
    report: dict[Path, list[Problem]] = {}
    for i, bundle in enumerate(bundles):
        if progress is not None and progress(i, len(bundles), bundle) is False:
            break
        report[bundle] = check_bundle(bundle, None if bundle == root else movies)
    return report


def counts(report: dict[Path, list[Problem]]) -> dict[str, int]:
    """How many bundles are broken, out of date (and not broken), and sound, and how many have notes only."""
    out = {level: 0 for level in LEVELS} | {"fine": 0}
    for problems in report.values():
        levels = {p.level for p in problems}
        worst = next((level for level in LEVELS if level in levels), "fine")
        out[worst] += 1
    return out


def summary_line(report: dict[Path, list[Problem]]) -> str:
    n = counts(report)
    parts = [f"{len(report)} bundle{'s' if len(report) != 1 else ''} checked", f"{n['fine']} sound"]
    parts += [f"{n[level]} {level}" for level in LEVELS if n[level]]
    return ", ".join(parts)


def report_lines(report: dict[Path, list[Problem]], root: Optional[Path] = None) -> Iterable[str]:
    """The report as text: one block per bundle with problems, worst bundles first."""
    def worst(item):
        return min((LEVELS.index(p.level) for p in item[1]), default=len(LEVELS))

    for bundle, problems in sorted(report.items(), key=lambda item: (worst(item), str(item[0]))):
        if not problems:
            continue
        name = bundle.relative_to(root).as_posix() if root is not None and bundle.is_relative_to(root) else str(bundle)
        yield name or "."
        for p in problems:
            yield f"  [{p.level}] {p}"
