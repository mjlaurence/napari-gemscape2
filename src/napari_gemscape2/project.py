"""A project's settings: one detect+track and one diffusion analysis setting for every movie and region.

A project is a folder of experiments -- one data folder (movies + `results/`), or a folder holding several (one
per genotype, say) -- with a `gemscape2_project.toml` at its top. Every movie with a painted mask in it is run with
these settings, within each region it has painted (`update`, `gemscape2 update`, the experiment list's "Update
all…"), so no region's results are made with settings of their own and none is left out.

The file is written from one analyzed bundle (`project_from_bundle`: "Save as project settings" in the experiment
list, `gemscape2 project init --from <bundle>`), and can be edited by hand after:

    # gemscape2 project settings: every movie and region of this project is run with these.
    unmasked = "skip"            # movies with no painted mask: "skip", or "whole field" to run them whole
    reanalyze_on_save = true     # re-run the diffusion analysis of regions a "Save results" re-tracked
    two_d_regions = ["cell body"]  # of a 1D project: regions always run in 2D, whatever a mask marks

    [detect_track]               # DetectTrackParams; a key left out is its default
    sigma = 1.4
    camera_kwargs = { offset = 100.0 }   # no gain: each movie's is estimated from it
    point_filters = { se_pos = [-inf, 0.8] }  # [low, high]; ±inf = no bound
    ...

    [diffusion]                  # DiffusionSettings (the `gemscape2 diffusion` [diffusion] table)
    min_frames = 3
    grid = { D_min_um2_s = 1e-05, D_max_um2_s = 10.0, n_D = 601 }
    ...

What a bundle measured for its own movie is not a setting: a camera gain estimated from the movie, or a search
radius read off it, is left out, so each movie measures its own.
"""

from __future__ import annotations

import json
import math
import tomllib
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Optional

from napari_gemscape2.results import load_diffusion_summary, load_manifest, write_text

PROJECT_FILENAME = "gemscape2_project.toml"
UNMASKED_CHOICES = ("skip", "whole field")


@dataclass
class ProjectSettings:
    path: Path
    # `DetectTrackParams` keyword arguments, and `DiffusionSettings` ones (never `region_classes`: each run is
    # within its own region).
    detect_track: dict = field(default_factory=dict)
    diffusion: dict = field(default_factory=dict)
    unmasked: str = "skip"
    reanalyze_on_save: bool = True
    # Of a project run along paths (`detect_track.path_1d`): the regions run in 2D in every movie, whether
    # or not its mask marks them so (`Regions.two_d_classes`).
    two_d_regions: list[str] = field(default_factory=list)

    @property
    def folder(self) -> Path:
        return self.path.parent

    def detect_params(self, region: Optional[str] = None):
        """The `DetectTrackParams` of a run within `region` (of every run, when None)."""
        from napari_gemscape2.pipeline import DetectTrackParams

        params = DetectTrackParams(**self.detect_track)
        if region is not None and region in self.two_d_regions:
            params = replace(params, path_1d=None)
        return params

    def diffusion_settings(self, region: Optional[str] = None):
        from napari_gemscape2.diffusion_batch import DiffusionSettings

        return DiffusionSettings(**{**self.diffusion, "region_classes": [region] if region else None})


def find_project(folder: str | Path) -> Optional[Path]:
    """The project file governing `folder`: the nearest `gemscape2_project.toml` in it or above it."""
    folder = Path(folder).resolve()
    for candidate in (folder, *folder.parents):
        path = candidate / PROJECT_FILENAME
        if path.is_file():
            return path
    return None


# -- Reading and writing -----------------------------------------------------------------------------------------
NONE = "none"  # TOML has no null: a setting inside a table that is None is written as this string


def _from_toml(value):
    """A value read from the file as the settings hold it: the string "none" inside a table is None."""
    if isinstance(value, dict):
        return {k: None if v == NONE else _from_toml(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_from_toml(v) for v in value]
    return value


def _filters(spec) -> dict:
    """`{column: [low, high]}` as a `FilterSpec`: a bound of ±inf is no bound (None)."""
    return {col: tuple(None if isinstance(b, float) and math.isinf(b) else b for b in bounds)
            for col, bounds in (spec or {}).items()}


def load_project(path: str | Path) -> ProjectSettings:
    """Read and check a project file; raises ValueError saying what is wrong with it."""
    from napari_gemscape2.diffusion_batch import DiffusionSettings
    from napari_gemscape2.pipeline import DetectTrackParams, parse_flag_names

    path = Path(path)
    try:
        cfg = tomllib.loads(path.read_text(encoding="utf-8"))
    except (OSError, tomllib.TOMLDecodeError) as exc:
        raise ValueError(f"{path}: {exc}") from exc
    unknown = set(cfg) - {"detect_track", "diffusion", "unmasked", "reanalyze_on_save", "two_d_regions"}
    if unknown:
        raise ValueError(f"{path}: unknown settings {', '.join(sorted(unknown))}")
    detect = {k: (_filters(v) if k in ("point_filters", "track_filters") else _from_toml(v))
              for k, v in cfg.get("detect_track", {}).items()}
    if isinstance(detect.get("exclude_flags"), (list, str)):
        flags = detect["exclude_flags"]
        detect["exclude_flags"] = parse_flag_names(flags if isinstance(flags, str) else "|".join(flags))
    if isinstance(detect.get("detect_kwargs"), dict) and detect["detect_kwargs"].get("width") is not None:
        detect["detect_kwargs"] = {**detect["detect_kwargs"], "width": tuple(detect["detect_kwargs"]["width"])}
    diffusion = {k: (_filters(v) if k == "filters" else _from_toml(v)) for k, v in cfg.get("diffusion", {}).items()}
    diffusion.pop("region_classes", None)
    try:
        if "sigma" not in detect:
            raise ValueError("[detect_track] needs `sigma` (PSF width, px)")
        DetectTrackParams(**detect)
        unknown = set(diffusion) - DiffusionSettings.names()
        if unknown:
            raise ValueError(f"[diffusion] has unknown keys: {', '.join(sorted(unknown))}")
        DiffusionSettings(**diffusion).options()
    except TypeError as exc:
        raise ValueError(f"{path}: {exc}") from exc
    except ValueError as exc:
        raise ValueError(f"{path}: {exc}") from exc
    unmasked = cfg.get("unmasked", "skip")
    if unmasked not in UNMASKED_CHOICES:
        raise ValueError(f"{path}: `unmasked` must be one of {', '.join(map(repr, UNMASKED_CHOICES))}")
    two_d = cfg.get("two_d_regions", [])
    if not isinstance(two_d, list) or not all(isinstance(name, str) for name in two_d):
        raise ValueError(f"{path}: `two_d_regions` must be a list of region names")
    return ProjectSettings(path, detect, diffusion, unmasked, bool(cfg.get("reanalyze_on_save", True)), two_d)


def _toml(value) -> str:
    """A value as TOML: JSON for strings, numbers and booleans, arrays, inline tables; None as "none"."""
    if value is None:
        return json.dumps(NONE)
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, float):
        return "inf" if value == math.inf else "-inf" if value == -math.inf else repr(value)
    if isinstance(value, (list, tuple)):
        return "[" + ", ".join(_toml(v) for v in value) + "]"
    if isinstance(value, dict):
        return "{ " + ", ".join(f"{k if str(k).isidentifier() else json.dumps(str(k))} = {_toml(v)}"
                                for k, v in value.items()) + " }"
    return json.dumps(value)


def _bounds(spec: Optional[dict]) -> Optional[dict]:
    """A filter spec for TOML: a missing low bound is -inf, a missing high one inf."""
    if not spec:
        return spec
    return {col: [(-math.inf if lo is None else lo), (math.inf if hi is None else hi)] for col, (lo, hi) in spec.items()}


def write_project(path: str | Path, detect_track: dict, diffusion: dict, *, source: str = "",
                  unmasked: str = "skip", reanalyze_on_save: bool = True,
                  two_d_regions: Optional[list[str]] = None) -> Path:
    """Write a project file (replacing one there). Returns its path."""
    path = Path(path)
    if path.is_dir():
        path = path / PROJECT_FILENAME
    lines = ["# gemscape2 project settings: every movie and region under this folder is run with these",
             "# (\"Update all…\" in the experiment list, or `gemscape2 update <folder>`)."]
    if source:
        lines.append(f"# Written from {source}.")
    lines += [
        f"unmasked = {_toml(unmasked)}            # movies with no painted mask: \"skip\" or \"whole field\"",
        f"reanalyze_on_save = {_toml(reanalyze_on_save)}   # re-run the analysis of regions a Save results re-tracked",
        "# Of a project run along paths ([detect_track] path_1d): the regions always run in 2D, in every movie.",
        f"two_d_regions = {_toml(list(two_d_regions or []))}",
        "",
        "[detect_track]",
    ]
    for key, value in detect_track.items():
        if value is None:
            continue
        if key in ("point_filters", "track_filters"):
            value = _bounds(value)
            if not value:
                continue
        lines.append(f"{key} = {_toml(value)}")
    lines += ["", "[diffusion]"]
    for key, value in diffusion.items():
        if value is None or key == "region_classes":
            continue
        if key == "filters":
            value = _bounds(value)
            if not value:
                continue
        lines.append(f"{key} = {_toml(value)}")
    write_text(path, "\n".join(lines) + "\n")
    return path


def project_from_bundle(bundle: str | Path) -> tuple[dict, dict]:
    """The settings one analyzed bundle was made with, as a project's: `(detect_track, diffusion)`. A gain the
    bundle estimated from its own movie is left out (each movie estimates its own), as is its search radius
    when read off the movie (`detect_track_params_from_manifest` already leaves that out)."""
    from napari_gemscape2.diffusion_batch import settings_from_summary
    from napari_gemscape2.pipeline import detect_track_params_from_manifest

    bundle = Path(bundle)
    manifest = load_manifest(bundle)
    detect = detect_track_params_from_manifest(manifest)
    params = manifest.get("params") or {}
    if params.get("gain_source") == "estimated" and detect.get("camera_kwargs"):
        detect["camera_kwargs"] = {k: v for k, v in detect["camera_kwargs"].items() if k != "gain"}
    summary = load_diffusion_summary(bundle)
    if summary is None:
        raise ValueError(f"{bundle.name} has no saved diffusion analysis: run and save one first")
    diffusion = settings_from_summary(summary)
    diffusion.pop("region_classes", None)
    return detect, diffusion
