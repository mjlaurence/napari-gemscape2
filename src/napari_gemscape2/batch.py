"""Batch runs from a template bundle: the headless steps the `gemscape2`
CLI and the experiment list's "Batch from this movie…" dialog share.

A batch reuses one movie's saved settings -- its manifest for
detect+track (`pipeline.detect_track_params_from_manifest`), its
`diffusion_summary.json` for the diffusion analysis
(`diffusion_batch.settings_from_summary`) -- on other movies, so both
entry points write the same bundles. `write_batch_config` records a GUI
batch as the TOML config the CLI reads, so it can be re-run headless.

Regions are each movie's own (`movie_mask`). A template analyzed over
the whole field leaves them at that: a movie with a painted mask is
restricted to it, one without is analyzed whole. A template analyzed
within regions ("restrict to regions" on, so its bundle has
`regions.json`) asks more: `template_region_classes` are its regions'
names, only a movie whose own mask has a region of each name can be
run, and it is run within those regions alone.

`detect_track_is_current` (and `diffusion_batch.analysis_is_current`) say
whether a movie's saved results are already what a step would write, so
a batch can leave them alone.
"""

from __future__ import annotations

import json
import os
import threading
from dataclasses import asdict
from pathlib import Path
from typing import Iterable, Optional, Sequence

import numpy as np

from napari_gemscape2.pipeline import (
    DEFAULT_CAMERA_KWARGS,
    DEFAULT_DETECT_KWARGS,
    DetectTrackParams,
    ProgressCallback,
    detect_track_params_from_manifest,
    run_detect_track,
)
from napari_gemscape2.regions import Regions, keep_classes
from napari_gemscape2.results import (
    TRACKS_FILENAME,
    build_manifest,
    has_result,
    load_manifest,
    load_mask,
    load_regions,
    result_class_names,
    same_mask,
    write_result,
)


def template_region_classes(template: str | Path) -> Optional[list[str]]:
    """The names of the regions the template's results were made within,
    or None for a template analyzed over the whole field."""
    return result_class_names(template) or None


def quoted(names: Iterable[str]) -> str:
    """Region names as a message shows them: `"cell body", "nucleus"`."""
    return ", ".join(f'"{name}"' for name in names)


def missing_classes(present: Iterable[str], region_classes: Optional[Sequence[str]]) -> list[str]:
    """Which of `region_classes` are not among the names `present`."""
    present = set(present)
    return [name for name in region_classes or () if name not in present]


def movie_mask(
    result_dir: str | Path, region_classes: Optional[Sequence[str]] = None
) -> tuple[Optional[np.ndarray], Optional[Regions]]:
    """The mask `(labels, regions)` a batch run of this movie is
    restricted to. Without `region_classes` that is the movie's own mask
    (`results.load_mask`), `(None, None)` for the whole field. With them
    -- a template analyzed within regions of those names -- it is the
    movie's regions of those names and nothing else; raises ValueError
    for a movie that has no mask, or whose mask lacks one of the names."""
    labels, regions = load_mask(result_dir)
    if not region_classes:
        return labels, regions
    if labels is None:
        raise ValueError(
            f"no regions mask painted for this movie -- the template was analyzed within {quoted(region_classes)}"
        )
    labels, regions = keep_classes(labels, regions, region_classes)
    missing = missing_classes(regions.class_names(), region_classes)
    if missing:
        raise ValueError(f"its mask has no region named {quoted(missing)}")
    return labels, regions


def detect_track_bundle(
    image_path: Path,
    result_dir: Path,
    params: DetectTrackParams,
    *,
    packages: dict,
    pixel_size_um: Optional[float] = None,
    dt_s: Optional[float] = None,
    exposure_s: Optional[float] = None,
    progress_callback: Optional[ProgressCallback] = None,
    cancel_event: Optional[threading.Event] = None,
    region_classes: Optional[Sequence[str]] = None,
) -> dict:
    """Detect+track one movie and write its bundle to `result_dir`.
    Returns the manifest's `params` (units, their sources, counts).

    The movie's mask saved in `result_dir` (`results.save_mask`, painted
    in the widget) restricts the run to its regions and is kept in the
    bundle as the results' mask; without one the whole field is analyzed.
    With `region_classes` the run is restricted to the mask's regions of
    those names alone (`movie_mask`, which raises ValueError when the
    movie has none), and the manifest records them."""
    labels, regions = movie_mask(result_dir, region_classes)
    points_df, tracks_df, manifest_extra = run_detect_track(
        image_path,
        params,
        pixel_size_um=pixel_size_um,
        dt_s=dt_s,
        exposure_s=exposure_s,
        progress_callback=progress_callback,
        cancel_event=cancel_event,
        labels=labels,
        regions=regions,
    )
    # What makes this bundle's mask differ from the movie's own, when it
    # does (`results.mask_is_stale` reads it).
    manifest_extra["region_classes"] = list(region_classes) if region_classes else None
    manifest = build_manifest(
        result_id=result_dir.name,
        source_image_path=image_path,
        params=manifest_extra,
        packages=packages,
    )
    write_result(result_dir, points_df, tracks_df, manifest, labels=labels, regions=regions)
    return manifest_extra


def _settings_key(params: DetectTrackParams) -> dict:
    """`params` as a batch compares them: every setting a run's output
    depends on, with the defaults a run fills in filled in. Not the
    threads, nor the frame range (`detect_track_is_current` checks the
    movie's own)."""
    record = asdict(params)
    del record["n_threads"], record["frame_range"]
    record["camera_kwargs"] = {**DEFAULT_CAMERA_KWARGS, **(record["camera_kwargs"] or {})}
    if record["detect_kwargs"] is None:
        record["detect_kwargs"] = dict(DEFAULT_DETECT_KWARGS)
    # Tuples and lists alike, as a manifest read back has them.
    return json.loads(json.dumps(record, sort_keys=True))


def detect_track_is_current(
    result_dir: str | Path,
    params: DetectTrackParams,
    region_classes: Optional[Sequence[str]] = None,
) -> bool:
    """Whether the bundle in `result_dir` already holds what
    `detect_track_bundle` would write with `params` (a template's): tracks
    made with the same settings, over the whole movie, within the mask
    this run would use (`movie_mask`). The package versions are not
    compared, nor is the movie file itself."""
    result_dir = Path(result_dir)
    if not has_result(result_dir) or not (result_dir / TRACKS_FILENAME).exists():
        return False
    try:
        manifest = load_manifest(result_dir)
        saved = manifest.get("params") or {}
        if _settings_key(DetectTrackParams(**detect_track_params_from_manifest(manifest))) != _settings_key(params):
            return False
        # A batch runs every frame of the first channel and plane.
        n_frames = saved.get("n_frames_in_file")
        if n_frames is None or list(saved.get("frame_range") or ()) != [0, n_frames]:
            return False
        if saved.get("channel", 0) != 0 or saved.get("z_index", 0) != 0:
            return False
        return same_mask(movie_mask(result_dir, region_classes), load_regions(result_dir))
    except (OSError, TypeError, ValueError, KeyError):
        # Unreadable, or a movie this run could not use: not current.
        return False


def _relative(path: Path, base: Path) -> str:
    """`path` relative to `base` when it is inside `base`'s parent -- the
    usual `<data>/results/` layout -- so the config moves with the data;
    absolute otherwise."""
    path, base = Path(path).resolve(), Path(base).resolve()
    if path.is_relative_to(base.parent):
        return os.path.relpath(path, base)
    return str(path)


def write_batch_config(
    config_path: Path,
    *,
    results_root: Path,
    template: Path,
    inputs: Iterable[tuple[Path, str]],
    diffusion: bool,
    region_classes: Optional[Sequence[str]] = None,
) -> None:
    """Write the TOML config `gemscape2 detect-track`/`diffusion` read
    for this batch: `template` supplies the settings, `inputs` are
    `(image_path, result_id)` pairs, `region_classes` the region names
    each movie is run within (a template analyzed within regions). Paths
    are relative to the config's own folder."""
    base = config_path.parent

    def s(value: str) -> str:
        # A JSON string is a valid TOML basic string.
        return json.dumps(value)

    lines = [
        "# Written by the experiment list's \"Batch from this movie…\".",
        "# Settings come from the template bundle; re-run with",
        "#   gemscape2 detect-track <this file>",
    ]
    if diffusion:
        lines.append("#   gemscape2 diffusion <this file>")
    lines += [
        f"results_root = {s(_relative(results_root, base))}",
        f"template = {s(_relative(template, base))}",
    ]
    if region_classes:
        lines += [
            "# Each movie is run within its regions of these names only, and",
            "# needs one of each painted in its mask.",
            f"region_classes = [{', '.join(s(name) for name in region_classes)}]",
        ]
    for image_path, result_id in inputs:
        lines += [
            "",
            "[[inputs]]",
            f"path = {s(_relative(image_path, base))}",
            f"result_id = {s(result_id)}",
        ]
    config_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
