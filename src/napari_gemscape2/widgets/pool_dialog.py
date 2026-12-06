"""The experiment list's "Pool…": one region's saved diffusion analyses, across the folder's movies, pooled
into one population -- what `gemscape2 pool` does from a config, which this writes beside its output so the
pooling can be re-run from the command line.

Like "Batch from this movie…", it works one region at a time. The **Region** menu lists the regions the
folder's movies were analyzed within (each a results folder, `results/<region>/<movie>/`) -- say "anterior
proximal primary dendrite" -- plus the movies' own whole-field results when there are any. Picking one scans
its bundles and lays them out by **replicate**: what the region's movies are independent copies of, guessed
from each movie's name as the worm and the field (`pooling.guess_replicate`,
"<date>_..._worm2_posteriorproximal"). The "_pden_" and "_tden_" movies of one field share it, so the two
focal planes of a worm are one replicate, not two worms: their tracks are merged before anything is fitted.

The tree has a row per replicate with its movies under it. A replicate is ticked or not as a whole (or a
movie of it alone). Movies that can't be pooled yet are listed apart, greyed out, at the bottom, with why:
no saved analysis ("Save analysis" in the Diffusion widget), or one fitted on tracks that have changed since
(re-tracked: open the movie's region, Run and Save analysis again) -- checked when the region is picked
(`pooling.analysis_problem`), so one stale bundle shows here rather than failing the pooling. A movie's replicate is the second column: double-click it to fix a guess
(a typo in a file name keeps two planes apart), and the tree regroups. The line under it counts replicates
and movies.

The region is the sample: its population, and one per replicate, go to `results/pooled/<region>/` with
`pool.toml`. Pooling runs on a thread and lists the region's median D and each replicate's.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import polars as pl
from napari.qt.threading import thread_worker
from qtkit import flow_row, note_label, status_label, style_status_label
from qtpy.QtCore import Qt, QTimer
from qtpy.QtGui import QColor
from qtpy.QtWidgets import (
    QApplication,
    QCheckBox,
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QFileDialog,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QPushButton,
    QSpinBox,
    QTreeWidget,
    QTreeWidgetItem,
    QVBoxLayout,
)

from napari_gemscape2.pooling import (
    PoolSettings,
    analysis_problem,
    guess_replicate,
    load_pooled_bundle,
    run_pooling,
    write_pool,
    write_pool_config,
)
from napari_gemscape2.results import DIFFUSION_SUMMARY_FILENAME

POOLED_DIRNAME = "pooled"
POOL_CONFIG_FILENAME = "pool.toml"
# The region menu's entry for the movies' own (whole-field) bundles.
WHOLE_FIELD = "whole field (each movie's own results)"
_ROW = Qt.ItemDataRole.UserRole


@dataclass(frozen=True)
class PoolRow:
    """One saved bundle: `name` is what the pool calls it ("<region>/<movie>" for a region's bundle),
    `region` the region it was analyzed within (`WHOLE_FIELD` for a movie's own), `movie` its movie's name,
    `replicate` the starting guess."""

    image_path: Path
    bundle_dir: Path
    name: str
    region: str
    movie: str
    replicate: str
    analyzed: bool
    # Its movie is not in the folder any more (`bundle_check.orphans`): listed, never pooled.
    orphan: bool = False


# Why a bundle whose movie is gone can't be pooled (`PoolDialog.problem`).
NO_MOVIE = "its movie is not in the folder (renamed, moved or deleted): not pooled -- see Check…"


def pool_rows(
    movies: list[tuple[Path, Path, list[tuple[str, Path]]]], results_root: Path, orphans: list[Path] = ()
) -> list[PoolRow]:
    """The bundles of `movies`, each `(image_path, result_dir, bundles)` with `bundles` its saved
    `(name, folder)`s (`ExperimentEntry.bundles`); then `orphans`, bundles in the results folder whose movie
    is gone (`bundle_check.orphans`), listed so that a region shows them but never pooled."""
    rows = []
    for folder in map(Path, orphans):
        in_region = folder.parent != Path(results_root)
        rows.append(PoolRow(
            image_path=folder, bundle_dir=folder,
            name=f"{folder.parent.name}/{folder.name}" if in_region else folder.name,
            region=folder.parent.name if in_region else WHOLE_FIELD, movie=folder.name,
            replicate=guess_replicate(folder.name), analyzed=(folder / DIFFUSION_SUMMARY_FILENAME).exists(),
            orphan=True,
        ))
    for image_path, result_dir, bundles in movies:
        movie = Path(result_dir).name
        for name, folder in bundles:
            folder = Path(folder)
            in_region = folder.parent != Path(results_root)
            rows.append(PoolRow(
                image_path=Path(image_path),
                bundle_dir=folder,
                name=f"{folder.parent.name}/{folder.name}" if in_region else folder.name,
                region=name if in_region else WHOLE_FIELD,
                movie=movie,
                replicate=guess_replicate(movie),
                analyzed=(folder / DIFFUSION_SUMMARY_FILENAME).exists(),
            ))
    return rows


def region_names(rows: list[PoolRow]) -> list[str]:
    """The regions `rows` were analyzed within, those with a saved analysis first, the whole field last."""
    names = sorted({r.region for r in rows if r.region != WHOLE_FIELD},
                   key=lambda n: (not any(r.analyzed for r in rows if r.region == n), n.lower()))
    return names + ([WHOLE_FIELD] if any(r.region == WHOLE_FIELD for r in rows) else [])


@thread_worker(start_thread=False)
def _pool_worker(inputs: list[tuple[PoolRow, str, str]], settings: PoolSettings, results_root: Path, out_dir: Path):
    return pool_inputs(inputs, settings, results_root, out_dir)


def pool_inputs(
    inputs: list[tuple[PoolRow, str, str]], settings: PoolSettings, results_root: Path, out_dir: Path
) -> tuple[dict, pl.DataFrame]:
    """Load each `(row, sample, replicate)`'s saved analysis, pool them (`pooling.run_pooling`) and write the
    pooled tables and the `gemscape2 pool` config to `out_dir`. Returns the summary and the populations.
    Raises ValueError naming every bundle that could not be read."""
    bundles, problems = [], []
    for row, sample, replicate in inputs:
        try:
            bundles.append(load_pooled_bundle(row.bundle_dir, sample, replicate=replicate, name=row.name))
        except (ValueError, OSError) as exc:
            problems.append(f"{row.name}: {exc}")
    if problems:
        raise ValueError("\n".join(problems))
    result = run_pooling(bundles, settings)
    write_pool(out_dir, result)
    write_pool_config(
        out_dir / POOL_CONFIG_FILENAME,
        results_root=results_root,
        inputs=[(row.image_path, row.name, sample, replicate) for row, sample, replicate in inputs],
        settings=settings,
        output=out_dir,
    )
    return result.summary, result.populations


class PoolDialog(QDialog):
    """Pool one region's saved analyses, its movies grouped by replicate (see the module)."""

    def __init__(self, rows: list[PoolRow], results_root: Path, region: Optional[str] = None, parent=None) -> None:
        super().__init__(parent)
        self.setWindowTitle("Pool analyses")
        self.setModal(False)
        self.resize(760, 620)
        self.rows = rows
        self.results_root = Path(results_root)
        self._worker = None
        self._building = False
        # Per bundle: the replicate it was moved to, and whether it is ticked -- kept across regions.
        self._replicate = {r.bundle_dir: r.replicate for r in rows}
        self._ticked = {r.bundle_dir: r.analyzed and not r.orphan for r in rows}
        # Why a saved analysis can't be pooled ("" when it can), checked a region at a time.
        self._problems: dict[Path, str] = {}
        self._out_dirs: dict[str, Path] = {}

        self.region = QComboBox()
        for name in region_names(rows):
            members = [r for r in rows if r.region == name]
            members = [r for r in members if not r.orphan]
            n_ok = sum(r.analyzed for r in members)
            self.region.addItem(f"{name}   ({n_ok} of {len(members)} movies analyzed)", name)
        font = self.region.font()
        font.setBold(True)
        self.region.setFont(font)
        self.region.setToolTip("The region to pool: its bundles across the folder's movies, as one sample.")
        if region is not None and self.region.findData(region) >= 0:
            self.region.setCurrentIndex(self.region.findData(region))
        self.region.currentIndexChanged.connect(lambda _i: self._show_region())
        region_row = QHBoxLayout()
        label = QLabel("Region:")
        label.setFont(font)
        region_row.addWidget(label)
        region_row.addWidget(self.region, 1)

        intro = note_label(
            "The region's movies pooled into one population of D. Movies of one worm's field -- its two focal "
            "planes -- are one <b>replicate</b>, merged before fitting, so they count once. Replicates are "
            "guessed from the file names; double-click a movie's replicate to fix one."
        )
        intro.setTextFormat(Qt.TextFormat.RichText)

        self.tree = QTreeWidget()
        self.tree.setColumnCount(2)
        self.tree.setHeaderLabels(["replicate · movie", "replicate"])
        self.tree.header().setSectionResizeMode(0, QHeaderView.ResizeMode.Stretch)
        self.tree.header().setSectionResizeMode(1, QHeaderView.ResizeMode.Interactive)
        self.tree.header().resizeSection(1, 220)
        self.tree.setEditTriggers(QTreeWidget.EditTrigger.NoEditTriggers)
        self.tree.itemDoubleClicked.connect(self._edit_replicate)
        self.tree.itemChanged.connect(self._on_item_changed)

        self.summary = status_label("")

        self.ensemble = QCheckBox("ensemble MSD")
        self.ensemble.setToolTip(
            "Also average the region's tracks' MSDs (exposure treated as 0: no blur model),\n"
            "computed to the lag at the right, D fitted over its first lags and α over all of it."
        )
        self.max_lag = QSpinBox()
        self.max_lag.setRange(3, 1000)
        self.max_lag.setValue(10)
        self.d_points = QSpinBox()
        self.d_points.setRange(3, 1000)
        self.d_points.setValue(3)
        for box in (self.max_lag, self.d_points):
            box.setEnabled(False)
        self.ensemble.toggled.connect(self.max_lag.setEnabled)
        self.ensemble.toggled.connect(self.d_points.setEnabled)
        ensemble_row = flow_row(self.ensemble, QLabel("to lag"), self.max_lag, QLabel("· D over the first"),
                                self.d_points)

        self.out_label = QLabel()
        self.out_label.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        change = QPushButton("Change…")
        change.clicked.connect(self._choose_output)
        out_row = QHBoxLayout()
        out_row.addWidget(QLabel("output:"))
        out_row.addWidget(self.out_label, 1)
        out_row.addWidget(change)

        self.status = status_label("")
        self.result_text = note_label("")
        self.result_text.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)

        self.buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Close)
        self.pool_button = self.buttons.addButton("Pool", QDialogButtonBox.ButtonRole.ActionRole)
        self.pool_button.clicked.connect(self._start)
        self.buttons.rejected.connect(self.close)

        layout = QVBoxLayout(self)
        layout.addLayout(region_row)
        layout.addWidget(intro)
        layout.addWidget(self.tree, 1)
        layout.addWidget(self.summary)
        layout.addWidget(ensemble_row)
        layout.addLayout(out_row)
        layout.addWidget(self.status)
        layout.addWidget(self.result_text)
        layout.addWidget(self.buttons)
        self._show_region()

    # -- the region on screen --

    def current_region(self) -> Optional[str]:
        return self.region.currentData()

    def region_rows(self) -> list[PoolRow]:
        return [r for r in self.rows if r.region == self.current_region()]

    @property
    def out_dir(self) -> Path:
        """`results/pooled/<region's folder>/` unless changed."""
        region = self.current_region()
        if region in self._out_dirs:
            return self._out_dirs[region]
        members = self.region_rows()
        folder = members[0].bundle_dir.parent.name if members and region != WHOLE_FIELD else "whole field"
        return self.results_root / POOLED_DIRNAME / folder

    def _show_region(self) -> None:
        self.status.setText("")
        self.result_text.setText("")
        self.out_label.setText(str(self.out_dir))
        self._check_region()
        self._rebuild_tree()

    def _check_region(self) -> None:
        """Check the saved analyses of the region's movies not checked yet."""
        todo = [r for r in self.region_rows() if r.analyzed and not r.orphan and r.bundle_dir not in self._problems]
        if not todo:
            return
        QApplication.setOverrideCursor(Qt.CursorShape.WaitCursor)
        try:
            for row in todo:
                self._problems[row.bundle_dir] = analysis_problem(row.bundle_dir)
        finally:
            QApplication.restoreOverrideCursor()

    def problem(self, row: PoolRow) -> str:
        """Why `row` can't be pooled, or ""."""
        if row.orphan:
            return NO_MOVIE
        return self._problems.get(row.bundle_dir, "") if row.analyzed else "no saved analysis"

    def _rebuild_tree(self) -> None:
        """One row per replicate, its movies under it; those that can't be pooled apart, greyed out."""
        self._building = True
        self.tree.clear()
        groups: dict[str, list[PoolRow]] = {}
        rows = sorted(self.region_rows(), key=lambda r: r.movie)
        for row in rows:
            if not self.problem(row):
                groups.setdefault(self._replicate[row.bundle_dir], []).append(row)
        for replicate in sorted(groups, key=str.lower):
            members = groups[replicate]
            top = QTreeWidgetItem([replicate, f"{len(members)} movie{'s' if len(members) != 1 else ''}"])
            top.setToolTip(0, replicate)
            top.setFlags(Qt.ItemFlag.ItemIsEnabled | Qt.ItemFlag.ItemIsUserCheckable | Qt.ItemFlag.ItemIsAutoTristate)
            self.tree.addTopLevelItem(top)
            for row in members:
                rest = row.movie[len(replicate):].strip("_") if row.movie.startswith(replicate) else row.movie
                child = QTreeWidgetItem([rest or row.movie, replicate])
                child.setData(0, _ROW, row)
                child.setToolTip(0, f"{row.movie}\n{row.bundle_dir}")
                child.setToolTip(1, "Double-click to move this movie to another replicate")
                child.setFlags(Qt.ItemFlag.ItemIsEnabled | Qt.ItemFlag.ItemIsUserCheckable | Qt.ItemFlag.ItemIsEditable)
                child.setCheckState(0, Qt.CheckState.Checked if self._ticked[row.bundle_dir] else Qt.CheckState.Unchecked)
                top.addChild(child)
            top.setExpanded(True)
        waiting = [r for r in rows if self.problem(r)]
        if waiting:
            grey = QColor("gray")
            top = QTreeWidgetItem([f"can't pool yet ({len(waiting)})", ""])
            top.setToolTip(0, "Open each in napari (this region), Run the Diffusion widget's analysis and press "
                              "Save analysis to pool it")
            top.setFlags(Qt.ItemFlag.ItemIsEnabled)
            for column in (0, 1):
                top.setForeground(column, grey)
            self.tree.addTopLevelItem(top)
            for row in waiting:
                child = QTreeWidgetItem([row.movie, self.problem(row)])
                child.setFlags(Qt.ItemFlag.ItemIsEnabled)
                for column in (0, 1):
                    child.setForeground(column, grey)
                    child.setToolTip(column, f"{row.bundle_dir}\n{self.problem(row)}")
                top.addChild(child)
            top.setExpanded(True)
        self._building = False
        self._update_summary()

    def _edit_replicate(self, item: QTreeWidgetItem, column: int) -> None:
        if item.parent() is not None and column == 1:
            self.tree.editItem(item, 1)

    def _on_item_changed(self, item: QTreeWidgetItem, column: int) -> None:
        if self._building:
            return
        row = item.data(0, _ROW)
        if row is None:
            self._sync_ticks()
            return
        if column == 1:
            new = item.text(1).strip() or row.movie
            if new != self._replicate[row.bundle_dir]:
                self._replicate[row.bundle_dir] = new
                QTimer.singleShot(0, self._rebuild_tree)  # regroup once the editor has closed
                return
        self._sync_ticks()

    def _sync_ticks(self) -> None:
        for i in range(self.tree.topLevelItemCount()):
            top = self.tree.topLevelItem(i)
            for j in range(top.childCount()):
                child = top.child(j)
                row = child.data(0, _ROW)
                if row is not None:
                    self._ticked[row.bundle_dir] = child.checkState(0) == Qt.CheckState.Checked
        self._update_summary()

    # -- what is asked --

    def inputs(self) -> list[tuple[PoolRow, str, str]]:
        """`(row, sample, replicate)` for every ticked movie of the region: the region is the sample."""
        sample = self.current_region()
        return [(r, sample, self._replicate[r.bundle_dir]) for r in self.region_rows()
                if not self.problem(r) and self._ticked[r.bundle_dir]]

    def settings(self) -> PoolSettings:
        if not self.ensemble.isChecked():
            return PoolSettings()
        max_lag = self.max_lag.value()
        return PoolSettings(ensemble_msd=True, ensemble_max_lag=max_lag,
                            ensemble_n_points=min(self.d_points.value(), max_lag))

    def _update_summary(self) -> None:
        inputs = self.inputs()
        members = self.region_rows()
        gone = sum(r.orphan for r in members)
        missing = sum(not r.analyzed for r in members if not r.orphan)
        stale = sum(bool(self.problem(r)) for r in members if r.analyzed and not r.orphan)
        tail = f" · {missing} movie{'s' if missing != 1 else ''} with no saved analysis" if missing else ""
        tail += f" · {stale} to re-analyze" if stale else ""
        tail += f" · {gone} whose movie is gone" if gone else ""
        if not inputs:
            self.summary.setText("nothing ticked" + tail)
            style_status_label(self.summary, "caution")
            self.pool_button.setEnabled(False)
            return
        counts: dict[str, int] = {}
        for _row, _sample, replicate in inputs:
            counts[replicate] = counts.get(replicate, 0) + 1
        merged = sum(1 for n in counts.values() if n > 1)
        self.summary.setText(
            f"{len(counts)} replicate{'s' if len(counts) != 1 else ''} from {len(inputs)} movies"
            + (f" ({merged} of several movies)" if merged else "") + tail
        )
        style_status_label(self.summary, "neutral")
        self.pool_button.setEnabled(self._worker is None)

    def _choose_output(self) -> None:
        folder = QFileDialog.getExistingDirectory(self, "Pooled results folder", str(self.out_dir))
        if folder:
            self._out_dirs[self.current_region()] = Path(folder)
            self.out_label.setText(folder)

    # -- the run --

    def _start(self) -> None:
        inputs = self.inputs()
        if not inputs:
            return
        self.status.setText(f"pooling {len(inputs)} movies of {self.current_region()}…")
        style_status_label(self.status)
        self.pool_button.setEnabled(False)
        self.region.setEnabled(False)
        worker = _pool_worker(inputs, self.settings(), self.results_root, self.out_dir)
        worker.returned.connect(lambda result, out=self.out_dir: self._done(result, out))
        worker.errored.connect(self._failed)
        self._worker = worker
        worker.start()

    def _done(self, result: tuple[dict, pl.DataFrame], out_dir: Path) -> None:
        self._worker = None
        self.region.setEnabled(True)
        summary, populations = result
        n_movies = sum(len(v) for v in summary["samples"].values())
        self.status.setText(f"pooled {n_movies} movies as {len(summary['replicates'])} replicates → {out_dir}")
        style_status_label(self.status, "ok")
        self.result_text.setText(_populations_text(summary, populations))
        self._update_summary()

    def _failed(self, exc: Exception) -> None:
        self._worker = None
        self.region.setEnabled(True)
        self.status.setText(f"could not pool:\n{exc}")
        style_status_label(self.status, "error")
        self._update_summary()


def _populations_text(summary: dict, populations: pl.DataFrame) -> str:
    """The region's log-normal median D with its interval, and each replicate's own."""

    def line(row: dict) -> str:
        median, lo, hi = (row.get(k) for k in ("lognormal_D_median_um2_s", "lognormal_D_median_low_um2_s",
                                               "lognormal_D_median_high_um2_s"))
        d = "—" if median is None else f"{median:.3g} [{lo:.3g}–{hi:.3g}] µm²/s"
        return f"{row['group']}: median D {d} · {row['n_tracks']} tracks"

    lines = []
    for sample in summary["samples"]:
        rows = populations.filter(pl.col("sample") == sample)
        own = rows.filter(pl.col("by") == "sample").to_dicts()
        reps = rows.filter(pl.col("by") == "replicate").to_dicts()
        if own:
            lines.append(line(own[0]))
        lines += ["    " + line(r) for r in reps]
    return "\n".join(lines)
