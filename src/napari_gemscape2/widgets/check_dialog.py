"""The experiment list's "Check…": the folder's results bundles read back (`bundle_check.check_folder`), and
the broken or out-of-date ones listed -- before pooling, a batch or anything downstream trips on them.

Like "Pool…", it works region by region. The **Region** menu lists the folder's region results folders
("cell body", "anterior proximal primary dendrite", ...) plus the movies' own folders (whole-field results and
the painted masks), and "All regions"; it opens on the region on screen. Picking one checks that region's
bundles (once: "Check again" re-reads them) -- or, after "All regions" has been checked, shows its share of
that.

One row per bundle with problems, worst first (broken, then out of date, then notes), its problems under it
with what fixes them: "Batch from this movie…" with "Redo all" re-runs a whole region. "Copy report" puts the
same text `gemscape2 check` prints on the clipboard. The check only reads: nothing is fixed or deleted from
here.
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional

from qtkit import note_label, status_color, status_label, style_status_label
from qtpy.QtCore import Qt
from qtpy.QtWidgets import (
    QApplication,
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QProgressDialog,
    QPushButton,
    QTreeWidget,
    QTreeWidgetItem,
    QVBoxLayout,
)

from napari_gemscape2.bundle_check import (
    BROKEN,
    LEVELS,
    NOTE,
    ORPHAN,
    STALE,
    Problem,
    bundle_region,
    check_folder,
    regions,
    report_lines,
    summary_line,
)

ALL_REGIONS = "All regions"
_LEVEL_STATUS = {BROKEN: "error", ORPHAN: "error", STALE: "caution", NOTE: "inactive"}


def run_check(root: Path, region: Optional[str] = None, parent=None) -> Optional[dict[Path, list[Problem]]]:
    """`check_folder(root, region=region)` under a progress dialog that can cancel it (None when cancelled)."""
    progress = QProgressDialog("Checking results bundles…", "Cancel", 0, 0, parent)
    progress.setWindowTitle("Check results")
    progress.setWindowModality(Qt.WindowModality.WindowModal)
    progress.setMinimumDuration(300)

    def step(i: int, n: int, bundle: Path) -> bool:
        progress.setMaximum(n)
        progress.setValue(i)
        progress.setLabelText(f"Checking {bundle.name}…")
        QApplication.processEvents()
        return not progress.wasCanceled()

    try:
        report = check_folder(root, step, region=region)
    finally:
        cancelled = progress.wasCanceled()
        progress.close()
    return None if cancelled else report


class CheckDialog(QDialog):
    """`root` is the results folder; `region` the one to open on (one of `bundle_check.regions`), else all."""

    def __init__(self, root: Path, region: Optional[str] = None, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Check results")
        self.resize(820, 520)
        self.root = Path(root)
        self.report: dict[Path, list[Problem]] = {}
        # What has been checked: per region, and everything at once.
        self._checked: dict[str, dict[Path, list[Problem]]] = {}
        layout = QVBoxLayout(self)
        layout.addWidget(note_label(
            "Every file of every results bundle in the region, read back. Broken: a file that can't be read, "
            "has lost a column, or is missing beside the others. No movie: its movie is no longer in the folder "
            "(renamed?). Out of date: the saved diffusion analysis was fitted on other tracks than those saved now. To redo a region, open one of its movies and use "
            "\"Batch from this movie…\" → Redo all. Nothing is changed from here."
        ))
        self.region_menu = QComboBox()
        self.region_menu.addItems([ALL_REGIONS, *regions(self.root)])
        self.recheck_button = QPushButton("Check again")
        self.recheck_button.setToolTip("Read the region's bundles again (after re-running some of them, say).")
        self.recheck_button.clicked.connect(self._recheck)
        row = QHBoxLayout()
        row.addWidget(QLabel("Region:"))
        row.addWidget(self.region_menu, 1)
        row.addWidget(self.recheck_button)
        layout.addLayout(row)
        self.summary = status_label()
        layout.addWidget(self.summary)
        self.tree = QTreeWidget()
        self.tree.setHeaderLabels(["Bundle / file", "Problem"])
        self.tree.setWordWrap(True)
        self.tree.header().setSectionResizeMode(0, QHeaderView.ResizeMode.ResizeToContents)
        self.tree.header().setStretchLastSection(True)
        layout.addWidget(self.tree, 1)
        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Close)
        self.copy_button = QPushButton("Copy report")
        self.copy_button.clicked.connect(self._copy)
        buttons.addButton(self.copy_button, QDialogButtonBox.ButtonRole.ActionRole)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)
        index = self.region_menu.findText(region) if region else 0
        self.region_menu.setCurrentIndex(max(index, 0))
        self.region_menu.currentIndexChanged.connect(self._pick)
        self._pick()

    def region(self) -> Optional[str]:
        """The region picked, None for all of them."""
        text = self.region_menu.currentText()
        return None if text == ALL_REGIONS else text

    def _pick(self, *_args) -> None:
        region = self.region()
        key = region or ALL_REGIONS
        if key not in self._checked and region is not None and ALL_REGIONS in self._checked:
            # Its share of a check of everything.
            self._checked[key] = {b: p for b, p in self._checked[ALL_REGIONS].items()
                                  if bundle_region(b, self.root) == region}
        if key not in self._checked:
            report = run_check(self.root, region, parent=self)
            if report is None:
                self.report = {}
                self.tree.clear()
                style_status_label(self.summary, "neutral")
                self.summary.setText("check cancelled -- pick the region again or press Check again")
                self.copy_button.setEnabled(False)
                return
            self._checked[key] = report
        self.report = self._checked[key]
        self._fill()

    def _recheck(self) -> None:
        region = self.region()
        if region is None:
            self._checked.clear()
        else:
            self._checked.pop(region, None)
            self._checked.pop(ALL_REGIONS, None)
        self._pick()

    def _name(self, bundle: Path) -> str:
        """The bundle as listed: its movie, under its region's name when all regions are shown."""
        if self.region() is not None and self.region() in regions(self.root):
            parts = bundle.relative_to(self.root).parts
            return "/".join(parts[1:]) if len(parts) >= 2 else "/".join(parts) or "."
        return bundle.relative_to(self.root).as_posix() if bundle.is_relative_to(self.root) else str(bundle)

    def _fill(self) -> None:
        self.tree.clear()
        bad = [(bundle, problems) for bundle, problems in self.report.items() if problems]
        bad.sort(key=lambda item: (min(LEVELS.index(p.level) for p in item[1]), str(item[0])))
        for bundle, problems in bad:
            worst = min((p.level for p in problems), key=LEVELS.index)
            top = QTreeWidgetItem([self._name(bundle) or ".",
                                   f"{worst} ({len(problems)})" if len(problems) > 1 else worst])
            top.setForeground(1, status_color(_LEVEL_STATUS[worst]))
            top.setToolTip(0, str(bundle))
            for p in problems:
                child = QTreeWidgetItem([p.file, f"[{p.level}] {p.message}"])
                child.setForeground(1, status_color(_LEVEL_STATUS[p.level]))
                child.setToolTip(1, p.message)
                top.addChild(child)
            self.tree.addTopLevelItem(top)
            top.setExpanded(True)
        levels = {p.level for _b, problems in bad for p in problems}
        level = "error" if levels & {BROKEN, ORPHAN} else "caution" if STALE in levels else "ok"
        style_status_label(self.summary, level)
        line = summary_line(self.report)
        self.summary.setText(line if bad else f"{line} -- nothing to fix")
        self.copy_button.setEnabled(bool(bad))

    def report_text(self) -> str:
        head = [f"region {self.region()!r}"] if self.region() is not None else []
        return "\n".join([*head, *report_lines(self.report, self.root), summary_line(self.report)])

    def _copy(self) -> None:
        QApplication.clipboard().setText(self.report_text())
