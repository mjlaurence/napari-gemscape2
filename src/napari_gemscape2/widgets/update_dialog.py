"""The experiment list's "Update all…": bring every movie of the open folder (or the whole project) up to date
with the project's settings (`update`), after showing what that takes and why.

With no project file yet, it offers to write one from the selected movie's saved bundle
(`project.project_from_bundle`), into a folder the user picks: the open folder, or one above it that holds
several (a folder of genotypes, say).
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional

from qtpy.QtCore import Qt
from qtpy.QtGui import QFontDatabase
from qtpy.QtWidgets import (
    QApplication,
    QCheckBox,
    QDialog,
    QDialogButtonBox,
    QFileDialog,
    QLabel,
    QMessageBox,
    QPlainTextEdit,
    QProgressDialog,
    QVBoxLayout,
)

from napari_gemscape2.project import PROJECT_FILENAME, ProjectSettings, find_project, load_project
from napari_gemscape2.update import UpdatePlan, plan_update


def ensure_project(parent, folder: Path, template: Optional[Path]) -> Optional[ProjectSettings]:
    """The project settings governing `folder`; with none, offers to write them from `template` (an analyzed
    bundle). None when there are none (or they can't be read: said so)."""
    from napari_gemscape2.project import project_from_bundle, write_project

    path = find_project(folder)
    if path is None:
        if template is None:
            QMessageBox.information(
                parent, "Update all",
                f"No project settings ({PROJECT_FILENAME}) in this folder or above it.\n\n"
                "Select a movie whose saved results (tracks and diffusion analysis) have the settings every "
                "movie and region should get, then press Update all… again to make them the project's.",
            )
            return None
        answer = QMessageBox.question(
            parent, "Update all",
            f"No project settings ({PROJECT_FILENAME}) in this folder or above it.\n\n"
            f"Make the saved settings of {template.name} the project's? Every movie and painted region in the "
            "folder you pick next (and the folders under it) will be tracked and analyzed with them.",
        )
        if answer != QMessageBox.StandardButton.Yes:
            return None
        chosen = QFileDialog.getExistingDirectory(parent, "The project's folder", str(folder))
        if not chosen:
            return None
        try:
            detect, diffusion = project_from_bundle(template)
        except (OSError, ValueError, KeyError) as exc:
            QMessageBox.warning(parent, "Update all", f"Can't read the settings of {template.name}: {exc}")
            return None
        path = write_project(Path(chosen), detect, diffusion, source=str(template))
    try:
        return load_project(path)
    except ValueError as exc:
        QMessageBox.warning(parent, "Update all", f"The project settings can't be used:\n{exc}")
        return None


def survey(parent, settings: ProjectSettings, folder: Path) -> Optional[UpdatePlan]:
    """`plan_update` under a progress dialog; None when cancelled."""
    progress = QProgressDialog("Reading the saved results…", "Cancel", 0, 0, parent)
    progress.setWindowTitle("Update all")
    progress.setWindowModality(Qt.WindowModality.WindowModal)
    progress.setMinimumDuration(300)

    class Cancelled(Exception):
        pass

    def step(done: int, total: int, label: str) -> None:
        progress.setMaximum(total)
        progress.setValue(done)
        progress.setLabelText(f"Reading the saved results… {label}")
        QApplication.processEvents()
        if progress.wasCanceled():
            raise Cancelled

    try:
        return plan_update(settings, folder, progress=step)
    except Cancelled:
        return None
    finally:
        progress.close()


class UpdateDialog(QDialog):
    """What "Update all" would run, and why; accepted means run it."""

    def __init__(self, settings: ProjectSettings, folder: Path, plan: UpdatePlan, parent=None) -> None:
        super().__init__(parent)
        self.setWindowTitle("Update all")
        self.setMinimumSize(720, 480)
        self.settings, self.folder, self.plan = settings, folder, plan

        self.heading = QLabel()
        self.heading.setWordWrap(True)
        self.heading.setTextFormat(Qt.TextFormat.PlainText)
        self.whole = QCheckBox(f"The whole project: {settings.folder}")
        self.whole.setToolTip("Every folder of movies under the project's folder, not just the open one.")
        self.whole.setVisible(settings.folder != folder)
        self.whole.toggled.connect(self._replan)
        self.show_current = QCheckBox("List the runs that are up to date too")
        self.show_current.toggled.connect(self._fill)
        self.text = QPlainTextEdit()
        self.text.setReadOnly(True)
        self.text.setLineWrapMode(QPlainTextEdit.LineWrapMode.NoWrap)
        self.text.setFont(QFontDatabase.systemFont(QFontDatabase.SystemFont.FixedFont))
        self.buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Close)
        self.run_button = self.buttons.addButton("Run", QDialogButtonBox.ButtonRole.AcceptRole)
        self.buttons.accepted.connect(self.accept)
        self.buttons.rejected.connect(self.reject)

        layout = QVBoxLayout(self)
        layout.addWidget(self.heading)
        layout.addWidget(self.whole)
        layout.addWidget(self.show_current)
        layout.addWidget(self.text, 1)
        layout.addWidget(self.buttons)
        self._fill()

    def _replan(self, whole: bool) -> None:
        plan = survey(self, self.settings, self.settings.folder if whole else self.folder)
        if plan is None:
            self.whole.blockSignals(True)
            self.whole.setChecked(not whole)
            self.whole.blockSignals(False)
            return
        self.plan = plan
        self._fill()

    def _fill(self, *_args) -> None:
        n = len(self.plan.to_run)
        self.heading.setText(
            f"Project settings: {self.settings.path}\n"
            "Each region painted in each movie's mask is tracked if its tracks are missing or were made "
            "otherwise, and analyzed if its analysis is missing or not of those tracks and settings. "
            "What is up to date is left alone; nothing is removed before its replacement is written."
        )
        self.text.setPlainText(self.plan.report(current=self.show_current.isChecked()))
        self.run_button.setText(f"Run {n}" if n else "Nothing to run")
        self.run_button.setEnabled(bool(n))
