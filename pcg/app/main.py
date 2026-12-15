"""The desktop app: run screen + workspace in one window."""
from __future__ import annotations

import sys
from pathlib import Path
from typing import List, Optional

from PySide6 import QtCore, QtGui, QtWidgets

from pcg import analysis as A
from pcg import recording

from . import icon, theme
from .run_screen import RunScreen
from .state import Settings
from .workspace import Workspace

HELP = """\
<h3>Workspace keys</h3>
<table>
<tr><td><b>Space</b></td><td>play / pause</td></tr>
<tr><td><b>T</b></td><td>toggle original / filtered audio</td></tr>
<tr><td><b>Click</b></td><td>move playhead (on the Annotation row: select span)</td></tr>
<tr><td><b>Left-drag on a plot</b></td><td>scrub the playhead</td></tr>
<tr><td><b>Hold right mouse on BPM plot</b></td><td>show the cursor's BPM value beside the mouse</td></tr>
<tr><td><b>Shift+drag / Shift+click</b></td><td>set loop region / clear it</td></tr>
<tr><td><b>Middle-drag, wheel</b></td><td>pan, zoom (time only)</td></tr>
<tr><td><b>Wheel / drag on a y-axis, Ctrl+wheel</b></td><td>scale / slide that lane's y-axis (double-click the axis to auto-range again); remembered per recording</td></tr>
<tr><td><b>G</b></td><td>spectrogram lane on/off (only computed while on)</td></tr>
<tr><td><b>Legend entries</b></td><td>click: show / hide that trace; hover: fade the lane's other traces</td></tr>
<tr><td><b>Debug chips</b></td><td>offer the traces a stage computed (Preprocessing, Pass 1–3) in the legends</td></tr>
<tr><td><b>1 / 2</b></td><td>place S1 / S2 at the playhead (replaces what it overlaps)</td></tr>
<tr><td><b>X / Del</b></td><td>delete selected span (else the one under the playhead)</td></tr>
<tr><td><b>F</b></td><td>relabel S1 ↔ S2</td></tr>
<tr><td><b>N + drag</b></td><td>Noisy (gray) — noise obscures any heartbeat that may be present</td></tr>
<tr><td><b>M + drag</b></td><td>No heartbeat audio (purple) — e.g. lifted stethoscope or audio cut</td></tr>
<tr><td><b>Drag an edge</b></td><td>resize either annotation in the States lane</td></tr>
<tr><td><b>A</b></td><td>replace the loop region with the algorithm's output</td></tr>
<tr><td><b>] / [</b></td><td>next / previous Defect or Disagreement (panel filter applies)</td></tr>
<tr><td><b>Ctrl+Z / Ctrl+Shift+Z</b></td><td>undo / redo</td></tr>
<tr><td><b>Ctrl+S</b></td><td>save Annotation (protected folders: Save As opens in the last label folder)</td></tr>
<tr><td><b>Ctrl+R</b></td><td>re-run the engine (fresh process — picks up code edits)</td></tr>
<tr><td><b>Ctrl+Shift+R</b></td><td>re-detect and re-label the selected range with Springer or Native; undoable</td></tr>
<tr><td><b>Ctrl+Shift+E</b></td><td>export dialog: BPM CSV, BPM/time graph, window text</td></tr>
<tr><td><b>Ctrl+Shift+C</b></td><td>copy the visible window as text for an LLM</td></tr>
</table>
"""


class MainWindow(QtWidgets.QMainWindow):
    def __init__(self, library: A.Library):
        super().__init__()
        self.settings = Settings()
        self.library = library
        self.run_screen = RunScreen(self.settings, library)
        self.workspace = Workspace(self.settings, library)
        self.run_screen.watch_workspace_worker(self.workspace.worker)
        self.tabs = QtWidgets.QTabWidget()
        self.tabs.setDocumentMode(True)
        self.tabs.addTab(self.run_screen, "Run")
        self.tabs.addTab(self.workspace, "Workspace")
        self.setCentralWidget(self.tabs)
        self.run_screen.open_requested.connect(self.open_in_workspace)
        self.run_screen.analysis_finished.connect(self.workspace.refresh_analysis)
        self.workspace.title_changed.connect(self._title)
        self._title("")
        self._menus()
        geo = self.settings.q.value("geometry")
        if geo is not None:
            self.restoreGeometry(geo)
        else:
            self.resize(1600, 950)

    def _menus(self) -> None:
        ws = self.workspace
        m = self.menuBar().addMenu("&File")
        m.addAction("Open recording…", self.open_recording_dialog, QtGui.QKeySequence("Ctrl+O"))
        m.addAction("Open Annotation…", ws.open_annotation_file)
        m.addAction("Save Annotation", ws.save_annotation)
        m.addSeparator()
        m.addAction("Export…\tCtrl+Shift+E", ws.export_dialog)
        m.addSeparator()
        m.addAction("Protected folders…", self.edit_protected_folders)
        m.addAction("Open library folder", lambda: QtGui.QDesktopServices.openUrl(
            QtCore.QUrl.fromLocalFile(str(self.library.root))))
        m.addSeparator()
        m.addAction("Quit", self.close, QtGui.QKeySequence("Ctrl+Q"))
        h = self.menuBar().addMenu("&Help")
        h.addAction("Keys", lambda: QtWidgets.QMessageBox.information(self, "Keys", HELP))

    def _title(self, text: str) -> None:
        self.setWindowTitle(f"{text} — PCG Workspace" if text else "PCG Workspace")

    def open_recording_dialog(self) -> None:
        exts = " ".join(f"*{e}" for e in recording.AUDIO_EXTENSIONS)
        path, _ = QtWidgets.QFileDialog.getOpenFileName(self, "Open recording", "", f"Audio ({exts})")
        if path:
            self.open_in_workspace(path, "")

    def open_in_workspace(self, path: str, analysis_path: str = "") -> None:
        if not self.workspace.maybe_close():
            return
        self.tabs.setCurrentWidget(self.workspace)
        QtWidgets.QApplication.setOverrideCursor(QtCore.Qt.CursorShape.WaitCursor)
        try:
            self.workspace.open_recording(path, analysis_path or None)
        except Exception as e:  # noqa: BLE001
            QtWidgets.QMessageBox.critical(self, "Could not open recording", f"{Path(path).name}\n\n{e}")
        finally:
            QtWidgets.QApplication.restoreOverrideCursor()
        self.workspace.lane_split.setFocus()

    def edit_protected_folders(self) -> None:
        text, ok = QtWidgets.QInputDialog.getMultiLineText(
            self, "Protected folders",
            "For recordings in these folders, Save As opens in the last folder used to save or open labels.\n"
            "One folder per line:", "\n".join(self.settings.protected_folders))
        if ok:
            self.settings.protected_folders = [ln.strip() for ln in text.splitlines() if ln.strip()]

    def closeEvent(self, ev: QtGui.QCloseEvent) -> None:
        if not self.workspace.maybe_close():
            ev.ignore()
            return
        if self.run_screen.busy():
            r = QtWidgets.QMessageBox.question(self, "Analyses running", "Stop the running analyses and quit?")
            if r != QtWidgets.QMessageBox.StandardButton.Yes:
                ev.ignore()
                return
            self.run_screen.stop()
        self.workspace.shutdown()
        self.settings.q.setValue("geometry", self.saveGeometry())
        ev.accept()


def main(paths: Optional[List[str]] = None, library: Optional[str] = None, analyze: bool = False) -> int:
    """Add inputs to Run; one file also opens in Workspace. With
    *analyze* the engine starts right away (the workspace re-runs even an existing Analysis)."""
    icon.set_taskbar_identity()
    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication(sys.argv[:1])
    app.setApplicationName("PCG Workspace")
    app.setWindowIcon(icon.app_icon())
    theme.apply(app)
    # Windows rolls tooltips open; the peak-reasoning tooltips are long, so show them at once.
    for effect in (QtCore.Qt.UIEffect.UI_AnimateTooltip, QtCore.Qt.UIEffect.UI_FadeTooltip):
        app.setEffectEnabled(effect, False)
    win = MainWindow(A.Library(library))
    win.show()
    paths = [str(Path(p).resolve()) for p in (paths or [])]
    if paths:
        win.run_screen.add_paths(paths)
    files = [p for p in paths if Path(p).is_file()]
    if len(files) == 1 and len(paths) == 1:
        win.open_in_workspace(files[0])
        if analyze:
            win.workspace.rerun()  # no-op when opening already started one (no Analysis yet)
    elif paths:
        if analyze:
            win.run_screen.run()
    win.raise_()
    win.activateWindow()
    return app.exec()
