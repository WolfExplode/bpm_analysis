"""App state that isn't drawing: the open Annotation (undo/redo, saving), settings, the worker."""
from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Callable, List, Optional

from PySide6 import QtCore

from pcg import annotation as an

REPO_ROOT = Path(__file__).resolve().parents[2]


# ─────────────────────────────────────────────────────────────────────────────
# Settings
# ─────────────────────────────────────────────────────────────────────────────

class Settings:
    """Per-user settings (QSettings): trace/lane/stage visibility, protected folders, run settings."""

    def __init__(self) -> None:
        self.q = QtCore.QSettings("pcg", "workspace")

    def get_json(self, key: str, default):
        raw = self.q.value(key)
        if raw is None:
            return default
        try:
            return json.loads(raw)
        except (TypeError, ValueError):
            return default

    def set_json(self, key: str, value) -> None:
        self.q.setValue(key, json.dumps(value))

    @property
    def protected_folders(self) -> List[str]:
        return self.get_json("protected_folders", [str(REPO_ROOT / "inputs")])

    @protected_folders.setter
    def protected_folders(self, folders: List[str]) -> None:
        self.set_json("protected_folders", folders)

    @property
    def last_annotation_folder(self) -> Optional[Path]:
        folder = self.q.value("last_annotation_folder", "", type=str)
        if folder and (path := Path(folder)).is_dir():
            return path
        return None

    @last_annotation_folder.setter
    def last_annotation_folder(self, folder: Path) -> None:
        self.q.setValue("last_annotation_folder", str(folder.absolute()))

    def trace_visibility(self) -> dict:
        return self.get_json("trace_visibility", {})

    def set_trace_visibility(self, vis: dict) -> None:
        self.set_json("trace_visibility", vis)

    def y_ranges(self, fingerprint: str) -> dict:
        """Manual y-ranges {lane: [lo, hi]} the user set for one Recording."""
        return self.get_json("y_ranges", {}).get(fingerprint, {})

    def set_y_ranges(self, fingerprint: str, ranges: dict) -> None:
        every = self.get_json("y_ranges", {})
        if ranges:
            every[fingerprint] = ranges
        else:
            every.pop(fingerprint, None)
        self.set_json("y_ranges", every)

    def lane_heights(self) -> dict:
        return self.get_json("lane_heights", {})

    def set_lane_heights(self, heights: dict) -> None:
        self.set_json("lane_heights", heights)

    def stages(self) -> dict:
        """Debug stages {group: on} whose traces the lane legends offer."""
        return self.get_json("stages", {})

    def set_stages(self, stages: dict) -> None:
        self.set_json("stages", stages)

    def lane_order(self) -> list:
        return self.get_json("lane_order", [])

    def set_lane_order(self, order: list) -> None:
        self.set_json("lane_order", order)

    def lane_visibility(self) -> dict:
        return self.get_json("lane_visibility", {})

    def set_lane_visibility(self, vis: dict) -> None:
        self.set_json("lane_visibility", vis)


def downloads_dir() -> Path:
    d = Path.home() / "Downloads"
    return d if d.is_dir() else Path.home()


def _python_executable() -> str:
    """Interpreter for engine child processes; on Windows the windowless one, so no console flashes up."""
    exe = Path(sys.executable)
    if sys.platform == "win32" and exe.name.lower() == "python.exe":
        windowless = exe.with_name("pythonw.exe")
        if windowless.is_file():
            return str(windowless)
    return str(exe)


def reveal_in_folder(path: str) -> None:
    """Open the file's folder in the system file manager, with the file selected where possible."""
    if sys.platform == "win32":
        proc = QtCore.QProcess()
        proc.setProgram("explorer")
        proc.setNativeArguments(f'/select,"{Path(path)}"')  # explorer wants the quotes after the comma
        proc.startDetached()
    else:
        from PySide6 import QtGui

        QtGui.QDesktopServices.openUrl(QtCore.QUrl.fromLocalFile(str(Path(path).parent)))


# ─────────────────────────────────────────────────────────────────────────────
# Annotation document
# ─────────────────────────────────────────────────────────────────────────────

class AnnotationDoc(QtCore.QObject):
    """The Annotation being edited: spans + undo/redo + where it saves.

    A Recording without an Annotation gets a draft seeded from the Analysis; it
    lives in memory until the first save.
    """

    changed = QtCore.Signal()

    def __init__(self, ann: an.Annotation, path: Optional[Path], *, draft: bool):
        super().__init__()
        self.ann = ann
        self.path = path
        self.draft = draft
        self._undo: List[an.Spans] = []
        self._redo: List[an.Spans] = []
        # A draft is 'clean' until edited; its title still says [draft] until the first save.
        self._saved_spans: an.Spans = ann.spans

    @property
    def spans(self) -> an.Spans:
        return self.ann.spans

    @property
    def dirty(self) -> bool:
        return self.ann.spans != self._saved_spans

    def apply(self, edit: Callable[[an.Spans], an.Spans]) -> bool:
        new = edit(self.ann.spans)
        if new == self.ann.spans:
            return False
        self._undo.append(self.ann.spans)
        self._redo.clear()
        self.ann = self.ann.with_spans(new)
        self.changed.emit()
        return True

    def undo(self) -> None:
        if self._undo:
            self._redo.append(self.ann.spans)
            self.ann = self.ann.with_spans(self._undo.pop())
            self.changed.emit()

    def redo(self) -> None:
        if self._redo:
            self._undo.append(self.ann.spans)
            self.ann = self.ann.with_spans(self._redo.pop())
            self.changed.emit()

    def save_to(self, path: Path) -> None:
        an.save(self.ann, path)
        self.path = path
        self.draft = False
        self._saved_spans = self.ann.spans
        self.changed.emit()


# ─────────────────────────────────────────────────────────────────────────────
# Worker: the engine in a fresh process (picks up code edits)
# ─────────────────────────────────────────────────────────────────────────────

class AnalyzeWorker(QtCore.QObject):
    """Runs `python -m pcg analyze --progress-json` for one recording in a fresh process."""

    started = QtCore.Signal(str)  # recording path (whole-recording analyses only)
    progress = QtCore.Signal(str)
    log = QtCore.Signal(str)  # a line of the process's stderr (warnings, tracebacks)
    finished = QtCore.Signal(list, str)  # analysis paths, error
    range_finished = QtCore.Signal(object, str)  # RangeResult or None, error

    def __init__(self, parent: Optional[QtCore.QObject] = None):
        super().__init__(parent)
        self.proc: Optional[QtCore.QProcess] = None
        self._paths: List[str] = []
        self._error = ""
        self._buf = b""
        self._range_mode = False
        self._range_result = None

    @property
    def running(self) -> bool:
        return self.proc is not None and self.proc.state() != QtCore.QProcess.ProcessState.NotRunning

    def start(self, recording_path: str, library: str, *, springer: bool, auto_switch: bool, channel: str,
              start_sec: float, bpm_hint: Optional[float]) -> None:
        if self.running:
            return
        args = ["-m", "pcg", "--library", library, "analyze", recording_path, "--progress-json", "-v",
                "--channel", channel, "--start", str(start_sec)]
        if springer:
            args.append("--springer")
        if auto_switch:
            args.append("--auto-switch")
        if bpm_hint is not None:
            args += ["--bpm", str(bpm_hint)]
        self._range_mode = False
        self.started.emit(recording_path)
        self._start_process(args)

    def start_range(self, recording_path: str, start: float, end: float, *, algorithm: str,
                    channel: str, bpm_hint: Optional[float] = None) -> None:
        if self.running:
            return
        args = ["-m", "pcg", "reanalyze-range", recording_path, "--progress-json",
                "--from", str(start), "--to", str(end), "--algorithm", algorithm, "--channel", channel]
        if bpm_hint is not None:
            args += ["--bpm", str(bpm_hint)]
        self._range_mode = True
        self._start_process(args)

    def _start_process(self, args: List[str]) -> None:
        self._paths, self._error, self._buf = [], "", b""
        self._range_result = None
        if self.proc is not None:
            self.proc.deleteLater()
        self.proc = QtCore.QProcess(self)
        self.proc.setWorkingDirectory(str(REPO_ROOT))
        env = QtCore.QProcessEnvironment.systemEnvironment()
        env.insert("PYTHONIOENCODING", "utf-8")
        env.insert("PYTHONUNBUFFERED", "1")
        self.proc.setProcessEnvironment(env)
        self._stderr = b""
        self.proc.readyReadStandardOutput.connect(self._read)
        self.proc.readyReadStandardError.connect(self._read_stderr)
        self.proc.finished.connect(self._done)
        self.proc.errorOccurred.connect(self._process_error)
        self.proc.start(_python_executable(), args)

    def _process_error(self, error) -> None:
        if error == QtCore.QProcess.ProcessError.FailedToStart:
            self._error = self.proc.errorString()
            self._done(-1, QtCore.QProcess.ExitStatus.CrashExit)

    def cancel(self) -> None:
        if self.running:
            self._error = "cancelled"
            self.proc.kill()

    def _read_stderr(self) -> None:
        chunk = bytes(self.proc.readAllStandardError())
        self._stderr += chunk
        for line in chunk.decode("utf-8", "replace").splitlines():
            if line.strip():
                self.log.emit(line.rstrip())

    def _read(self) -> None:
        self._buf += bytes(self.proc.readAllStandardOutput())
        *lines, self._buf = self._buf.split(b"\n")
        for raw in lines:
            try:
                msg = json.loads(raw.decode("utf-8", "replace"))
            except ValueError:
                continue
            if not isinstance(msg, dict):
                continue
            if "progress" in msg:
                self.progress.emit(msg["progress"])
            if "done" in msg:
                self._paths = msg["done"] or []
                self._error = msg.get("error") or self._error
            if "range_result" in msg:
                from pcg.reanalysis import RangeResult

                self._error = msg.get("error") or self._error
                if msg["range_result"] is not None:
                    try:
                        self._range_result = RangeResult.from_dict(msg["range_result"])
                    except (KeyError, TypeError, ValueError) as exc:
                        self._error = f"Invalid range result: {exc}"

    def _done(self, code: int, _status) -> None:
        self._read()
        err = self._error
        self._read_stderr()
        if code != 0 or not (self._range_result if self._range_mode else self._paths):
            tail = self._stderr.decode("utf-8", "replace").strip().splitlines()
            err = err or (tail[-1] if tail else f"worker exited with code {code}")
        if self._range_mode:
            self.range_finished.emit(self._range_result, err)
        else:
            self.finished.emit(self._paths, err)
