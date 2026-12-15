"""Selected-range edits are one undo step; stale, failed and cancelled jobs do not edit."""
import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import pytest
import numpy as np
import soundfile as sf
from PySide6 import QtCore, QtTest, QtWidgets

from pcg import analysis, annotation as an
from pcg.app.range_edit import PendingRangeEdit, SelectionChanged
from pcg.app.state import AnnotationDoc, Settings
from pcg.app.workspace import Workspace
from pcg.reanalysis import RangeResult


@pytest.fixture
def doc():
    return AnnotationDoc(an.Annotation("fp", 10, "recording.wav", (
        an.Span("S1", .9, 1.1), an.Span("S2", 1.3, 1.4), an.Span("S1", 3, 3.1))), None, draft=False)


@pytest.fixture
def workspace(tmp_path, doc):
    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    settings = Settings.__new__(Settings)
    settings.q = QtCore.QSettings(str(tmp_path / "ui.ini"), QtCore.QSettings.Format.IniFormat)
    ws = Workspace(settings, analysis.Library(tmp_path / "library"))
    ws.path = str(tmp_path / "recording.wav")
    ws._set_doc(doc)
    ws.region = (1, 2)
    yield ws
    ws.shutdown()
    ws.close()
    app.processEvents()


@pytest.fixture
def pending_workspace(workspace, monkeypatch):
    monkeypatch.setattr(QtWidgets.QDialog, "exec", lambda _: QtWidgets.QDialog.DialogCode.Accepted)
    monkeypatch.setattr(workspace.range_worker, "start_range", lambda *args, **kwargs: None)
    workspace.rerun_selection()
    return workspace


def result():
    return RangeResult(1, 2, 0, 10, "native", (an.Span("S1", 1.5, 1.6, an.ORIGIN_ALGORITHM),))


def test_label_status_tracks_draft_save_and_reopen(workspace, tmp_path):
    ws = workspace
    ws.fingerprint = "fp"
    ws._set_doc(AnnotationDoc(ws.doc.ann, None, draft=True))
    assert ws.annotation_badge.text() == "Analysis draft"
    assert "No label file loaded" in ws.annotation_detail.text()
    ws.doc.apply(lambda spans: spans[:-1])
    assert ws.annotation_badge.text() == "Edited draft"
    assert not ws.annotation_dirty.isHidden()
    ws.doc.undo()
    assert ws.annotation_dirty.isHidden()
    ws.save_labels_btn.click()
    path = tmp_path / "recording.annotation.json"
    assert path.is_file()
    assert ws.annotation_badge.text() == "Labels loaded"
    assert ws.annotation_dirty.isHidden()
    ws._open_annotation_for_recording()
    assert ws.annotation_detail.text() == f"3 labels · {path.name}"
    assert ws.annotation_badge.toolTip() == str(path)
    ws.doc.apply(lambda spans: ())
    assert ws.annotation_badge.text() == "Empty annotation"
    assert not ws.annotation_dirty.isHidden()
    ws.doc.undo()
    assert ws.annotation_badge.text() == "Labels loaded"
    assert ws.annotation_dirty.isHidden()


def test_invalid_label_file_keeps_current_labels(workspace, tmp_path, monkeypatch):
    path = tmp_path / "bad.json"
    path.write_text("{}", encoding="utf-8")
    original = workspace.doc
    warnings = []
    monkeypatch.setattr(workspace, "analysis", object())
    monkeypatch.setattr(QtWidgets.QFileDialog, "getOpenFileName", lambda *args: (str(path), ""))
    monkeypatch.setattr(QtWidgets.QMessageBox, "warning", lambda *args: warnings.append(args[2]))
    workspace.open_labels_btn.click()
    assert workspace.doc is original
    assert "bad.json" in warnings[0]
    assert workspace.settings.last_annotation_folder is None


def test_save_as_remembers_last_label_folder(workspace, tmp_path, monkeypatch):
    workspace.settings.protected_folders = [str(tmp_path)]
    downloads = tmp_path / "downloads"
    downloads.mkdir()
    monkeypatch.setattr("pcg.app.workspace.downloads_dir", lambda: downloads)
    saved_folder = tmp_path / "saved"
    saved_folder.mkdir()
    loaded_folder = tmp_path / "loaded"
    loaded_folder.mkdir()
    name = "recording.annotation.json"
    save_choices = iter((str(saved_folder / name), "", "", ""))
    starts = []

    def choose_save_path(_parent, _title, start, _filter, *, options):
        assert options & QtWidgets.QFileDialog.Option.DontConfirmOverwrite
        starts.append(start)
        return next(save_choices), ""

    monkeypatch.setattr(QtWidgets.QFileDialog, "getSaveFileName", choose_save_path)
    (saved_folder / name).write_text("previous contents", encoding="utf-8")
    assert workspace.save_annotation()
    assert an.load(saved_folder / name) == workspace.doc.ann
    assert not workspace.save_annotation()

    opened = loaded_folder / name
    an.save(workspace.doc.ann, opened)
    monkeypatch.setattr(workspace, "analysis", object())
    monkeypatch.setattr(workspace, "fingerprint", workspace.doc.ann.fingerprint)
    monkeypatch.setattr(workspace, "_on_doc_changed", lambda: None)
    monkeypatch.setattr(QtWidgets.QFileDialog, "getOpenFileName", lambda *args: (str(opened), ""))
    workspace.open_labels_btn.click()
    assert workspace.doc.path == opened

    workspace.settings.q.sync()
    settings = Settings.__new__(Settings)
    settings.q = QtCore.QSettings(workspace.settings.q.fileName(), QtCore.QSettings.Format.IniFormat)
    monkeypatch.setattr(workspace, "settings", settings)
    assert not workspace.save_annotation()

    opened.unlink()
    loaded_folder.rmdir()
    assert not workspace.save_annotation()
    assert starts == [str(folder / name) for folder in (downloads, saved_folder, loaded_folder, downloads)]


def test_range_edit_undo_redo(pending_workspace):
    ws = pending_workspace
    original = ws.doc.spans
    ws._on_range_finished(result(), "")
    modified = ws.doc.spans
    assert modified != original
    assert ws.doc.dirty
    assert [(s.start, s.end) for s in modified] == [(.9, 1), (1.5, 1.6), (3, 3.1)]
    ws.doc.undo()
    assert ws.doc.spans == original and not ws.doc.dirty
    ws.doc.redo()
    assert ws.doc.spans == modified


@pytest.mark.parametrize("error", ["cancelled", "algorithm failed"])
def test_failed_or_cancelled_job_keeps_labels(pending_workspace, error):
    workspace = pending_workspace
    original = workspace.doc.spans
    workspace._on_range_finished(None, error)
    assert workspace.doc.spans == original
    assert not workspace.doc.dirty


def test_edit_inside_selection_discards_inflight_result(doc):
    pending = PendingRangeEdit.capture("recording.wav", doc, 1, 2)
    doc.apply(lambda spans: an.place_sound(spans, "S2", 1.6, .1, 10))
    modified = doc.spans
    with pytest.raises(SelectionChanged, match="edited while"):
        pending.apply(result())
    assert doc.spans == modified


def test_edit_outside_selection_survives_inflight_result(doc):
    pending = PendingRangeEdit.capture("recording.wav", doc, 1, 2)
    doc.apply(lambda spans: an.place_sound(spans, "S2", 8, .1, 10))
    assert pending.apply(result())
    assert any(s.center == 8 for s in doc.spans)
    assert any(s.start == 1.5 for s in doc.spans)


def test_result_from_different_bounds_keeps_annotation(doc):
    pending = PendingRangeEdit.capture("recording.wav", doc, 1, 3)
    with pytest.raises(SelectionChanged, match="different bounds"):
        pending.apply(result())
    assert not doc.dirty


def test_switching_annotation_discards_inflight_result(pending_workspace):
    workspace = pending_workspace
    workspace._set_doc(AnnotationDoc(an.Annotation("other", 10, "other.wav"), None, draft=True))
    workspace._on_range_finished(result(), "")
    assert workspace.doc.spans == ()


def test_dialog_routes_channel_and_hint(workspace, monkeypatch):
    requests = []

    def accept(dialog):
        assert dialog.findChild(QtWidgets.QComboBox) is None
        dialog.findChild(QtWidgets.QDoubleSpinBox).setValue(100)
        return QtWidgets.QDialog.DialogCode.Accepted

    monkeypatch.setattr(QtWidgets.QDialog, "exec", accept)
    monkeypatch.setattr(workspace.range_worker, "start_range",
                        lambda *args, **kwargs: requests.append((args, kwargs)))
    workspace.rerun_selection()
    assert requests[0][0] == (workspace.path, 1, 2)
    assert requests[0][1] == {"channel": "mixed", "bpm_hint": 100}
    assert not workspace.rerun_btn.isEnabled()
    assert not workspace.range_btn.isEnabled()


def test_worker_runs_cli_in_fresh_process(workspace, tmp_path):
    sr = 2000
    times = np.arange(sr * 20) / sr
    signal = np.zeros_like(times)
    for s1 in np.arange(.5, 19.5, .75):
        for center, frequency, amplitude in ((s1, 65, 1), (s1 + .25, 110, .65)):
            relative = times - center
            signal += amplitude * np.exp(-(relative / .025) ** 2) * np.sin(2 * np.pi * frequency * relative)
    path = tmp_path / "synthetic.wav"
    sf.write(path, signal, sr, subtype="FLOAT")
    worker = workspace.range_worker
    # Isolate protocol verification from the workspace's result application.
    worker.range_finished.disconnect(workspace._on_range_finished)
    spy = QtTest.QSignalSpy(worker.range_finished)
    worker.start_range(str(path), 6, 8, channel="mixed", bpm_hint=80)
    assert spy.wait(30000), "selected-range worker did not finish"
    result, error = spy.at(0)
    assert error == ""
    assert result.algorithm == "native"
    assert (result.start, result.end) == (6, 8)
    assert all(6 <= s.start < s.end <= 8 for s in result.spans)
    assert not list(tmp_path.glob("*.annotation.json"))


def test_new_recording_clears_previous_analysis_while_waiting(workspace, monkeypatch, tmp_path):
    ws = workspace
    ws.disagreements = [an.Disagreement("extra", 1, 2, "old")]
    ws.issues_panel.set_issues([], ws.disagreements)
    ws.summary_text.setPlainText("old summary")
    ws.info_label.setText("old BPM")
    ws.gate_badge.show()
    ws._issues_timer.start()
    monkeypatch.setattr(ws.library.fingerprints, "get", lambda _: "new")
    monkeypatch.setattr(ws, "rerun", lambda: None)
    monkeypatch.setattr(ws, "_load_audio", lambda: None)
    ws.open_recording(str(tmp_path / "new.wav"))
    assert not ws._issues_timer.isActive()
    assert not ws.disagreements
    assert ws.issues_btn.text() == "Issues"
    assert not ws.issues_panel.listing.count()
    assert not ws.summary_text.toPlainText()
    assert not ws.info_label.text()
    assert ws.gate_badge.isHidden()
