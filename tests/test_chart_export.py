"""The PNG export applies the BPM range chosen in the export dialog."""
import os
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from PySide6 import QtCore, QtGui, QtWidgets

from pcg.app.chart import DEFAULT_BPM_RANGE, MARGINS, SIZE
from pcg.app.export_dialog import ExportDialog
from pcg.app.state import Settings
from pcg.app.theme import CHART_BPM, qcolor
from pcg.app.workspace import Workspace

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")


@pytest.fixture
def export_dialog(tmp_path, monkeypatch):
    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    settings = Settings()
    settings.q = QtCore.QSettings(str(tmp_path / "export.ini"), QtCore.QSettings.Format.IniFormat)
    monkeypatch.setattr("pcg.app.export_dialog.downloads_dir", lambda: tmp_path)
    dialog = ExportDialog(None, settings, "recording", has_annotation=False, has_region=False)
    yield dialog
    dialog.close()
    app.processEvents()


def test_chart_export_places_high_bpm_at_custom_axis_position(export_dialog):
    dialog = export_dialog
    assert not dialog.bpm_min.isVisibleTo(dialog)
    dialog.cards["chart"].click()
    assert dialog.bpm_min.isVisibleTo(dialog)
    assert (dialog.bpm_min.value(), dialog.bpm_max.value()) == DEFAULT_BPM_RANGE
    dialog.bpm_min.setValue(200)
    dialog.bpm_max.setValue(280)
    dialog._export()
    assert dialog.result() == QtWidgets.QDialog.DialogCode.Accepted

    trace = SimpleNamespace(times=lambda: np.array([0, 10]), y=np.array([250, 250]))
    workspace = SimpleNamespace(
        analysis=SimpleNamespace(trace=lambda name: trace, duration_sec=10),
        _envelope_trace=lambda: SimpleNamespace(t0=0, dt=1, y=np.zeros(10)),
        _export_range=lambda which: (0, float("inf")),
    )
    Workspace._export(workspace, dialog.fmt, Path(dialog.path), dialog.opts)
    image = QtGui.QImage(dialog.path)
    assert (image.width(), image.height()) == SIZE
    left, top, right, bottom = MARGINS
    x = (left + image.width() - right) // 2
    y = round(image.height() - bottom - (250 - 200) / (280 - 200) * (image.height() - top - bottom))
    assert image.pixelColor(x, y) == qcolor(CHART_BPM)

    reopened = ExportDialog(None, dialog.settings, "other", has_annotation=False, has_region=False)
    assert (reopened.bpm_min.value(), reopened.bpm_max.value()) == (200, 280)


def test_chart_export_rejects_reversed_bpm_axis(export_dialog, monkeypatch):
    dialog = export_dialog
    dialog.cards["chart"].click()
    dialog.bpm_min.setValue(280)
    messages = []
    monkeypatch.setattr(QtWidgets.QMessageBox, "warning", lambda parent, title, message: messages.append(message))
    dialog._export()
    assert messages == ["Max BPM must be greater than Min BPM."]
    assert not dialog.path
