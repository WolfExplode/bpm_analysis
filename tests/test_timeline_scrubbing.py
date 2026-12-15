"""Offscreen checks for seeking and panning with plot drags."""
import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np
import pytest
import pyqtgraph as pg
from PySide6 import QtCore, QtGui, QtTest, QtWidgets

from pcg import annotation as an
from pcg.analysis import Library
from pcg.app.state import AnnotationDoc, Settings
from pcg.app.workspace import Workspace


@pytest.fixture
def workspace(tmp_path, monkeypatch):
    monkeypatch.setitem(pg.CONFIG_OPTIONS, "mouseRateLimit", 0)
    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    settings = Settings.__new__(Settings)
    settings.q = QtCore.QSettings(str(tmp_path / "ui.ini"), QtCore.QSettings.Format.IniFormat)
    ws = Workspace(settings, Library(tmp_path / "library"))
    ws.player.set_audio(np.ones(32000, np.float32), 16000)
    ws.resize(1500, 900)
    ws.show()
    ws.lanes["states"].plot.setXRange(0, 2, padding=0)
    app.processEvents()
    yield ws
    ws.close()
    app.processEvents()


def pixel(lane, time):
    vb = lane.plot.getViewBox()
    lo, hi = vb.viewRange()[1]
    return lane.widget.mapFromScene(vb.mapViewToScene(QtCore.QPointF(time, (lo + hi) / 2)))


def move_held(viewport, pos, button):
    event = QtGui.QMouseEvent(QtCore.QEvent.Type.MouseMove, QtCore.QPointF(pos),
                             QtCore.QPointF(viewport.mapToGlobal(pos)), QtCore.Qt.MouseButton.NoButton,
                             button, QtCore.Qt.KeyboardModifier.NoModifier)
    QtWidgets.QApplication.sendEvent(viewport, event)


@pytest.mark.parametrize("lane_name", ["states", "signal", "bpm"])
def test_left_drag_scrubs_all_playheads_and_clamps_at_recording_edges(workspace, lane_name):
    ws = workspace
    lane = ws.lanes[lane_name]
    viewport = lane.widget.viewport()
    vb = lane.plot.getViewBox()
    view = vb.viewRange()
    left = QtCore.Qt.MouseButton.LeftButton
    QtTest.QTest.mousePress(viewport, left, pos=pixel(lane, 0.5))
    for time, expected in [(1.2, 1.2), (0.7, 0.7), (2.2, 2.0), (-0.2, 0.0)]:
        move_held(viewport, pixel(lane, time), left)
        assert ws.player.position == pytest.approx(expected, abs=0.003)
        assert ws.overview_playhead.value() == ws.player.position
        assert all(other.playhead.value() == ws.player.position for other in ws.lanes.values())
    QtTest.QTest.mouseRelease(viewport, left, pos=pixel(lane, 1.4))
    assert ws.player.position == pytest.approx(1.4, abs=0.003)
    assert vb.viewRange() == view


@pytest.mark.parametrize("key, kind", [(QtCore.Qt.Key.Key_N, an.NOISY), (QtCore.Qt.Key.Key_M, an.NO_HEARTBEAT)])
def test_paint_annotation_uses_key_at_drag_start(workspace, key, kind):
    ws = workspace
    ws.doc = AnnotationDoc(an.Annotation("fp", 2, "test.wav"), None, draft=True)
    lane = ws.lanes["signal"]
    viewport = lane.widget.viewport()
    left = QtCore.Qt.MouseButton.LeftButton
    QtTest.QTest.keyPress(ws, key)
    QtTest.QTest.mousePress(viewport, left, pos=pixel(lane, .5))
    move_held(viewport, pixel(lane, 1), left)
    QtTest.QTest.keyRelease(ws, key)
    QtTest.QTest.mouseRelease(viewport, left, pos=pixel(lane, 1.5))
    span, = ws.doc.spans
    assert span.kind == kind
    assert (span.start, span.end) == pytest.approx((.5, 1.5), abs=.003)
    assert ws.paint_kind is None
    ws.doc.undo()
    assert ws.doc.spans == ()


def test_middle_drag_pans_the_timeline(workspace):
    ws = workspace
    lane = ws.lanes["states"]
    viewport = lane.widget.viewport()
    lane.plot.setXRange(0.5, 1.5, padding=0)
    start, end = pixel(lane, 1.0), pixel(lane, 1.2)
    middle = QtCore.Qt.MouseButton.MiddleButton
    QtTest.QTest.mousePress(viewport, middle, pos=start)
    move_held(viewport, end, middle)
    QtTest.QTest.mouseRelease(viewport, middle, pos=end)
    assert lane.plot.getViewBox().viewRange()[0] == pytest.approx((0.3, 1.3), abs=0.003)
    assert ws.player.position == 0
