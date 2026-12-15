"""Plot lanes, axis bounds and pointer gestures for the recording workspace."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Dict, Optional, Tuple

import numpy as np
import pyqtgraph as pg
from PySide6 import QtCore, QtWidgets

from .widgets import LaneLegend

if TYPE_CHECKING:
    from .workspace import Workspace


@dataclass
class Lane:
    name: str
    plot: pg.PlotItem
    widget: Optional[pg.PlotWidget] = None
    legend: Optional[LaneLegend] = None
    box: Optional[QtWidgets.QWidget] = None  # legend + plot: what the lane splitter holds
    items: Dict[str, object] = field(default_factory=dict)
    playhead: Optional[pg.InfiniteLine] = None
    region: Optional[pg.LinearRegionItem] = None


def whole_data_bounds(item: pg.PlotDataItem):
    """dataBounds over the full series: with view clipping on, pyqtgraph's own bounds follow the visible
    window, which would make an auto-ranged y-axis rescale while panning."""
    cache: Dict[int, Tuple[Optional[float], Optional[float]]] = {}

    def bounds(ax, frac=1.0, orthoRange=None):
        if ax not in cache:
            data = item.getOriginalDataset()[ax]
            finite = data[np.isfinite(data)] if data is not None and len(data) else data
            cache[ax] = (float(finite.min()), float(finite.max())) if finite is not None and len(finite) else (None, None)
        return cache[ax]

    return bounds


class LaneViewBox(pg.ViewBox):
    """Time scrubbing, pan/zoom, and drag gestures for loops and edits.

    The wheel zooms time over the plot; over the y-axis (or with Ctrl) it scales the y-axis around
    the cursor. Double-clicking the y-axis returns to auto-range.
    """

    def __init__(self, ws: "Workspace", lane: str):
        super().__init__()
        self.ws = ws
        self.lane = lane
        self.setMouseEnabled(x=True, y=False)
        self.setMenuEnabled(False)
        self._drag_mode: Optional[str] = None
        self._drag_ref: object = None

    def wheelEvent(self, ev, axis=None):
        if self.lane == "signal" and axis is None and self.ws.gain_editor.wheel(ev):
            return
        if self.lane == "states" or not (axis == 1 or ev.modifiers() & QtCore.Qt.KeyboardModifier.ControlModifier):
            return super().wheelEvent(ev, axis)
        ev.accept()
        delta = ev.delta()  # QGraphicsSceneWheelEvent: no angleDelta()
        if delta:
            self.ws.zoom_y(self.lane, self.mapSceneToView(ev.scenePos()).y(), 0.9 ** (delta / 120))

    def mouseDragEvent(self, ev, axis=None):
        if ev.button() == QtCore.Qt.MouseButton.RightButton:  # pyqtgraph's right-drag zoom is not wanted
            ev.ignore()
            return
        if axis == 1 and self.lane != "states" and ev.button() == QtCore.Qt.MouseButton.LeftButton:
            ev.accept()  # dragging the y-axis slides the lane's y-range up and down
            dy = self.mapSceneToView(ev.scenePos()).y() - self.mapSceneToView(ev.lastScenePos()).y()
            self.ws.pan_y(self.lane, -dy, final=ev.isFinish())
            return
        if ev.button() != QtCore.Qt.MouseButton.LeftButton:
            return super().mouseDragEvent(ev, axis)
        x = self.mapSceneToView(ev.scenePos()).x()
        if ev.isStart():
            x0 = self.mapSceneToView(ev.buttonDownScenePos()).x()
            y0 = self.mapSceneToView(ev.buttonDownScenePos()).y()
            if ev.modifiers() & QtCore.Qt.KeyboardModifier.ShiftModifier:
                self._drag_mode, self._drag_ref = "region", x0
            elif self.lane == "signal" and (index := self.ws.gain_editor.hit(ev.buttonDownScenePos())) is not None:
                self._drag_mode, self._drag_ref = "gain", index
            elif self.lane == "bpm" and (index := self.ws.recovery_editor.hit(ev.buttonDownScenePos())) is not None:
                self._drag_mode, self._drag_ref = "recovery", index
            elif self.ws.paint_kind is not None:
                self._drag_mode, self._drag_ref = "paint", (self.ws.paint_kind, x0)
            elif (side := self.ws.region_edge_at(self, x0)) is not None:
                a, b = self.ws.region
                edge, fixed = (a, b) if side == "start" else (b, a)
                self._drag_mode, self._drag_ref = "region_resize", (side, fixed, x0 - edge)
            else:
                edge = self.ws.region_annotation_edge_at(self, x0, y0) if self.lane == "states" else None
                if edge:
                    self._drag_mode, self._drag_ref = "resize", edge
                else:
                    self._drag_mode, self._drag_ref = ("scrub" if axis is None else None), None
        if self._drag_mode is None:
            return super().mouseDragEvent(ev, axis)
        ev.accept()
        if self._drag_mode == "region":
            self.ws.set_region((self._drag_ref, x), final=ev.isFinish())
        elif self._drag_mode == "region_resize":
            side, fixed, offset = self._drag_ref
            self.ws.resize_region(side, fixed, x - offset, final=ev.isFinish())
        elif self._drag_mode == "gain":
            self.ws.gain_editor.move(self._drag_ref, x, self.mapSceneToView(ev.scenePos()).y())
        elif self._drag_mode == "recovery":
            self.ws.recovery_editor.select(self._drag_ref)
            self.ws.recovery_editor.move(self._drag_ref, x)
        elif self._drag_mode == "paint":
            kind, start = self._drag_ref
            self.ws.preview_region(kind, (start, x), final=ev.isFinish())
        elif self._drag_mode == "resize":
            span, side = self._drag_ref
            a, b = (x, span.end) if side == "start" else (span.start, x)
            self.ws.preview_region(span.kind, (a, b), final=ev.isFinish(), replacing=span)
        elif self._drag_mode == "scrub":
            self.ws.seek(x)
        if ev.isFinish():
            self._drag_mode = None

    def mouseClickEvent(self, ev):
        if self.lane == "bpm" and self.sceneBoundingRect().contains(ev.scenePos()) and not (
                ev.modifiers() & QtCore.Qt.KeyboardModifier.ShiftModifier):
            editor = self.ws.recovery_editor
            index = editor.hit(ev.scenePos())
            if ev.button() == QtCore.Qt.MouseButton.LeftButton:
                if editor.add_btn.isChecked():
                    editor.add(self.mapSceneToView(ev.scenePos()).x())
                elif index is not None:
                    editor.select(index)
                else:
                    editor.select(None)
                    self.ws.click(self.lane, self.mapSceneToView(ev.scenePos()).x(),
                                  self.mapSceneToView(ev.scenePos()).y())
                ev.accept()
                return
        if self.lane == "signal":
            editor = self.ws.gain_editor
            if self.sceneBoundingRect().contains(ev.scenePos()) and not (
                    ev.modifiers() & QtCore.Qt.KeyboardModifier.ShiftModifier):
                index = editor.hit(ev.scenePos())
                if ev.button() == QtCore.Qt.MouseButton.RightButton:
                    if index is not None:
                        editor.remove(index)
                    ev.accept()
                    return
                if ev.button() == QtCore.Qt.MouseButton.LeftButton:
                    if index is None and editor.add_btn.isChecked():
                        editor.add(self.mapSceneToView(ev.scenePos()).x())
                    elif index is not None:
                        editor.select(index)
                    else:
                        editor.select(None)
                        self.ws.click(self.lane, self.mapSceneToView(ev.scenePos()).x(),
                                      self.mapSceneToView(ev.scenePos()).y())
                    ev.accept()
                    return
        if ev.button() != QtCore.Qt.MouseButton.LeftButton:
            return
        ev.accept()
        if not self.sceneBoundingRect().contains(ev.scenePos()):  # forwarded from the y-axis
            if ev.double():
                self.ws.reset_y(self.lane)
            return
        pos = self.mapSceneToView(ev.scenePos())
        if ev.modifiers() & QtCore.Qt.KeyboardModifier.ShiftModifier:
            self.ws.set_region(None, final=True)
            return
        self.ws.click(self.lane, pos.x(), pos.y())


class OverviewViewBox(pg.ViewBox):
    """Click or drag anywhere on the overview to centre the view window on the cursor; the wheel
    grows/shrinks the window."""

    def __init__(self, ws: "Workspace"):
        super().__init__(enableMenu=False)
        self.ws = ws
        self.setMouseEnabled(x=False, y=False)

    def mouseClickEvent(self, ev):
        if ev.button() == QtCore.Qt.MouseButton.LeftButton:
            ev.accept()
            self.ws.center_view_at(self.mapSceneToView(ev.scenePos()).x())

    def wheelEvent(self, ev, axis=None):
        ev.accept()
        if ev.delta():
            self.ws.scale_view(0.9 ** (-ev.delta() / 120))  # scroll up grows the window (opposite of the lanes)

    def mouseDragEvent(self, ev, axis=None):
        if ev.button() != QtCore.Qt.MouseButton.LeftButton:
            ev.ignore()
            return
        ev.accept()
        self.ws.center_view_at(self.mapSceneToView(ev.scenePos()).x())
