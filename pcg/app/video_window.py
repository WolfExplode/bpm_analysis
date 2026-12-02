"""Video preview driven by the workspace audio transport."""
from __future__ import annotations

from PySide6 import QtCore, QtGui, QtWidgets

from .audio import Player


class VideoWindow(QtWidgets.QDialog):
    def __init__(self, transport: Player, parent: QtWidgets.QWidget):
        super().__init__(parent)
        self.setWindowTitle("Video")
        self.resize(640, 420)
        self.transport = transport
        self.media = None
        self.video = None
        self.last_target = 0
        self._drag_offset = None
        self.message = QtWidgets.QLabel("Open a recording to view its video.")
        self.message.setWordWrap(True)
        self.message.setAlignment(QtCore.Qt.AlignmentFlag.AlignCenter)
        self.layout_box = QtWidgets.QVBoxLayout(self)
        self.layout_box.addWidget(self.message, 1)

    def showEvent(self, event) -> None:
        super().showEvent(event)
        QtWidgets.QApplication.instance().installEventFilter(self)

    def hideEvent(self, event) -> None:
        QtWidgets.QApplication.instance().removeEventFilter(self)
        self._end_drag()
        super().hideEvent(event)

    def _end_drag(self) -> None:
        if self._drag_offset is not None:
            self._drag_offset = None
            self.releaseMouse()

    def eventFilter(self, target, event) -> bool:
        kind = event.type()
        mouse = QtCore.QEvent.Type
        if kind not in (mouse.MouseButtonPress, mouse.MouseMove, mouse.MouseButtonRelease):
            return False
        right = QtCore.Qt.MouseButton.RightButton
        if kind == mouse.MouseButtonPress and event.button() == right:
            # QVideoWidget can deliver input to a native child window on Windows.
            if isinstance(target, QtGui.QWindow):
                handle = self.windowHandle()
                if target != handle and not (handle and handle.isAncestorOf(target)):
                    return False
            elif not isinstance(target, QtWidgets.QWidget) or target.window() != self:
                return False
            self._drag_offset = event.globalPosition().toPoint() - self.frameGeometry().topLeft()
            self.grabMouse()
            return True
        if self._drag_offset is not None:
            if kind == mouse.MouseMove and event.buttons() & right:
                self.move(event.globalPosition().toPoint() - self._drag_offset)
                return True
            if kind == mouse.MouseButtonRelease and event.button() == right:
                self._end_drag()
                return True
        return False

    def set_recording(self, path: str | None) -> None:
        if not path:
            if self.media is not None:
                self.media.setSource(QtCore.QUrl())
            self._show_message("Open a recording to view its video.")
            return

        from PySide6.QtMultimedia import QMediaPlayer
        from PySide6.QtMultimediaWidgets import QVideoWidget

        source = QtCore.QUrl.fromLocalFile(path)
        if self.media is not None and self.media.source() == source:
            self.sync()
            return
        if self.media is None:
            self.video = QVideoWidget(self)
            self.layout_box.insertWidget(0, self.video, 1)
            self.media = QMediaPlayer(self)
            # Leave audio output disconnected. The transport owns gain, filtering and loops.
            self.media.setVideoOutput(self.video)
            self.media.mediaStatusChanged.connect(self._status_changed)
            self.media.errorOccurred.connect(
                lambda error, message: self._show_message(message or "Unable to open this video."))
        self._show_message("Loading video…")
        self.last_target = 0
        self.media.setSource(source)

    def _show_message(self, text: str) -> None:
        self.message.setText(text)
        self.message.show()
        if self.video is not None:
            self.video.hide()

    def _status_changed(self, status) -> None:
        from PySide6.QtMultimedia import QMediaPlayer

        if status != QMediaPlayer.MediaStatus.LoadedMedia:
            return
        if not self.media.videoTracks():
            self._show_message("This recording has no video track.")
            return
        self.message.hide()
        self.video.show()
        self.sync()

    def sync(self) -> None:
        if self.video is None or self.video.isHidden():
            return
        target = round(self.transport.position * 1000)
        playing = self.transport.playing
        if not playing and self.media.isPlaying():
            self.media.pause()
        if self.media.duration() > 0:
            target = min(target, self.media.duration())
        # Audio advances in blocks. Correct substantial drift and follow paused seeks precisely.
        if target < self.last_target or abs(self.media.position() - target) > (150 if playing else 0):
            self.media.setPosition(target)
        self.last_target = target
        if playing and not self.media.isPlaying() and target < self.media.duration():
            self.media.play()
        elif not playing and self.media.playbackState() == self.media.PlaybackState.StoppedState:
            self.media.pause()  # decode the frame at the initial playhead
