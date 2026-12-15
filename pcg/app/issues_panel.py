"""Filter and navigate Defects and Disagreements on the recording timeline."""
from bisect import bisect_left, bisect_right
from collections import Counter

from PySide6 import QtCore, QtWidgets

from pcg.annotation import Disagreement
from pcg.clock import clock_text
from pcg.engine.defects import Defect

from . import theme

_LIST_LIMIT = 5000


class IssuesPanel(QtWidgets.QWidget):
    jump_requested = QtCore.Signal(float, float, str)
    count_changed = QtCore.Signal(int)

    def __init__(self):
        super().__init__()
        self._issues: list[tuple[str, Defect | Disagreement]] = []
        self._rows: list[Defect | Disagreement] = []
        self._starts: list[float] = []
        self._last_jump: int | None = None
        self.filters = QtWidgets.QComboBox()
        self.filters.currentIndexChanged.connect(self._fill)
        self.listing = QtWidgets.QListWidget()
        self.listing.setFont(theme.mono_font(8.5))
        self.listing.itemActivated.connect(self._activate)
        self.listing.itemClicked.connect(self._activate)
        hint = QtWidgets.QLabel("]  next     [  previous")
        hint.setProperty("tone", "muted")
        layout = QtWidgets.QVBoxLayout(self)
        layout.setContentsMargins(8, 8, 8, 6)
        layout.addWidget(self.filters)
        layout.addWidget(self.listing, 1)
        layout.addWidget(hint)

    def set_issues(self, defects, disagreements) -> None:
        self._issues = [("Defect", d) for d in defects] + [("Disagreement", d) for d in disagreements]
        self._issues.sort(key=lambda row: row[1].start)
        counts = Counter((source, d.kind) for source, d in self._issues)
        self.count_changed.emit(len(self._issues))
        previous = self.filters.currentData()
        with QtCore.QSignalBlocker(self.filters):
            self.filters.clear()
            self.filters.addItem(f"All ({len(self._issues)})", None)
            for source in ("Defect", "Disagreement"):
                total = sum(n for (s, _), n in counts.items() if s == source)
                self.filters.addItem(f"{source}s ({total})", (source, None))
                for (s, kind), n in sorted(counts.items()):
                    if s == source:
                        self.filters.addItem(f"    {kind} ({n})", (source, kind))
            # Python tuples are stored as opaque objects by Qt. Compare by value.
            for i in range(self.filters.count()):
                if self.filters.itemData(i) == previous:
                    self.filters.setCurrentIndex(i)
                    break
        self._fill()

    def _fill(self) -> None:
        source, kind = self.filters.currentData() or (None, None)
        self._rows = [d for s, d in self._issues
                      if (source is None or s == source) and (kind is None or d.kind == kind)]
        self._last_jump = None
        self._starts = [d.start for d in self._rows]
        self.listing.clear()
        shown = self._rows[:_LIST_LIMIT]
        self.listing.addItems([f"{clock_text(d.start)}  {d.kind}: {d.message}" for d in shown])
        if len(self._rows) > len(shown):
            more = QtWidgets.QListWidgetItem(f"… {len(self._rows) - len(shown)} more (use ] / [)")
            more.setFlags(QtCore.Qt.ItemFlag.NoItemFlags)
            self.listing.addItem(more)

    def _activate(self, item) -> None:
        index = self.listing.row(item)
        if 0 <= index < _LIST_LIMIT:
            self._jump(index)

    def _jump(self, index: int) -> None:
        self._last_jump = index
        issue = self._rows[index]
        self.listing.setCurrentRow(index if index < _LIST_LIMIT else -1)
        self.jump_requested.emit(issue.start, issue.end, issue.message)

    def step(self, direction: int, center: float) -> None:
        if not self._rows:
            return
        # The workspace centers on the span midpoint. Searching by start alone
        # would make Previous land on the same span again after a jump.
        if self._last_jump is not None:
            current = self._rows[self._last_jump]
            if abs(center - (current.start + current.end) / 2) <= 1e-6:
                self._jump((self._last_jump + direction) % len(self._rows))
                return
        if direction > 0:
            index = bisect_right(self._starts, center + 1e-6)
        else:
            index = bisect_left(self._starts, center - 1e-6) - 1
        self._jump(index % len(self._rows))
