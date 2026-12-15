"""Issue filtering and navigation independent of audio playback."""
import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import pytest
from PySide6 import QtWidgets

from pcg.annotation import Disagreement
from pcg.app import issues_panel
from pcg.engine.defects import Defect


@pytest.fixture
def panel():
    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    widget = issues_panel.IssuesPanel()
    yield widget
    widget.close()
    app.processEvents()


def test_filter_survives_refresh_and_falls_back_when_kind_disappears(panel):
    defect = Defect("overlap", 3, 4, "late")
    disagreement = Disagreement("extra", 1, 2, "early")
    panel.set_issues([defect], [disagreement])
    assert panel.listing.item(0).text().endswith("early")
    panel.filters.setCurrentIndex(2)
    panel.set_issues([defect], [disagreement])
    assert panel.listing.count() == 1
    assert panel.listing.item(0).text().endswith("late")
    panel.set_issues([], [disagreement])
    assert panel.filters.currentIndex() == 0
    assert panel.listing.item(0).text().endswith("early")


def test_shortcuts_reach_hidden_rows_and_wrap(panel, monkeypatch):
    monkeypatch.setattr(issues_panel, "_LIST_LIMIT", 1)
    jumps = []
    panel.jump_requested.connect(lambda *args: jumps.append(args))
    panel.set_issues([Defect("a", 1, 2, "first"), Defect("b", 3, 4, "last")], [])
    panel.listing.itemClicked.emit(panel.listing.item(1))
    assert not jumps
    panel.step(-1, 0)
    assert jumps[-1] == (3, 4, "last")
    panel.step(-1, 3.5)
    assert jumps[-1] == (1, 2, "first")
    panel.step(1, 5)
    assert jumps[-1] == (1, 2, "first")
    panel.set_issues([], [])
    panel.step(1, 0)
    assert len(jumps) == 3
