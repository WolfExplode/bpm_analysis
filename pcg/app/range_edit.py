"""Apply a background range result to the annotation that requested it."""
from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

from pcg import annotation as an

if TYPE_CHECKING:
    from pcg.reanalysis import RangeResult
    from .state import AnnotationDoc


class SelectionChanged(ValueError):
    """The returned labels no longer match the requested selection."""


@dataclass(frozen=True)
class PendingRangeEdit:
    path: str
    doc: AnnotationDoc
    start: float
    end: float
    original: an.Spans

    @classmethod
    def capture(cls, path: str, doc: AnnotationDoc, start: float, end: float) -> PendingRangeEdit:
        return cls(path, doc, start, end, tuple(s for s in doc.spans if s.overlaps(start, end)))

    def matches(self, path: str | None, doc: AnnotationDoc | None) -> bool:
        return path == self.path and doc is self.doc

    def apply(self, result: RangeResult) -> bool:
        if (result.start, result.end) != (self.start, self.end):
            raise SelectionChanged("Selection result had different bounds; labels were kept.")
        current = tuple(s for s in self.doc.spans if s.overlaps(self.start, self.end))
        if current != self.original:
            raise SelectionChanged("Selection was edited while analysis ran; labels were kept. Run again to replace them.")
        return self.doc.apply(lambda spans: an.replace_selection(spans, self.start, self.end, result.spans))
