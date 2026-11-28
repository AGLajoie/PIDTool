from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any


class TagCategory(str, Enum):
    EQUIPMENT = "equipment"
    INSTRUMENT = "instrument"
    LINE_NUMBER = "line_number"
    OFF_PAGE = "off_page"
    NOTE = "note"


BBox = tuple[float, float, float, float]  # (x1, y1, x2, y2)
Point = tuple[float, float]


@dataclass(slots=True)
class TextDetection:
    text: str
    bbox: BBox
    conf: float
    angle: int
    category: TagCategory = TagCategory.NOTE

    def to_dict(self) -> dict[str, Any]:
        return {
            "text": self.text,
            "bbox": [round(v, 2) for v in self.bbox],
            "conf": round(self.conf, 4),
            "angle": self.angle,
            "category": self.category.value,
        }


@dataclass(slots=True)
class SymbolDetection:
    symbol_id: str
    label: str
    bbox: BBox
    conf: float
    tags: list[TextDetection] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "symbol_id": self.symbol_id,
            "label": self.label,
            "bbox": [round(v, 2) for v in self.bbox],
            "conf": round(self.conf, 4),
            "tags": [t.to_dict() for t in self.tags],
        }


@dataclass(slots=True)
class Segment:
    p1: Point
    p2: Point
    orientation: str  # "H", "V", or "D"


@dataclass(slots=True)
class Arrowhead:
    tip: Point
    base_center: Point
    direction: Point  # unit vector
    bbox: BBox


@dataclass(slots=True)
class LinePolyline:
    line_id: str
    points: list[Point]
    line_number: str | None = None
    direction: str = "undirected"  # "forward", "reverse", "undirected"


@dataclass(slots=True)
class ValidationReport:
    confidence_score: float
    warnings: list[str]