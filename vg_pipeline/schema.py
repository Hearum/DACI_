from __future__ import annotations

from dataclasses import dataclass


@dataclass(slots=True)
class Detection:
    bbox_xyxy: tuple[int, int, int, int]
    score: float
    label: str
    source: str
