"""Shared detection records and box geometry."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum


class TrackingStatus(str, Enum):
    DETECTED = "DETECTED"
    TRACKED = "TRACKED"
    LOST = "LOST"


@dataclass(frozen=True)
class Detection:
    label: str
    confidence: float
    # x, y, width, height in source-frame pixels.
    bbox: tuple[int, int, int, int]
    track_id: int | str | None = None

    @property
    def center(self) -> tuple[int, int]:
        x, y, width, height = self.bbox
        return x + width // 2, y + height // 2


def bbox_iou(
    first: tuple[int, int, int, int], second: tuple[int, int, int, int]
) -> float:
    ax, ay, aw, ah = first
    bx, by, bw, bh = second
    x0, y0 = max(ax, bx), max(ay, by)
    x1, y1 = min(ax + aw, bx + bw), min(ay + ah, by + bh)
    intersection = max(0, x1 - x0) * max(0, y1 - y0)
    union = aw * ah + bw * bh - intersection
    return intersection / union if union else 0.0


def flip_bbox(
    bbox: tuple[int, int, int, int], frame_width: int
) -> tuple[int, int, int, int]:
    x, y, width, height = bbox
    return frame_width - x - width, y, width, height
