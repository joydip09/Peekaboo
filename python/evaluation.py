"""Label-based detection metrics for Phase 2 validation.

This module deliberately does not invent accuracy from unlabeled live footage.
Provide per-frame ground-truth boxes to measure precision, recall, and false
positives for a detector/model configuration.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Sequence

from .detection_pipeline import Detection


@dataclass(frozen=True)
class EvaluationResult:
    true_positives: int
    false_positives: int
    false_negatives: int
    precision: float
    recall: float
    false_positives_per_frame: float



def _iou(first: tuple[int, int, int, int], second: tuple[int, int, int, int]) -> float:
    ax, ay, aw, ah = first
    bx, by, bw, bh = second
    x0, y0 = max(ax, bx), max(ay, by)
    x1, y1 = min(ax + aw, bx + bw), min(ay + ah, by + bh)
    intersection = max(0, x1 - x0) * max(0, y1 - y0)
    union = aw * ah + bw * bh - intersection
    return intersection / union if union else 0.0



def evaluate_frames(
    ground_truth: Sequence[Iterable[Detection]],
    predictions: Sequence[Iterable[Detection]],
    *,
    iou_threshold: float = 0.5,
) -> EvaluationResult:
    """Evaluate frame-aligned labeled detections with greedy one-to-one matching."""
    if len(ground_truth) != len(predictions):
        raise ValueError("ground_truth and predictions must have the same frame count")
    true_positives = false_positives = false_negatives = 0
    for expected, actual in zip(ground_truth, predictions):
        unmatched = list(expected)
        for candidate in sorted(actual, key=lambda item: item.confidence, reverse=True):
            matches = [
                (index, _iou(candidate.bbox, target.bbox))
                for index, target in enumerate(unmatched)
                if target.label == candidate.label
            ]
            if matches:
                best_index, best_overlap = max(matches, key=lambda item: item[1])
            else:
                best_index, best_overlap = -1, 0.0
            if best_overlap >= iou_threshold:
                true_positives += 1
                unmatched.pop(best_index)
            else:
                false_positives += 1
        false_negatives += len(unmatched)
    predicted = true_positives + false_positives
    actual = true_positives + false_negatives
    frame_count = len(ground_truth)
    return EvaluationResult(
        true_positives,
        false_positives,
        false_negatives,
        true_positives / predicted if predicted else 0.0,
        true_positives / actual if actual else 0.0,
        false_positives / frame_count if frame_count else 0.0,
    )
