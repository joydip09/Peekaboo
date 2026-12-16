"""Face and object detectors used by the PC-side pipeline."""

from __future__ import annotations

import warnings
from pathlib import Path
from typing import Iterable

import cv2
import numpy as np

try:
    from .detection_types import Detection, bbox_iou, flip_bbox
except ImportError:
    from detection_types import Detection, bbox_iou, flip_bbox


class FaceDetector:
    """OpenCV Haar face detector with an optional YuNet backend."""

    def __init__(
        self,
        scale_factor: float = 1.1,
        min_neighbors: int = 8,
        min_size: int = 80,
        profile_min_neighbors: int = 5,
        *,
        backend: str = "haar",
        yunet_model: str | Path | None = None,
        yunet_score_threshold: float = 0.6,
    ) -> None:
        frontal_path = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
        profile_path = cv2.data.haarcascades + "haarcascade_profileface.xml"
        self.cascade = cv2.CascadeClassifier(frontal_path)
        self.profile_cascade = cv2.CascadeClassifier(profile_path)
        if self.cascade.empty():
            raise RuntimeError(f"Could not load face cascade: {frontal_path}")
        self.scale_factor = scale_factor
        self.min_neighbors = min_neighbors
        self.profile_min_neighbors = profile_min_neighbors
        self.min_size = (min_size, min_size)
        self.backend = "haar"
        self.yunet = None
        if backend not in {"haar", "yunet"}:
            raise ValueError("face backend must be 'haar' or 'yunet'")
        if backend == "yunet":
            model_path = Path(yunet_model) if yunet_model else None
            if model_path is not None and model_path.is_file() and hasattr(cv2, "FaceDetectorYN"):
                try:
                    self.yunet = cv2.FaceDetectorYN.create(
                        str(model_path), "", (320, 320), yunet_score_threshold, 0.3, 5000
                    )
                    self.backend = "yunet"
                except cv2.error as error:
                    warnings.warn(
                        f"Could not load YuNet face model: {error}; using Haar",
                        RuntimeWarning,
                    )
            else:
                warnings.warn(
                    f"YuNet model unavailable at {model_path}; using Haar face detection",
                    RuntimeWarning,
                )

    def _detect_cascade(
        self,
        cascade: cv2.CascadeClassifier,
        gray: np.ndarray,
        min_neighbors: int,
    ) -> list[Detection]:
        if cascade.empty():
            return []
        rectangles, _, weights = cascade.detectMultiScale3(
            gray,
            scaleFactor=self.scale_factor,
            minNeighbors=min_neighbors,
            minSize=self.min_size,
            flags=cv2.CASCADE_SCALE_IMAGE,
            outputRejectLevels=True,
        )
        detections: list[Detection] = []
        for rectangle, weight in zip(rectangles, weights):
            score = float(np.clip((float(weight) + 1.0) / 2.0, 0.0, 1.0))
            x, y, width, height = (int(value) for value in rectangle)
            detections.append(Detection("face", score, (x, y, width, height)))
        return detections

    @staticmethod
    def _deduplicate(
        detections: Iterable[Detection], iou_threshold: float = 0.45
    ) -> list[Detection]:
        kept: list[Detection] = []
        for candidate in sorted(detections, key=lambda item: item.confidence, reverse=True):
            if all(bbox_iou(candidate.bbox, prior.bbox) < iou_threshold for prior in kept):
                kept.append(candidate)
        return kept

    def _detect_haar(self, frame: np.ndarray) -> list[Detection]:
        gray = cv2.equalizeHist(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY))
        detections = self._detect_cascade(self.cascade, gray, self.min_neighbors)
        detections.extend(
            self._detect_cascade(self.profile_cascade, gray, self.profile_min_neighbors)
        )
        flipped = cv2.flip(gray, 1)
        detections.extend(
            Detection(
                item.label,
                item.confidence,
                flip_bbox(item.bbox, frame.shape[1]),
            )
            for item in self._detect_cascade(
                self.profile_cascade, flipped, self.profile_min_neighbors
            )
        )
        return self._deduplicate(detections)

    def detect(self, frame: np.ndarray) -> list[Detection]:
        if self.backend == "yunet" and self.yunet is not None:
            height, width = frame.shape[:2]
            try:
                self.yunet.setInputSize((width, height))
                _, faces = self.yunet.detect(frame)
            except cv2.error as error:
                warnings.warn(
                    f"YuNet inference failed: {error}; switching to Haar",
                    RuntimeWarning,
                )
                self.yunet = None
                self.backend = "haar"
                return self._detect_haar(frame)
            if faces is None:
                return []
            return [
                Detection(
                    "face",
                    float(row[14]),
                    (int(row[0]), int(row[1]), max(1, int(row[2])), max(1, int(row[3]))),
                )
                for row in faces
            ]
        return self._detect_haar(frame)


class CupDetector:
    """Ultralytics detector restricted to the COCO cup class."""

    COCO_CUP_CLASS = 41

    def __init__(self, model_path: str = "yolo11n.pt", confidence: float = 0.50) -> None:
        try:
            from ultralytics import YOLO
        except ImportError as error:
            raise RuntimeError(
                "Cup detection requires ultralytics. Install python/requirements.txt."
            ) from error
        self.model = YOLO(model_path)
        self.confidence = confidence

    def detect(self, frame: np.ndarray) -> list[Detection]:
        results = self.model.predict(
            source=frame,
            conf=self.confidence,
            classes=[self.COCO_CUP_CLASS],
            verbose=False,
        )
        detections: list[Detection] = []
        for result in results:
            if result.boxes is None:
                continue
            for row in result.boxes.data.cpu().numpy():
                x1, y1, x2, y2 = (int(round(value)) for value in row[:4])
                detections.append(
                    Detection(
                        "cup",
                        float(row[4]),
                        (x1, y1, max(1, x2 - x1), max(1, y2 - y1)),
                    )
                )
        return detections

    def track(self, frame: np.ndarray) -> list[Detection]:
        """Track cup detections with Ultralytics' persistent ByteTrack IDs."""

        results = self.model.track(
            source=frame,
            persist=True,
            tracker="bytetrack.yaml",
            conf=self.confidence,
            classes=[self.COCO_CUP_CLASS],
            verbose=False,
        )
        detections: list[Detection] = []
        for result in results:
            if result.boxes is None:
                continue
            for row in result.boxes.data.cpu().numpy():
                x1, y1, x2, y2 = (int(round(value)) for value in row[:4])
                track_id = int(row[6]) if row.shape[0] > 6 else None
                detections.append(
                    Detection(
                        "cup",
                        float(row[4]),
                        (x1, y1, max(1, x2 - x1), max(1, y2 - y1)),
                        track_id=track_id,
                    )
                )
        return detections
