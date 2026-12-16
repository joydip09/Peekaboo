import unittest
from pathlib import Path

import cv2
import numpy as np

from python.detection_pipeline import Detection, FaceDetector, FaceTrackManager


YUNET_MODEL = Path("models/face_detection_yunet_2023mar.onnx")


class Phase2FaceTests(unittest.TestCase):
    @unittest.skipUnless(YUNET_MODEL.is_file(), "optional local YuNet model is not installed")
    def test_yunet_backend_loads_configured_model(self):
        detector = FaceDetector(backend="yunet", yunet_model=YUNET_MODEL)
        self.assertEqual(detector.backend, "yunet")
        self.assertIsNotNone(detector.yunet)

    def test_missing_yunet_model_falls_back_to_haar(self):
        detector = FaceDetector(backend="yunet", yunet_model="models/missing-face.onnx")
        self.assertEqual(detector.backend, "haar")

    def test_kalman_prediction_holds_track_during_gap(self):
        manager = FaceTrackManager(max_missed=2, use_kalman=True)
        first = manager.update([Detection("face", 0.9, (100, 100, 80, 80))])[0]
        manager.update([Detection("face", 0.9, (110, 100, 80, 80))])
        held = manager.update([])[0]
        self.assertEqual(first.track_id, held.track_id)
        self.assertGreaterEqual(held.bbox[0], 100)

    @unittest.skipUnless(YUNET_MODEL.is_file(), "optional local YuNet model is not installed")
    def test_yunet_empty_frame_returns_no_faces(self):
        detector = FaceDetector(backend="yunet", yunet_model=YUNET_MODEL)
        frame = np.zeros((240, 320, 3), dtype=np.uint8)
        self.assertEqual(detector.detect(frame), [])

    def test_yunet_runtime_failure_switches_to_haar(self):
        detector = FaceDetector()

        class FailingYuNet:
            def setInputSize(self, _size):
                raise cv2.error("inference failed")

        detector.backend = "yunet"
        detector.yunet = FailingYuNet()
        frame = np.zeros((240, 320, 3), dtype=np.uint8)
        with self.assertWarns(RuntimeWarning):
            self.assertEqual(detector.detect(frame), [])
        self.assertEqual(detector.backend, "haar")
        self.assertIsNone(detector.yunet)


if __name__ == "__main__":
    unittest.main()
