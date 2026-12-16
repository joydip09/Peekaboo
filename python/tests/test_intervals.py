import unittest

import numpy as np

from python.detection_pipeline import Detection, DetectionPipeline, Mode


class CountingFaceDetector:
    def __init__(self):
        self.calls = 0

    def detect(self, frame):
        self.calls += 1
        return [Detection("face", 0.9, (20, 20, 80, 80))]


class IntervalTests(unittest.TestCase):
    def test_face_detector_interval_reuses_tracker_between_inference_frames(self):
        detector = CountingFaceDetector()
        pipeline = DetectionPipeline(face_detector=detector, face_detection_interval=3)
        frame = np.zeros((120, 160, 3), dtype=np.uint8)
        pipeline.track(frame, Mode.FACE)
        pipeline.track(frame, Mode.FACE)
        pipeline.track(frame, Mode.FACE)
        self.assertEqual(detector.calls, 1)
        pipeline.track(frame, Mode.FACE)
        self.assertEqual(detector.calls, 2)


if __name__ == "__main__":
    unittest.main()
