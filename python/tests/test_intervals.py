import unittest
import warnings
from types import SimpleNamespace

import numpy as np

from python.detection_pipeline import Detection, DetectionPipeline, Mode
from python.smoking_detector import SmokingDetector


class CountingFaceDetector:
    def __init__(self):
        self.calls = 0

    def detect(self, frame):
        self.calls += 1
        return [Detection("face", 0.9, (20, 20, 80, 80))]


class FakeTensor:
    def __init__(self, value):
        self.value = np.asarray(value, dtype=np.float32)
        self.cpu_calls = 0

    def cpu(self):
        self.cpu_calls += 1
        return self

    def numpy(self):
        return self.value


class FakeSmokingModel:
    def __init__(self):
        self.calls = 0
        self.box_data = None

    def predict(self, **_kwargs):
        self.calls += 1
        self.box_data = FakeTensor([[2, 2, 12, 12, 0.9, 0]])
        return [SimpleNamespace(boxes=SimpleNamespace(data=self.box_data), names={0: "cigarette"})]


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

    def test_cached_smoking_detections_are_not_counted_as_new_evidence(self):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            detector = SmokingDetector()
        model = FakeSmokingModel()
        detector.model = model
        frame = np.zeros((120, 160, 3), dtype=np.uint8)
        face = Detection("face", 0.9, (50, 20, 40, 40))

        fresh = detector.update(frame, [face], run_inference=True)
        self.assertEqual(fresh.states[0].hits, 1)
        for _ in range(5):
            cached = detector.update(frame, [face], run_inference=False)
            self.assertEqual(cached.states[0].hits, 1)
            self.assertEqual(len(cached.detections), 1)
        self.assertEqual(model.calls, 1)

        next_fresh = detector.update(frame, [face], run_inference=True)
        self.assertEqual(next_fresh.states[0].hits, 2)
        self.assertEqual(model.calls, 2)
        self.assertEqual(model.box_data.cpu_calls, 1)

    def test_model_inference_failure_switches_to_visible_fallback(self):
        class FailingModel:
            def predict(self, **_kwargs):
                raise RuntimeError("inference failed")

        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            detector = SmokingDetector()
        detector.model = FailingModel()
        frame = np.zeros((120, 160, 3), dtype=np.uint8)
        face = Detection("face", 0.9, (50, 20, 40, 40))

        with self.assertLogs("python.smoking_detector", level="WARNING"):
            result = detector.update(frame, [face])

        self.assertFalse(detector.using_custom_model)
        self.assertEqual(len(result.face_tracks), 1)


if __name__ == "__main__":
    unittest.main()
