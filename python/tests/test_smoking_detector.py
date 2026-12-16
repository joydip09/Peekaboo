import unittest

import numpy as np

from python.detection_pipeline import Detection, Mode
from python.smoking_detector import SmokingDetector, context_region


class SmokingDetectorTests(unittest.TestCase):
    def test_smoking_mode_is_available_without_removing_previous_modes(self):
        self.assertEqual([mode.value for mode in Mode], ["face", "cup", "both", "smoking"])

    def test_context_region_is_clipped_and_includes_mouth_torso_zone(self):
        region = context_region((480, 640), (240, 160, 100, 100))
        self.assertEqual(region, (160, 190, 260, 290))

    def test_fallback_returns_structured_empty_result_for_static_frame(self):
        detector = SmokingDetector()
        frame = np.zeros((120, 160, 3), dtype=np.uint8)
        face = Detection("face", 0.9, (50, 20, 40, 40))
        result = detector.update(frame, [face])
        self.assertEqual(len(result.face_tracks), 1)
        self.assertEqual(result.face_tracks[0].track_id, 1)
        self.assertEqual(result.detections, ())
        self.assertTrue(all(item.label in {"cigarette", "smoke", "smoking_cue"} for item in result.detections))


if __name__ == "__main__":
    unittest.main()
