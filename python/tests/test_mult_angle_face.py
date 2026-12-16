import unittest

from python.detection_pipeline import FaceDetector
from python.detection_types import flip_bbox


class MultiAngleFaceTests(unittest.TestCase):
    def test_flipped_profile_box_is_mapped_back_to_source_coordinates(self):
        self.assertEqual(flip_bbox((100, 20, 80, 100), 640), (460, 20, 80, 100))

    def test_face_detector_loads_profile_cascade(self):
        detector = FaceDetector()
        self.assertFalse(detector.profile_cascade.empty())


if __name__ == "__main__":
    unittest.main()
