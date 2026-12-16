import tempfile
import unittest
from pathlib import Path

from python.config import load_config


class ConfigTests(unittest.TestCase):
    def test_loads_centralized_yaml_values(self):
        config = load_config("config.yaml")
        self.assertEqual(config.face_backend, "haar")
        self.assertEqual(config.face_detection_interval, 1)
        self.assertEqual(config.stream.read_timeout, 5.0)

    def test_missing_file_uses_safe_defaults(self):
        config = load_config(Path(tempfile.gettempdir()) / "peekaboo-missing-config.yaml")
        self.assertEqual(config.mode, "smoking")
        self.assertEqual(config.smoking_confidence, 0.55)
        self.assertEqual(config.smoking_detection_interval, 1)


if __name__ == "__main__":
    unittest.main()
