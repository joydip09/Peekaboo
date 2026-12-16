import tempfile
import unittest
from pathlib import Path

from python.config import load_config


class ConfigTests(unittest.TestCase):
    def test_loads_centralized_yaml_values(self):
        with tempfile.TemporaryDirectory() as directory:
            config_path = Path(directory) / "config.yaml"
            config_path.write_text(
                "mode: face\n"
                "models:\n  face_backend: yunet\n"
                "intervals:\n  face: 3\n"
                "stream:\n  read_timeout: 7\n",
                encoding="utf-8",
            )
            config = load_config(config_path)

        self.assertEqual(config.mode, "face")
        self.assertEqual(config.face_backend, "yunet")
        self.assertEqual(config.face_detection_interval, 3)
        self.assertEqual(config.stream.read_timeout, 7.0)

    def test_missing_file_uses_safe_defaults(self):
        config = load_config(Path(tempfile.gettempdir()) / "peekaboo-missing-config.yaml")
        self.assertEqual(config.mode, "smoking")
        self.assertEqual(config.smoking_confidence, 0.55)
        self.assertEqual(config.smoking_detection_interval, 1)


if __name__ == "__main__":
    unittest.main()
