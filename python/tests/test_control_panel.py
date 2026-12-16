import json
import io
from pathlib import Path
import signal
import tempfile
import threading
import unittest
from urllib.request import urlopen
from unittest.mock import patch

import yaml

from python.config import load_config
from python.control_panel import (
    DashboardServer,
    PipelineProcess,
    _normalize_control_command,
)
from python.detection_pipeline import ControlPanel, ControlState


class ControlPanelTests(unittest.TestCase):
    def test_saves_valid_configuration_and_preserves_other_settings(self):
        with tempfile.TemporaryDirectory() as directory:
            config_path = Path(directory) / "config.yaml"
            config_path.write_text(
                "custom_setting: keep-me\nmode: smoking\n"
                "models:\n  cup_model: old-model.pt\n  cup_confidence: 0.6\n"
                "intervals:\n  cup: 2\n",
                encoding="utf-8",
            )
            manager = PipelineProcess(Path(directory), config_path)
            form = manager.config()
            form["mode"] = "smoking"
            form["stream"]["url"] = "http://192.0.2.10/stream"
            form["snapshots"]["directory"] = "captures"
            manager.save_config(form)

            saved = load_config(config_path)
            document = yaml.safe_load(config_path.read_text(encoding="utf-8"))

            self.assertEqual(saved.mode, "smoking")
            self.assertEqual(saved.stream.url, "http://192.0.2.10/stream")
            self.assertEqual(saved.snapshot_dir, "captures")
            self.assertEqual(document["custom_setting"], "keep-me")
            self.assertNotIn("cup_model", document["models"])
            self.assertNotIn("cup_confidence", document["models"])
            self.assertNotIn("cup", document["intervals"])

    def test_invalid_config_does_not_replace_existing_file(self):
        with tempfile.TemporaryDirectory() as directory:
            config_path = Path(directory) / "config.yaml"
            config_path.write_text("mode: smoking\n", encoding="utf-8")
            original = config_path.read_bytes()
            manager = PipelineProcess(Path(directory), config_path)
            form = manager.config()
            form["intervals"]["face"] = 0

            with self.assertRaises(ValueError):
                manager.save_config(form)

            self.assertEqual(config_path.read_bytes(), original)
            self.assertEqual(list(Path(directory).glob(".config.yaml.*.tmp")), [])

    def test_live_control_payload_is_validated(self):
        normalized = _normalize_control_command(
            {
                "mode": "smoking",
                "smoking_confidence": 0.6,
                "torch_level": 40,
                "roi_selection": [0.1, 0.2, 0.3, 0.4],
            }
        )
        self.assertEqual(
            normalized,
            {
                "mode": "smoking",
                "smoking_confidence": 0.6,
                "torch_level": 40,
                "roi_selection": [0.1, 0.2, 0.3, 0.4],
            },
        )
        with self.assertRaises(ValueError):
            _normalize_control_command({"mode": "unsupported"})
        with self.assertRaises(ValueError):
            _normalize_control_command({"smoking_paused": "false"})
        with self.assertRaises(ValueError):
            _normalize_control_command({"roi_selection": [0.9, 0.9, 0.2, 0.2]})

    def test_remote_controls_update_opencv_trackbars(self):
        with (
            patch("python.detection_pipeline.cv2.namedWindow"),
            patch("python.detection_pipeline.cv2.createTrackbar"),
            patch("python.detection_pipeline.cv2.setTrackbarPos") as set_trackbar,
        ):
            panel = ControlPanel(ControlState())
            panel.apply_remote_command(
                {"mode": "smoking", "save_snapshot": True, "torch_level": 40}
            )

        calls = [call.args for call in set_trackbar.call_args_list]
        self.assertIn(("Mode 0=face 1=smoking", panel.WINDOW, 1), calls)
        self.assertIn(("Save snapshot", panel.WINDOW, 1), calls)
        self.assertIn(("Torch %", panel.CAMERA_WINDOW, 40), calls)

    def test_headless_controls_update_state_without_opening_windows(self):
        state = ControlState()
        with (
            patch("python.detection_pipeline.cv2.namedWindow") as named_window,
            patch("python.detection_pipeline.cv2.createTrackbar") as create_trackbar,
        ):
            panel = ControlPanel(state, show_window=False)
            panel.apply_remote_command(
                {
                    "mode": "face",
                    "smoking_confidence": 0.7,
                    "smoking_enabled": False,
                    "roi_selection": [0.1, 0.2, 0.3, 0.4],
                    "target_cycle": True,
                }
            )
            result = panel.read()

        self.assertEqual(result.mode.value, "face")
        self.assertEqual(result.smoking_confidence, 0.7)
        self.assertFalse(result.smoking_enabled)
        self.assertEqual(result.roi_selection, (0.1, 0.2, 0.3, 0.4))
        self.assertTrue(result.target_cycle)
        named_window.assert_not_called()
        create_trackbar.assert_not_called()

    def test_pipeline_manager_starts_and_stops_cleanly(self):
        class FakeProcess:
            pid = 1234
            stdin = io.StringIO()
            stdout = io.StringIO(
                "preview_url=http://127.0.0.1:4321/preview.mjpg\n"
                "performance capture_fps=20.0 processing_fps=18.0\n"
            )
            returncode = None

            def poll(self):
                return self.returncode

            def send_signal(self, value):
                self.signal = value
                self.returncode = 0

            def wait(self, timeout=None):
                return self.returncode

        with tempfile.TemporaryDirectory() as directory:
            manager = PipelineProcess(Path(directory), Path(directory) / "config.yaml")
            process = FakeProcess()
            with patch("python.control_panel.subprocess.Popen", return_value=process) as popen:
                self.assertEqual(manager.start(), process.pid)
                manager._reader.join(timeout=1.0)
                self.assertIn("--web-preview", popen.call_args.args[0])
                self.assertEqual(
                    manager.status()["preview_url"],
                    "http://127.0.0.1:4321/preview.mjpg",
                )
                self.assertEqual(manager.stop(), "Pipeline stopped")

            self.assertEqual(process.signal, signal.SIGINT)
            self.assertEqual(manager.status()["returncode"], 0)
            command = popen.call_args.args[0]
            self.assertIn("--control-stdin", command)

    def test_local_dashboard_serves_configuration(self):
        with tempfile.TemporaryDirectory() as directory:
            config_path = Path(directory) / "config.yaml"
            manager = PipelineProcess(Path(directory), config_path)
            server = DashboardServer(("127.0.0.1", 0), manager)
            thread = threading.Thread(target=server.serve_forever, daemon=True)
            thread.start()
            try:
                root = f"http://127.0.0.1:{server.server_port}"
                with urlopen(root, timeout=2.0) as response:
                    page = response.read().decode("utf-8")
                self.assertIn(
                    '<select data-config="mode"><option>face</option><option>smoking</option></select>',
                    page,
                )
                self.assertIn(
                    '<select id="liveMode"><option>face</option><option>smoking</option></select>',
                    page,
                )
                self.assertIn('<img id="previewImage"', page)
                self.assertIn('id="selectRoi"', page)
                self.assertIn("let liveControlsDirty = false", page)
                self.assertIn(
                    "if (!liveControlsDirty && data.live_controls && Object.keys(data.live_controls).length)",
                    page,
                )

                address = f"{root}/api/config"
                with urlopen(address, timeout=2.0) as response:
                    document = json.loads(response.read())
                self.assertEqual(document["stream"]["url"], "http://192.168.10.93/stream")
                self.assertEqual(document["snapshots"]["directory"], "snapshots")
            finally:
                server.shutdown()
                server.server_close()
                thread.join(timeout=2.0)


if __name__ == "__main__":
    unittest.main()
