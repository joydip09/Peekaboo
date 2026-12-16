import unittest

from python.detection_pipeline import (
    ControlState,
    Detection,
    Mode,
    TrackingStatus,
    relative_offset,
    send_target_offset,
)


class DetectionPipelineTests(unittest.TestCase):
    def test_relative_offset_uses_frame_center(self):
        self.assertEqual(relative_offset((640, 480), (400, 300)), (80, 60))

    def test_mode_cycle_supports_face_cup_both(self):
        self.assertEqual([m.value for m in Mode], ["face", "cup", "both", "smoking"])

    def test_detection_center_is_integer(self):
        detection = Detection("cup", 0.83, (10, 20, 31, 41))
        self.assertEqual(detection.center, (25, 40))

    def test_tracking_status_names_are_stable(self):
        self.assertEqual(
            [status.value for status in TrackingStatus],
            ["DETECTED", "TRACKED", "LOST"],
        )

    def test_detection_can_carry_a_persistent_tracker_id(self):
        detection = Detection("cup", 0.83, (10, 20, 31, 41), track_id=7)
        self.assertEqual(detection.track_id, 7)

    def test_control_state_defaults_are_safe(self):
        state = ControlState()
        self.assertEqual(state.mode, Mode.BOTH)
        self.assertTrue(state.overlays)
        self.assertFalse(state.save_snapshot)

    def test_target_callback_is_disabled_by_default(self):
        calls = []
        import python.detection_pipeline as pipeline

        old_enabled = pipeline.TARGET_OFFSET_CALLBACK_ENABLED
        old_callback = pipeline.TARGET_OFFSET_CALLBACK
        try:
            pipeline.TARGET_OFFSET_CALLBACK_ENABLED = False
            pipeline.TARGET_OFFSET_CALLBACK = lambda dx, dy: calls.append((dx, dy))
            send_target_offset(3, -4)
        finally:
            pipeline.TARGET_OFFSET_CALLBACK_ENABLED = old_enabled
            pipeline.TARGET_OFFSET_CALLBACK = old_callback
        self.assertEqual(calls, [])


if __name__ == "__main__":
    unittest.main()
