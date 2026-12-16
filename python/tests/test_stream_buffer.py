import time
import unittest

import numpy as np

from python.peekaboo_stream import LatestFrameBuffer, StreamFrame


class LatestFrameBufferTests(unittest.TestCase):
    def test_returns_newest_frame_and_counts_replacements(self):
        buffer = LatestFrameBuffer()
        image = np.zeros((2, 2, 3), dtype=np.uint8)
        buffer.publish(StreamFrame(image, time.monotonic(), 1))
        buffer.publish(StreamFrame(image, time.monotonic(), 2))
        frame = buffer.read(after_sequence=0, timeout=0.01)
        self.assertEqual(frame.sequence, 2)
        self.assertEqual(buffer.dropped_frames, 1)

    def test_read_waits_for_a_newer_sequence(self):
        buffer = LatestFrameBuffer()
        self.assertIsNone(buffer.read(after_sequence=5, timeout=0.001))


if __name__ == "__main__":
    unittest.main()
