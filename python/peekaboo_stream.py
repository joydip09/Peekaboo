"""Robust MJPEG ingestion and preview for the Peekaboo ESP32-CAM.

Frame ingestion is exposed independently through MjpegStream.iter_frames(), so
vision consumers can use the same decoded frames without opening a preview.
"""

from __future__ import annotations

import argparse
import time
from dataclasses import dataclass
from typing import Iterator
from urllib.error import URLError
from urllib.request import Request, urlopen

import cv2
import numpy as np


@dataclass(frozen=True)
class StreamFrame:
    """A decoded camera frame and its local capture metadata."""

    image: np.ndarray
    captured_at: float
    sequence: int


class MjpegStream:
    """Reconnectable multipart MJPEG reader with JPEG validation.

    The iterator yields only successfully decoded BGR OpenCV images. Network
    reconnects and malformed JPEG parts are handled internally, so downstream
    detectors and trackers see a clean frame stream.
    """

    def __init__(
        self,
        url: str,
        *,
        connect_timeout: float = 5.0,
        read_timeout: float = 5.0,
        reconnect_delay: float = 1.0,
        max_buffer_bytes: int = 4 * 1024 * 1024,
    ) -> None:
        self.url = url
        self.connect_timeout = connect_timeout
        self.read_timeout = read_timeout
        self.reconnect_delay = reconnect_delay
        self.max_buffer_bytes = max_buffer_bytes
        self._sequence = 0

    def _open(self):
        request = Request(self.url, headers={"User-Agent": "peekaboo-stream/1.0"})
        response = urlopen(request, timeout=self.connect_timeout)
        # HTTPResponse has a socket timeout after connect; this prevents a
        # stalled camera from blocking the iterator forever.
        response.fp.raw._sock.settimeout(self.read_timeout)
        return response

    def iter_frames(self) -> Iterator[StreamFrame]:
        """Yield valid BGR frames, reconnecting after stream failures."""

        buffer = bytearray()
        while True:
            response = None
            try:
                response = self._open()
                while True:
                    chunk = response.read(8192)
                    if not chunk:
                        raise ConnectionError("camera closed the MJPEG stream")
                    buffer.extend(chunk)
                    if len(buffer) > self.max_buffer_bytes:
                        # Keep only data from the most recent JPEG marker. This
                        # bounds memory when a server sends a broken part.
                        start = buffer.rfind(b"\xff\xd8")
                        buffer = bytearray(buffer[start:] if start >= 0 else b"")

                    while True:
                        start = buffer.find(b"\xff\xd8")
                        if start < 0:
                            # Preserve a possible split SOI marker.
                            buffer = buffer[-1:]
                            break
                        end = buffer.find(b"\xff\xd9", start + 2)
                        if end < 0:
                            if start:
                                del buffer[:start]
                            break

                        jpeg = bytes(buffer[start : end + 2])
                        del buffer[: end + 2]
                        encoded = np.frombuffer(jpeg, dtype=np.uint8)
                        image = cv2.imdecode(encoded, cv2.IMREAD_COLOR)
                        if image is None or image.size == 0:
                            continue

                        self._sequence += 1
                        yield StreamFrame(
                            image=image,
                            captured_at=time.monotonic(),
                            sequence=self._sequence,
                        )
            except (OSError, URLError, TimeoutError, ConnectionError, ValueError):
                time.sleep(self.reconnect_delay)
            finally:
                if response is not None:
                    response.close()

    def frames(self) -> Iterator[np.ndarray]:
        """Yield only decoded BGR images for detector/tracker pipelines."""

        for frame in self.iter_frames():
            yield frame.image


def show_preview(stream: MjpegStream, window_name: str = "Peekaboo ESP32-CAM") -> None:
    """Display a live preview; press q or ESC to exit."""

    frame_count = 0
    fps = 0.0
    fps_started = time.monotonic()
    last_frame_time = fps_started

    try:
        for packet in stream.iter_frames():
            now = time.monotonic()
            if now - last_frame_time > 2.0:
                frame_count = 0
                fps_started = now
            frame_count += 1
            elapsed = now - fps_started
            if elapsed >= 0.5:
                fps = frame_count / elapsed

            preview = packet.image.copy()
            cv2.putText(
                preview,
                f"FPS: {fps:.1f}  Frame: {packet.sequence}",
                (12, 28),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (0, 255, 0),
                2,
                cv2.LINE_AA,
            )
            cv2.imshow(window_name, preview)
            last_frame_time = now

            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27):
                break
    finally:
        cv2.destroyAllWindows()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "url",
        nargs="?",
        default="http://192.168.10.93/stream",
        help="ESP32-CAM MJPEG URL",
    )
    parser.add_argument("--reconnect-delay", type=float, default=1.0)
    args = parser.parse_args()

    stream = MjpegStream(args.url, reconnect_delay=max(0.0, args.reconnect_delay))
    show_preview(stream)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
