"""Robust MJPEG ingestion and preview for the Peekaboo ESP32-CAM.

Frame ingestion is exposed independently through MjpegStream.iter_frames(), so
vision consumers can use the same decoded frames without opening a preview.
"""

from __future__ import annotations

import argparse
import logging
import socket
import threading
import time
from dataclasses import dataclass
from typing import Iterator
from urllib.error import URLError
from urllib.request import Request, urlopen

import cv2
import numpy as np


LOGGER = logging.getLogger(__name__)


@dataclass(frozen=True)
class StreamFrame:
    """A decoded camera frame and its local capture metadata."""

    image: np.ndarray
    captured_at: float
    sequence: int


@dataclass(frozen=True)
class StreamStats:
    decoded_frames: int
    invalid_frames: int
    reconnects: int
    bytes_received: int
    dropped_frames: int


class LatestFrameBuffer:
    """Thread-safe size-one buffer that always exposes the newest frame."""

    def __init__(self) -> None:
        self._condition = threading.Condition()
        self._latest: StreamFrame | None = None
        self._delivered_sequence = -1
        self.dropped_frames = 0

    def publish(self, frame: StreamFrame) -> None:
        with self._condition:
            if (
                self._latest is not None
                and self._latest.sequence > self._delivered_sequence
                and self._latest.sequence < frame.sequence
            ):
                self.dropped_frames += frame.sequence - self._latest.sequence
            self._latest = frame
            self._condition.notify_all()

    def read(self, *, after_sequence: int = -1, timeout: float | None = None) -> StreamFrame | None:
        deadline = None if timeout is None else time.monotonic() + timeout
        with self._condition:
            while self._latest is None or self._latest.sequence <= after_sequence:
                if deadline is None:
                    self._condition.wait()
                else:
                    remaining = deadline - time.monotonic()
                    if remaining <= 0:
                        return None
                    self._condition.wait(remaining)
            self._delivered_sequence = self._latest.sequence
            return self._latest

    def wake(self) -> None:
        with self._condition:
            self._condition.notify_all()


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
        self._latest = LatestFrameBuffer()
        self._stop_event = threading.Event()
        self._reader_thread: threading.Thread | None = None
        self._stats_lock = threading.Lock()
        self._response_lock = threading.Lock()
        self._active_response = None
        self._decoded_frames = 0
        self._invalid_frames = 0
        self._reconnects = 0
        self._bytes_received = 0

    def _open(self):
        request = Request(self.url, headers={"User-Agent": "peekaboo-stream/1.0"})
        response = urlopen(request, timeout=self.connect_timeout)
        # HTTPResponse has a socket timeout after connect; this prevents a
        # stalled camera from blocking the iterator forever.
        response.fp.raw._sock.settimeout(self.read_timeout)
        return response

    @property
    def stats(self) -> StreamStats:
        with self._stats_lock:
            return StreamStats(
                self._decoded_frames,
                self._invalid_frames,
                self._reconnects,
                self._bytes_received,
                self._latest.dropped_frames,
            )

    def start(self) -> "MjpegStream":
        """Start background acquisition with a latest-frame-only buffer."""
        if self._reader_thread is not None and self._reader_thread.is_alive():
            return self
        self._stop_event.clear()
        self._reader_thread = threading.Thread(
            target=self._reader_loop,
            name="peekaboo-mjpeg-reader",
            daemon=True,
        )
        self._reader_thread.start()
        return self

    def stop(self) -> None:
        self._stop_event.set()
        self._latest.wake()
        with self._response_lock:
            response = self._active_response
        if response is not None:
            self._close_response(response)
        reader_thread = self._reader_thread
        if reader_thread is not None and reader_thread is not threading.current_thread():
            join_timeout = max(1.0, min(self.read_timeout + 0.5, 5.0))
            reader_thread.join(timeout=join_timeout)
            if reader_thread.is_alive():
                LOGGER.warning("MJPEG reader thread did not stop within %.1f seconds", join_timeout)
                return
        self._reader_thread = None

    @staticmethod
    def _close_response(response) -> None:
        try:
            response.fp.raw._sock.shutdown(socket.SHUT_RDWR)
        except (AttributeError, OSError):
            pass
        try:
            response.close()
        except OSError as error:
            LOGGER.warning("Could not close MJPEG response cleanly: %s", error)

    def read_latest(self, *, after_sequence: int = -1, timeout: float = 1.0) -> StreamFrame | None:
        """Read the newest frame, skipping any frames accumulated meanwhile."""
        self.start()
        return self._latest.read(after_sequence=after_sequence, timeout=timeout)

    def iter_latest(self) -> Iterator[StreamFrame]:
        """Yield frames from the background latest-frame buffer."""
        self.start()
        sequence = -1
        while not self._stop_event.is_set():
            packet = self.read_latest(after_sequence=sequence, timeout=1.0)
            if packet is None:
                continue
            sequence = packet.sequence
            yield packet

    def _reader_loop(self) -> None:
        try:
            for packet in self.iter_frames():
                if self._stop_event.is_set():
                    break
                self._latest.publish(packet)
        finally:
            self._latest.wake()

    def iter_frames(self) -> Iterator[StreamFrame]:
        """Yield valid BGR frames, reconnecting after stream failures."""

        while not self._stop_event.is_set():
            response = None
            buffer = bytearray()
            try:
                response = self._open()
                with self._response_lock:
                    self._active_response = response
                while not self._stop_event.is_set():
                    chunk = response.read(8192)
                    if not chunk:
                        raise ConnectionError("camera closed the MJPEG stream")
                    with self._stats_lock:
                        self._bytes_received += len(chunk)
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
                        captured_at = time.monotonic()
                        encoded = np.frombuffer(jpeg, dtype=np.uint8)
                        try:
                            image = cv2.imdecode(encoded, cv2.IMREAD_COLOR)
                        except cv2.error:
                            image = None
                        if image is None or image.size == 0:
                            with self._stats_lock:
                                self._invalid_frames += 1
                            continue

                        self._sequence += 1
                        with self._stats_lock:
                            self._decoded_frames += 1
                        yield StreamFrame(
                            image=image,
                            captured_at=captured_at,
                            sequence=self._sequence,
                        )
            except (OSError, URLError, TimeoutError, ConnectionError, ValueError):
                if not self._stop_event.is_set():
                    with self._stats_lock:
                        self._reconnects += 1
                    self._stop_event.wait(self.reconnect_delay)
            finally:
                if response is not None:
                    with self._response_lock:
                        if self._active_response is response:
                            self._active_response = None
                    self._close_response(response)

    def frames(self) -> Iterator[np.ndarray]:
        """Yield only decoded BGR images for detector/tracker pipelines."""

        for frame in self.iter_frames():
            yield frame.image


def show_preview(stream: MjpegStream, window_name: str = "Peekaboo ESP32-CAM") -> None:
    """Display a live preview; press q or ESC to exit."""

    frame_count = 0
    fps = 0.0
    fps_started = time.monotonic()
    last_sequence = -1

    try:
        stream.start()
        while True:
            packet = stream.read_latest(after_sequence=last_sequence, timeout=1.0)
            if packet is None:
                continue
            last_sequence = packet.sequence
            now = time.monotonic()
            if now - fps_started >= 1.0:
                fps = frame_count / max(0.001, now - fps_started)
                frame_count = 0
                fps_started = now
            frame_count += 1

            preview = packet.image.copy()
            cv2.putText(
                preview,
                f"FPS: {fps:.1f}  Frame: {packet.sequence}  "
                f"Age: {(now - packet.captured_at) * 1000:.0f}ms  "
                f"Drop: {stream.stats.dropped_frames}",
                (12, 28),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (0, 255, 0),
                2,
                cv2.LINE_AA,
            )
            cv2.imshow(window_name, preview)

            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27):
                break
    finally:
        stream.stop()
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
