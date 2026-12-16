"""Loopback MJPEG preview server with asynchronous frame encoding."""

from __future__ import annotations

from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import threading
from urllib.parse import urlsplit

import cv2
import numpy as np


class _LatestJpegFrame:
    def __init__(self, quality: int = 80) -> None:
        self._quality = quality
        self._condition = threading.Condition()
        self._frame: np.ndarray | None = None
        self._frame_sequence = 0
        self._jpeg: bytes | None = None
        self._jpeg_sequence = 0
        self._closed = False
        self._encoder = threading.Thread(
            target=self._encode_loop, name="peekaboo-web-preview-encoder", daemon=True
        )
        self._encoder.start()

    def publish(self, frame: np.ndarray) -> None:
        with self._condition:
            if self._closed:
                return
            self._frame = frame
            self._frame_sequence += 1
            self._condition.notify_all()

    def wait_for_frame(
        self, after_sequence: int, timeout: float = 1.0
    ) -> tuple[int, bytes] | None:
        with self._condition:
            self._condition.wait_for(
                lambda: self._closed or self._jpeg_sequence > after_sequence,
                timeout=timeout,
            )
            if self._jpeg_sequence > after_sequence and self._jpeg is not None:
                return self._jpeg_sequence, self._jpeg
            return None

    @property
    def closed(self) -> bool:
        with self._condition:
            return self._closed

    def close(self) -> None:
        with self._condition:
            self._closed = True
            self._condition.notify_all()
        self._encoder.join(timeout=2.0)
        if self._encoder.is_alive():
            print("preview_error=JPEG encoder did not stop before timeout", flush=True)

    def _encode_loop(self) -> None:
        encoded_sequence = 0
        while True:
            with self._condition:
                self._condition.wait_for(
                    lambda: self._closed or self._frame_sequence > encoded_sequence
                )
                if self._closed:
                    return
                frame = self._frame
                sequence = self._frame_sequence
                encoded_sequence = sequence
            if frame is None:
                continue
            try:
                success, encoded = cv2.imencode(
                    ".jpg",
                    frame,
                    [cv2.IMWRITE_JPEG_QUALITY, self._quality],
                )
            except cv2.error as error:
                print(f"preview_error=JPEG encoding failed: {error}", flush=True)
                continue
            if not success:
                print("preview_error=JPEG encoding failed", flush=True)
                continue
            with self._condition:
                if not self._closed and sequence == self._frame_sequence:
                    self._jpeg = encoded.tobytes()
                    self._jpeg_sequence = sequence
                    self._condition.notify_all()


class _PreviewHTTPServer(ThreadingHTTPServer):
    allow_reuse_address = True
    daemon_threads = True

    def __init__(
        self, address: tuple[str, int], frames: _LatestJpegFrame
    ) -> None:
        self.frames = frames
        super().__init__(address, _PreviewRequestHandler)


class _PreviewRequestHandler(BaseHTTPRequestHandler):
    server: _PreviewHTTPServer

    def do_GET(self) -> None:
        if urlsplit(self.path).path != "/preview.mjpg":
            self.send_error(404)
            return
        self.send_response(200)
        self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
        self.send_header("Cache-Control", "no-store")
        self.send_header("Connection", "close")
        self.end_headers()
        self.wfile.flush()

        sequence = 0
        try:
            while not self.server.frames.closed:
                item = self.server.frames.wait_for_frame(sequence)
                if item is None:
                    continue
                sequence, jpeg = item
                self.wfile.write(
                    b"--frame\r\n"
                    b"Content-Type: image/jpeg\r\n"
                    + f"Content-Length: {len(jpeg)}\r\n\r\n".encode("ascii")
                    + jpeg
                    + b"\r\n"
                )
                self.wfile.flush()
        except OSError:
            return

    def log_message(self, format: str, *args: object) -> None:
        return


class WebPreview:
    """Publish the latest annotated frame as a loopback-only MJPEG stream."""

    def __init__(self, quality: int = 80) -> None:
        self._frames = _LatestJpegFrame(quality=quality)
        self._server = _PreviewHTTPServer(("127.0.0.1", 0), self._frames)
        self._thread = threading.Thread(
            target=self._server.serve_forever,
            name="peekaboo-web-preview-server",
            daemon=True,
        )
        self._thread.start()

    @property
    def url(self) -> str:
        return f"http://127.0.0.1:{self._server.server_port}/preview.mjpg"

    def publish(self, frame: np.ndarray) -> None:
        self._frames.publish(frame)

    def close(self) -> None:
        self._frames.close()
        self._server.shutdown()
        self._server.server_close()
        self._thread.join(timeout=2.0)
        if self._thread.is_alive():
            print("preview_error=HTTP server did not stop before timeout", flush=True)
