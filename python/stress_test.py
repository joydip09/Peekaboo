"""Run a bounded synthetic frame stress test against the CPU vision pipeline."""

from __future__ import annotations

import argparse
import gc
import resource
import sys
import time
import tracemalloc

import numpy as np

if __package__:
    from .detection_pipeline import Detection, DetectionPipeline, Mode
else:
    from detection_pipeline import Detection, DetectionPipeline, Mode


class _SyntheticFaceDetector:
    backend = "synthetic"

    def detect(self, _frame: np.ndarray) -> list[Detection]:
        return [
            Detection("face", 0.9, (40, 35, 60, 60)),
            Detection("face", 0.88, (210, 35, 60, 60)),
        ]


def run(frames: int) -> None:
    pipeline = DetectionPipeline(
        face_detector=_SyntheticFaceDetector(),
        smoking_model=None,
        face_detection_interval=1,
        smoking_detection_interval=1,
    )
    image = np.zeros((240, 320, 3), dtype=np.uint8)
    tracemalloc.start()
    started = time.perf_counter()
    midpoint_heap = 0
    for index in range(frames):
        detections = pipeline.track(image, Mode.SMOKING)
        if index + 1 == frames // 2:
            gc.collect()
            midpoint_heap = tracemalloc.get_traced_memory()[0]
    elapsed = time.perf_counter() - started
    gc.collect()
    current_heap, peak_heap = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    face_ids = {item.track_id for item in detections if item.label == "face"}
    if face_ids != {1, 2}:
        raise RuntimeError(f"Synthetic face tracks changed unexpectedly: {face_ids}")
    if len(pipeline.face_tracker._tracks) != 2:
        raise RuntimeError("Face tracker state grew during the stress run")
    if pipeline.smoking_detector is None or len(pipeline.smoking_detector.state._states) != 2:
        raise RuntimeError("Smoking state storage grew or disappeared during the stress run")

    rss_peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    rss_peak_mb = rss_peak / (1024 * 1024 if sys.platform == "darwin" else 1024)
    print(
        f"frames={frames} elapsed_s={elapsed:.3f} "
        f"processing_fps={frames / elapsed:.2f} "
        f"heap_mid_mb={midpoint_heap / 1024**2:.2f} "
        f"heap_current_mb={current_heap / 1024**2:.2f} "
        f"heap_peak_mb={peak_heap / 1024**2:.2f} "
        f"rss_peak_mb={rss_peak_mb:.2f} face_tracks={len(face_ids)}"
    )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--frames", type=int, default=10_000)
    args = parser.parse_args()
    if args.frames < 2:
        parser.error("--frames must be at least 2")
    run(args.frames)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
