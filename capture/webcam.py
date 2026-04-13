"""
capture/webcam.py

Webcam capture thread for the Virtual Try-On CV pipeline.
Captures frames from a USB webcam and puts them into a shared queue
for the inference thread to consume.

Designed to be swapped out with realsense.py later — same interface,
same queue format, zero changes needed in main.py.
"""

import cv2
import time
import queue
import threading
import logging
import numpy as np
import sys
from pathlib import Path

# Robust root path — works regardless of where file is run from
ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(ROOT))

from config import (
    CAMERA_INDEX,
    CAMERA_WIDTH,
    CAMERA_HEIGHT,
    CAMERA_FPS,
    QUEUE_MAXSIZE,
)

logger = logging.getLogger(__name__)


class WebcamCapture:
    """
    Captures frames from a USB webcam in a dedicated thread.

    Puts frames into a queue of maxsize=2 — if the inference thread
    falls behind, oldest frames are dropped and newest are kept.
    This ensures the mirror always shows the freshest pose, never a stale one.

    Usage:
        frame_queue = queue.Queue(maxsize=2)
        cam = WebcamCapture(frame_queue)
        cam.start()
        ...
        cam.stop()
    """

    def __init__(
        self,
        frame_queue: queue.Queue,
        camera_index: int = CAMERA_INDEX,
        width: int = CAMERA_WIDTH,
        height: int = CAMERA_HEIGHT,
        fps: int = CAMERA_FPS,
    ):
        """
        Args:
            frame_queue:    Shared queue between capture and inference threads.
            camera_index:   OpenCV camera index. Defaults to config.CAMERA_INDEX.
            width:          Capture width in pixels. Defaults to config.CAMERA_WIDTH.
            height:         Capture height in pixels. Defaults to config.CAMERA_HEIGHT.
            fps:            Target frames per second. Defaults to config.CAMERA_FPS.
        """
        self.frame_queue = frame_queue
        self.camera_index = camera_index
        self.width = width
        self.height = height
        self.fps = fps

        self._cap = None
        self._thread = None
        self._stop_event = threading.Event()

        # Stats for monitoring
        self._frame_count = 0
        self._drop_count = 0
        self._start_time = None

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def start(self):
        """Initialize camera and start capture thread."""
        self._init_camera()
        self._stop_event.clear()
        self._start_time = time.perf_counter()

        self._thread = threading.Thread(
            target=self._capture_loop,
            name="WebcamCaptureThread",
            daemon=True  # dies automatically when main program exits
        )
        self._thread.start()
        logger.info(f"[Capture] Started — {self.width}x{self.height} @ {self.fps}fps")

    def stop(self):
        """Signal thread to stop and release camera."""
        self._stop_event.set()
        if self._thread is not None:
            self._thread.join(timeout=2.0)
        if self._cap is not None:
            self._cap.release()
        logger.info(
            f"[Capture] Stopped — "
            f"{self._frame_count} frames captured, "
            f"{self._drop_count} dropped "
            f"({self._drop_rate():.1f}% drop rate)"
        )

    def is_running(self) -> bool:
        return self._thread is not None and self._thread.is_alive()

    def stats(self) -> dict:
        """Return current capture stats — useful for latency profiling."""
        elapsed = time.perf_counter() - self._start_time if self._start_time else 0
        return {
            "frames_captured": self._frame_count,
            "frames_dropped": self._drop_count,
            "drop_rate_pct": self._drop_rate(),
            "actual_fps": self._frame_count / elapsed if elapsed > 0 else 0,
        }

    # ------------------------------------------------------------------
    # Internal
    # ------------------------------------------------------------------

    def _init_camera(self):
        """Open camera and apply settings."""
        self._cap = cv2.VideoCapture(self.camera_index)

        if not self._cap.isOpened():
            raise RuntimeError(
                f"[Capture] Could not open camera at index {self.camera_index}. "
                f"Check USB connection or try a different index (0, 1, 2...)."
            )

        # Set resolution and FPS
        self._cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.width)
        self._cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.height)
        self._cap.set(cv2.CAP_PROP_FPS, self.fps)

        # CRITICAL: set buffer to 1 — prevents OpenCV from serving stale frames.
        # Without this, OpenCV internally buffers 3-5 frames, introducing
        # up to 150ms of hidden latency before you even see a frame.
        self._cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

        # Verify actual resolution (webcam may not support requested size)
        actual_w = int(self._cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        actual_h = int(self._cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        actual_fps = self._cap.get(cv2.CAP_PROP_FPS)

        if actual_w != self.width or actual_h != self.height:
            logger.warning(
                f"[Capture] Requested {self.width}x{self.height} "
                f"but camera gave {actual_w}x{actual_h}. "
                f"Frames will be resized."
            )

        logger.info(
            f"[Capture] Camera opened — "
            f"{actual_w}x{actual_h} @ {actual_fps}fps "
            f"(index={self.camera_index})"
        )

        # Warm up — discard first 5 frames (auto-exposure settling)
        logger.info("[Capture] Warming up camera (5 frames)...")
        for _ in range(5):
            self._cap.read()

    def _capture_loop(self):
        """
        Main capture loop — runs in its own thread.

        Reads frames as fast as the camera allows, timestamps them,
        and puts them into the shared queue. If the queue is full
        (inference thread is slow), drops the oldest frame and inserts
        the newest one — always keeping the pipeline fresh.
        """
        while not self._stop_event.is_set():
            t0 = time.perf_counter()

            ret, frame = self._cap.read()

            if not ret or frame is None:
                logger.warning("[Capture] Failed to read frame — skipping.")
                time.sleep(0.01)
                continue

            # Resize if camera didn't give us what we asked for
            if frame.shape[1] != self.width or frame.shape[0] != self.height:
                frame = cv2.resize(frame, (self.width, self.height))

            # Convert BGR (OpenCV default) to RGB (PyMAF-X expects RGB)
            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

            # Build frame packet — this is the object the inference thread receives
            frame_packet = {
                "frame": frame_rgb,             # np.ndarray, RGB, uint8
                "timestamp_ms": time.perf_counter() * 1000,  # wall time in ms
                "frame_id": self._frame_count,
                "source": "webcam",             # inference thread can check this
                "depth": None,                  # placeholder — filled by RealSense later
                "mock_z": 2.0,                  # meters — remove when real depth available
            }

            # Drop-oldest strategy: never let the queue grow unbounded
            if self.frame_queue.full():
                try:
                    self.frame_queue.get_nowait()   # discard oldest
                    self._drop_count += 1
                except queue.Empty:
                    pass

            try:
                self.frame_queue.put_nowait(frame_packet)
            except queue.Full:
                self._drop_count += 1  # race condition fallback

            self._frame_count += 1

            # Log stats every 300 frames (~10 seconds at 30fps)
            if self._frame_count % 300 == 0:
                s = self.stats()
                logger.info(
                    f"[Capture] {s['frames_captured']} frames | "
                    f"{s['actual_fps']:.1f} fps | "
                    f"{s['drop_rate_pct']:.1f}% drop rate"
                )

            # Latency measurement — log if a single frame took >33ms
            elapsed_ms = (time.perf_counter() - t0) * 1000
            if elapsed_ms > 33:
                logger.warning(f"[Capture] Slow frame read: {elapsed_ms:.1f}ms")

    def _drop_rate(self) -> float:
        total = self._frame_count + self._drop_count
        return (self._drop_count / total * 100) if total > 0 else 0.0


# ------------------------------------------------------------------
# Standalone test — run this file directly to verify your webcam works
# python capture/webcam.py
# ------------------------------------------------------------------

if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(message)s"
    )

    print("=" * 50)
    print("WebcamCapture — standalone test")
    print("Press Q to quit")
    print("=" * 50)

    test_queue = queue.Queue(maxsize=QUEUE_MAXSIZE)
    cam = WebcamCapture(test_queue)  # all defaults now come from config

    try:
        cam.start()

        while True:
            try:
                packet = test_queue.get(timeout=1.0)
                frame = packet["frame"]

                # Convert back to BGR for display
                display = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)

                # Overlay stats
                stats = cam.stats()
                cv2.putText(
                    display,
                    f"FPS: {stats['actual_fps']:.1f} | "
                    f"Frames: {stats['frames_captured']} | "
                    f"Drops: {stats['frames_dropped']}",
                    (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    (0, 255, 0),
                    2
                )
                cv2.putText(
                    display,
                    f"Frame ID: {packet['frame_id']} | "
                    f"Mock Z: {packet['mock_z']}m",
                    (10, 60),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    (0, 200, 255),
                    2
                )

                cv2.imshow("WebcamCapture Test", display)

                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break

            except queue.Empty:
                logger.warning("Queue empty — waiting for frames...")

    except RuntimeError as e:
        print(f"\nERROR: {e}")
        print("Troubleshooting:")
        print("  1. Check webcam is connected")
        print("  2. Try camera_index=1 or 2 if you have multiple cameras")
        print("  3. Make sure no other app is using the camera")

    finally:
        cam.stop()
        cv2.destroyAllWindows()
        print("\nFinal stats:", cam.stats())