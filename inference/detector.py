"""
inference/detector.py

Person detection module for the Virtual Try-On CV pipeline.
Uses YOLOv8n (nano) to find the person in each frame and return
a tight bounding box for PyMAF-X to crop and process.

Key design decisions:
- Runs YOLOv8n only every 3rd frame (detection interval)
- Interpolates/holds bbox on skipped frames — saves ~6ms per second
- Returns padded bbox — PyMAF-X needs breathing room around the person
- Confidence threshold tunable in config.py
"""

import cv2
import time
import logging
import numpy as np
from pathlib import Path
import sys

# Robust root path — works regardless of where file is run from
ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(ROOT))

from config import (
    CAMERA_WIDTH,
    CAMERA_HEIGHT,
    QUEUE_MAXSIZE,
    YOLO_MODEL_PATH,
    YOLO_CONFIDENCE,
    YOLO_DETECTION_INTERVAL,
    YOLO_INFER_WIDTH,
    YOLO_INFER_HEIGHT,
    YOLO_PADDING_RATIO,
)
from ultralytics import YOLO

logger = logging.getLogger(__name__)


class PersonDetector:
    """
    Detects a single person in a frame and returns a padded bounding box.

    In a showroom mirror setup there is always exactly one person
    standing roughly in the center. This class is optimized for that
    controlled environment — it picks the most centered detection
    rather than the highest confidence one.

    Usage:
        detector = PersonDetector()
        detector.load()

        bbox = detector.detect(frame_packet)
        # bbox = (x1, y1, x2, y2) in pixel coords, or None if no person found
    """

    def __init__(
        self,
        model_path: str = YOLO_MODEL_PATH,
        confidence_threshold: float = YOLO_CONFIDENCE,
        detection_interval: int = YOLO_DETECTION_INTERVAL,
        padding_ratio: float = YOLO_PADDING_RATIO,
        target_class_id: int = 0,       # COCO class 0 = person
    ):
        """
        Args:
            model_path:             Path to YOLOv8n weights. Defaults to config.YOLO_MODEL_PATH.
            confidence_threshold:   Minimum confidence. Defaults to config.YOLO_CONFIDENCE.
            detection_interval:     Run YOLO every N frames. Defaults to config.YOLO_DETECTION_INTERVAL.
            padding_ratio:          Bbox padding ratio. Defaults to config.YOLO_PADDING_RATIO.
            target_class_id:        COCO class ID for person = 0.
        """
        self.model_path = model_path
        self.confidence_threshold = confidence_threshold
        self.detection_interval = detection_interval
        self.padding_ratio = padding_ratio
        self.target_class_id = target_class_id

        self._model = None
        self._last_bbox = None          # last valid bbox, held between detections
        self._frame_counter = 0         # counts frames to know when to re-detect
        self._last_detection_time = None

        # Stats
        self._detection_count = 0
        self._miss_count = 0            # frames where no person was found

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def load(self):
        """Load YOLOv8n model onto GPU. Call once before the inference loop."""
        logger.info(f"[Detector] Loading YOLOv8n from {self.model_path}...")
        t0 = time.perf_counter()

        self._model = YOLO(self.model_path)

        # Move to GPU if available
        import torch
        self._device = 0 if torch.cuda.is_available() else "cpu"
        self._device_label = "CUDA" if torch.cuda.is_available() else "CPU"
        self._model.to("cuda" if torch.cuda.is_available() else "cpu")
        logger.info(f"[Detector] Running on {self._device_label}")

        # Warmup — run 3 dummy frames so GPU JIT compiles before live inference
        # Use the same inference size (360x480) that _run_yolo will use
        logger.info("[Detector] Warming up model (3 dummy frames)...")
        dummy = np.zeros((360, 480, 3), dtype=np.uint8)
        for _ in range(3):
            self._model(dummy, verbose=False, device=self._device)  # self._device is now 0 (int) or "cpu"

        elapsed = (time.perf_counter() - t0) * 1000
        logger.info(f"[Detector] Ready — loaded in {elapsed:.0f}ms")

    def detect(self, frame_packet: dict) -> dict:
        """
        Run person detection on a frame packet from the capture queue.

        On detection frames: runs YOLOv8n, picks best person, computes bbox.
        On skipped frames: returns last known bbox immediately (0ms cost).

        Args:
            frame_packet:   Dict from WebcamCapture with keys:
                            frame, timestamp_ms, frame_id, source, depth, mock_z

        Returns:
            Detection result dict:
            {
                "bbox":         (x1, y1, x2, y2) padded pixel coords, or None,
                "bbox_raw":     (x1, y1, x2, y2) unpadded, or None,
                "confidence":   float 0-1, or None,
                "is_fresh":     True if YOLO ran this frame, False if held,
                "latency_ms":   time taken for this call,
                "frame_id":     from input packet,
                "timestamp_ms": from input packet,
            }
        """
        if self._model is None:
            raise RuntimeError("[Detector] Model not loaded. Call detector.load() first.")

        t0 = time.perf_counter()
        frame = frame_packet["frame"]   # RGB uint8 np.ndarray
        frame_id = frame_packet["frame_id"]
        h, w = frame.shape[:2]

        self._frame_counter += 1
        should_detect = (self._frame_counter % self.detection_interval == 0)

        if should_detect:
            bbox_raw, confidence = self._run_yolo(frame, w, h)

            if bbox_raw is not None:
                bbox_padded = self._add_padding(bbox_raw, w, h)
                self._last_bbox = {
                    "bbox": bbox_padded,
                    "bbox_raw": bbox_raw,
                    "confidence": confidence,
                }
                self._detection_count += 1
                self._last_detection_time = time.perf_counter()
            else:
                # No person found — keep last known bbox for up to 10 frames
                # After that, clear it (person has left frame)
                if self._last_bbox is not None:
                    frames_since = self._frame_counter
                    if self._last_detection_time and (time.perf_counter() - self._last_detection_time) > (10 / 30):
                        logger.warning("[Detector] Person lost for >10 frames — clearing bbox.")
                        self._last_bbox = None
                self._miss_count += 1

        latency_ms = (time.perf_counter() - t0) * 1000

        # Build result
        if self._last_bbox is not None:
            result = {
                "bbox":         self._last_bbox["bbox"],
                "bbox_raw":     self._last_bbox["bbox_raw"],
                "confidence":   self._last_bbox["confidence"],
                "is_fresh":     should_detect,
                "latency_ms":   latency_ms,
                "frame_id":     frame_id,
                "timestamp_ms": frame_packet["timestamp_ms"],
                "frame":        frame,          # pass frame forward to PyMAF-X
                "depth":        frame_packet["depth"],
                "mock_z":       frame_packet["mock_z"],
            }
        else:
            result = {
                "bbox":         None,
                "bbox_raw":     None,
                "confidence":   None,
                "is_fresh":     should_detect,
                "latency_ms":   latency_ms,
                "frame_id":     frame_id,
                "timestamp_ms": frame_packet["timestamp_ms"],
                "frame":        frame,
                "depth":        frame_packet["depth"],
                "mock_z":       frame_packet["mock_z"],
            }

        # Warn if detection took too long
        if should_detect and latency_ms > 30:
            logger.warning(f"[Detector] Slow detection: {latency_ms:.1f}ms (budget: 3ms)")

        return result

    def stats(self) -> dict:
        total = self._detection_count + self._miss_count
        return {
            "detections":       self._detection_count,
            "misses":           self._miss_count,
            "miss_rate_pct":    (self._miss_count / total * 100) if total > 0 else 0,
        }

    # ------------------------------------------------------------------
    # Internal
    # ------------------------------------------------------------------

    def _run_yolo(self, frame_rgb: np.ndarray, frame_w: int, frame_h: int):
        """
        Run YOLOv8n on a frame and return the best person bbox.

        'Best' in a showroom context = most centered person in the frame,
        not highest confidence. This handles the case where a salesperson
        walks through the background — we always want the person at center.

        Returns:
            (x1, y1, x2, y2) raw pixel coords, confidence float
            OR (None, None) if no person detected
        """
        # Resize down for faster YOLO inference — uses config.YOLO_INFER_WIDTH/HEIGHT
        # Scales bbox coordinates back to original resolution after detection
        infer_w, infer_h = YOLO_INFER_WIDTH, YOLO_INFER_HEIGHT
        scale_x = frame_w / infer_w
        scale_y = frame_h / infer_h
        frame_small = cv2.resize(frame_rgb, (infer_w, infer_h))

        results = self._model(
            frame_small,
            verbose=False,
            device=self._device,            # integer 0 for GPU, "cpu" for CPU
            conf=self.confidence_threshold,
            classes=[self.target_class_id],     # only detect persons, skip everything else
        )

        if not results or len(results[0].boxes) == 0:
            return None, None

        boxes = results[0].boxes
        frame_cx = frame_w / 2
        frame_cy = frame_h / 2

        best_box = None
        best_distance = float("inf")
        best_conf = 0.0

        for box in boxes:
            x1, y1, x2, y2 = box.xyxy[0].cpu().numpy().astype(int)

            # Scale coordinates back to original frame resolution
            x1 = int(x1 * scale_x)
            y1 = int(y1 * scale_y)
            x2 = int(x2 * scale_x)
            y2 = int(y2 * scale_y)

            conf = float(box.conf[0].cpu().numpy())

            # Center of this detection
            cx = (x1 + x2) / 2
            cy = (y1 + y2) / 2

            # Distance from frame center
            dist = np.sqrt((cx - frame_cx) ** 2 + (cy - frame_cy) ** 2)

            if dist < best_distance:
                best_distance = dist
                best_box = (x1, y1, x2, y2)
                best_conf = conf

        return best_box, best_conf

    def _add_padding(self, bbox: tuple, frame_w: int, frame_h: int) -> tuple:
        """
        Expand bbox by padding_ratio on all sides.
        Clamps to frame boundaries so we never go out of bounds.

        PyMAF-X needs context around the body — without padding,
        cropped arms and feet hurt pose estimation accuracy.
        """
        x1, y1, x2, y2 = bbox
        bw = x2 - x1
        bh = y2 - y1

        pad_x = int(bw * self.padding_ratio)
        pad_y = int(bh * self.padding_ratio)

        x1_pad = max(0, x1 - pad_x)
        y1_pad = max(0, y1 - pad_y)
        x2_pad = min(frame_w, x2 + pad_x)
        y2_pad = min(frame_h, y2 + pad_y)

        return (x1_pad, y1_pad, x2_pad, y2_pad)


# ------------------------------------------------------------------
# Standalone test — run directly to verify YOLO is working
# python inference/detector.py
# ------------------------------------------------------------------

if __name__ == "__main__":
    import queue
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(message)s"
    )

    print("=" * 50)
    print("PersonDetector — standalone test")
    print("Press Q to quit")
    print("=" * 50)

    # Robust path fix — works regardless of where you run the file from
    import sys
    from pathlib import Path
    ROOT = Path(__file__).resolve().parents[1]
    sys.path.append(str(ROOT))

    from capture.webcam import WebcamCapture

    frame_queue = queue.Queue(maxsize=QUEUE_MAXSIZE)
    cam = WebcamCapture(frame_queue)        # all defaults from config
    detector = PersonDetector()             # all defaults from config

    try:
        cam.start()
        detector.load()

        while True:
            try:
                packet = frame_queue.get(timeout=1.0)
                result = detector.detect(packet)

                # Draw on frame for visualization
                display = cv2.cvtColor(result["frame"], cv2.COLOR_RGB2BGR)

                if result["bbox"] is not None:
                    x1, y1, x2, y2 = result["bbox"]
                    rx1, ry1, rx2, ry2 = result["bbox_raw"]

                    # Draw padded bbox in green
                    cv2.rectangle(display, (x1, y1), (x2, y2), (0, 255, 0), 2)
                    # Draw raw bbox in cyan
                    cv2.rectangle(display, (rx1, ry1), (rx2, ry2), (255, 255, 0), 1)

                    cv2.putText(
                        display,
                        f"Person: {result['confidence']:.2f} | "
                        f"{'FRESH' if result['is_fresh'] else 'HELD'} | "
                        f"{result['latency_ms']:.1f}ms",
                        (x1, y1 - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2
                    )
                else:
                    cv2.putText(
                        display, "No person detected",
                        (20, 40), cv2.FONT_HERSHEY_SIMPLEX,
                        0.8, (0, 0, 255), 2
                    )

                # Stats overlay
                s = detector.stats()
                cv2.putText(
                    display,
                    f"Detections: {s['detections']} | Misses: {s['misses']} | Miss rate: {s['miss_rate_pct']:.1f}%",
                    (10, display.shape[0] - 15),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (200, 200, 200), 1
                )

                cv2.imshow("PersonDetector Test", display)

                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break

            except queue.Empty:
                logger.warning("No frames in queue...")

    finally:
        cam.stop()
        cv2.destroyAllWindows()
        print("\nFinal detector stats:", detector.stats())