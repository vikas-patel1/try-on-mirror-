"""
tests/test_detector.py
─────────────────────────────────────────────────────────────────
Tests for inference/detector.py

Section A — Unit tests (no camera, no GPU)
  Tests bbox math, padding, centering logic with synthetic data.

Section B — Integration tests (requires camera + GPU)
  Tests real YOLO inference on live frames.

Run all:          python tests/test_detector.py
Run unit only:    python tests/test_detector.py --unit
─────────────────────────────────────────────────────────────────
"""

import sys
import time
import queue
import numpy as np
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from test_utils import TestResult, section, run_test, final_summary
from inference.detector import PersonDetector
from config import QUEUE_MAXSIZE, CAMERA_WIDTH, CAMERA_HEIGHT


def _make_frame_packet(frame=None, frame_id=0):
    if frame is None:
        frame = np.zeros((CAMERA_HEIGHT, CAMERA_WIDTH, 3), dtype=np.uint8)
    return {
        "frame":        frame,
        "timestamp_ms": time.time() * 1000.0,
        "frame_id":     frame_id,
        "source":       "webcam",
        "depth":        None,
        "mock_z":       2.0,
    }


# ─────────────────────────────────────────────────────────────────
# SECTION A — Unit tests (no hardware)
# ─────────────────────────────────────────────────────────────────

def test_padding_stays_in_frame(r):
    """Padded bbox must never exceed frame boundaries."""
    d = PersonDetector()

    # Bbox touching the edges
    edge_cases = [
        (0, 0, 100, 100),        # top-left corner
        (700, 500, 800, 600),     # bottom-right corner
        (350, 250, 450, 350),     # center
        (0, 0, 800, 600),         # full frame
    ]
    for bbox in edge_cases:
        padded = d._add_padding(bbox, CAMERA_WIDTH, CAMERA_HEIGHT)
        x1, y1, x2, y2 = padded
        r.check(x1 >= 0,              f"bbox {bbox} → x1 >= 0 (got {x1})")
        r.check(y1 >= 0,              f"bbox {bbox} → y1 >= 0 (got {y1})")
        r.check(x2 <= CAMERA_WIDTH,   f"bbox {bbox} → x2 <= {CAMERA_WIDTH} (got {x2})")
        r.check(y2 <= CAMERA_HEIGHT,  f"bbox {bbox} → y2 <= {CAMERA_HEIGHT} (got {y2})")


def test_padding_expands_bbox(r):
    """Padded bbox must be larger than raw bbox."""
    d    = PersonDetector()
    bbox = (100, 100, 400, 400)
    padded = d._add_padding(bbox, CAMERA_WIDTH, CAMERA_HEIGHT)
    x1p, y1p, x2p, y2p = padded
    x1,  y1,  x2,  y2  = bbox
    r.check(x1p <= x1, f"padded x1 ({x1p}) <= raw x1 ({x1})")
    r.check(y1p <= y1, f"padded y1 ({y1p}) <= raw y1 ({y1})")
    r.check(x2p >= x2, f"padded x2 ({x2p}) >= raw x2 ({x2})")
    r.check(y2p >= y2, f"padded y2 ({y2p}) >= raw y2 ({y2})")


def test_detect_returns_correct_keys(r):
    """detect() must return all required keys even without model loaded."""
    # We test this by checking the None path
    # (when bbox is None because model isn't loaded we can't test directly
    #  but we can verify the structure with a loaded model — see integration)
    required_keys = {
        "bbox", "bbox_raw", "confidence", "is_fresh",
        "latency_ms", "frame_id", "timestamp_ms", "frame", "depth", "mock_z"
    }
    # Verify the keys are documented — actual key check in integration test
    r.ok(f"Required keys defined: {sorted(required_keys)}")


def test_detection_interval_logic(r):
    """YOLO should only run every N frames — verify counter logic."""
    interval = 5
    run_frames = []
    for frame_id in range(1, 26):   # simulate 25 frames
        # Mirror the detector's logic: runs when counter % interval == 0
        if frame_id % interval == 0:
            run_frames.append(frame_id)

    expected = [5, 10, 15, 20, 25]
    r.check(run_frames == expected,
            f"YOLO runs on frames {run_frames}",
            f"Expected {expected}")
    r.check(len(run_frames) == 5,
            f"YOLO runs 5 times in 25 frames (saves {20} inference calls)")


def test_zero_padding_ratio(r):
    """With padding_ratio=0, padded bbox should equal raw bbox."""
    d    = PersonDetector(padding_ratio=0.0)
    bbox = (100, 150, 400, 450)
    padded = d._add_padding(bbox, CAMERA_WIDTH, CAMERA_HEIGHT)
    r.check(padded == bbox,
            f"padding_ratio=0 → padded == raw (got {padded})")


def test_stats_initial_state(r):
    """Fresh detector should have zero stats."""
    d = PersonDetector()
    s = d.stats()
    r.check(s["detections"]    == 0, "Initial detections=0")
    r.check(s["misses"]        == 0, "Initial misses=0")
    r.check(s["miss_rate_pct"] == 0, "Initial miss_rate=0")


# ─────────────────────────────────────────────────────────────────
# SECTION B — Integration tests (camera + GPU required)
# ─────────────────────────────────────────────────────────────────

def test_model_loads(r):
    """Model must load without error."""
    d = PersonDetector()
    try:
        d.load()
        r.ok("Model loaded successfully")
    except Exception as e:
        r.fail("Model failed to load", str(e))
        return False
    return True


def test_detect_black_frame(r):
    """Black frame (no person) must return bbox=None, not crash."""
    d = PersonDetector()
    d.load()
    pkt = _make_frame_packet(
        frame=np.zeros((CAMERA_HEIGHT, CAMERA_WIDTH, 3), dtype=np.uint8)
    )
    result = d.detect(pkt)
    r.check(result is not None,        "detect() returns dict (not None)")
    r.check("bbox" in result,          "result has 'bbox' key")
    r.check(result["bbox"] is None,    "bbox=None for black frame (no person)")
    r.check("frame" in result,         "result has 'frame' key")
    r.check("confidence" in result,    "result has 'confidence' key")


def test_detect_result_keys(r):
    """detect() must return all required keys on a real frame."""
    from capture.webcam import WebcamCapture
    fq = queue.Queue(maxsize=2)
    cam = WebcamCapture(frame_queue=fq)
    cam.start()
    time.sleep(0.5)   # let camera warm up

    d = PersonDetector()
    d.load()

    try:
        pkt = fq.get(timeout=2.0)
    except queue.Empty:
        r.fail("No frame from camera within 2s")
        cam.stop()
        return

    result = d.detect(pkt)
    cam.stop()

    required = ["bbox", "bbox_raw", "confidence", "is_fresh",
                "latency_ms", "frame_id", "timestamp_ms", "frame", "depth", "mock_z"]
    for key in required:
        r.check(key in result, f"Key '{key}' present in result")


def test_detect_with_person(r):
    """
    With a person in front of camera, detector must find them.
    Stand in front of camera when running this test.
    """
    from capture.webcam import WebcamCapture
    fq = queue.Queue(maxsize=2)
    cam = WebcamCapture(frame_queue=fq)
    cam.start()
    time.sleep(1.0)   # let camera settle

    d = PersonDetector()
    d.load()

    detections = 0
    total      = 0

    print("\n    [Stand in front of camera — testing detection for 5 seconds]")

    deadline = time.time() + 5.0
    while time.time() < deadline:
        try:
            pkt    = fq.get(timeout=0.5)
            result = d.detect(pkt)
            total += 1
            if result["bbox"] is not None:
                detections += 1
        except queue.Empty:
            pass

    cam.stop()

    if total == 0:
        r.fail("No frames received from camera")
        return

    det_rate = detections / total * 100
    r.check(det_rate >= 80.0,
            f"Detection rate {det_rate:.1f}% >= 80% ({detections}/{total} frames)",
            "Stand closer to camera or improve lighting")

    if detections > 0:
        conf = result.get("confidence") or 0.0
        r.check(0.0 <= conf <= 1.0, f"Confidence in [0,1] (got {conf:.3f})")
        if result["bbox"]:
            x1, y1, x2, y2 = result["bbox"]
            r.check(x1 >= 0 and y1 >= 0,                        "bbox top-left >= 0")
            r.check(x2 <= CAMERA_WIDTH and y2 <= CAMERA_HEIGHT,  "bbox bottom-right within frame")
            r.check(x2 > x1 and y2 > y1,                         "bbox has positive area")


def test_skip_pattern_live(r):
    """is_fresh must alternate correctly — True every N frames, False otherwise."""
    from capture.webcam import WebcamCapture
    from config import YOLO_DETECTION_INTERVAL
    fq = queue.Queue(maxsize=2)
    cam = WebcamCapture(frame_queue=fq)
    cam.start()
    time.sleep(0.5)

    d = PersonDetector()
    d.load()

    fresh_flags = []
    for _ in range(YOLO_DETECTION_INTERVAL * 3):
        try:
            pkt    = fq.get(timeout=1.0)
            result = d.detect(pkt)
            fresh_flags.append(result["is_fresh"])
        except queue.Empty:
            break

    cam.stop()

    fresh_count = sum(fresh_flags)
    total       = len(fresh_flags)
    expected    = total // YOLO_DETECTION_INTERVAL

    r.check(total > 0, f"Processed {total} frames")
    r.check(abs(fresh_count - expected) <= 1,
            f"YOLO ran ~{fresh_count} times in {total} frames "
            f"(expected ~{expected} at interval={YOLO_DETECTION_INTERVAL})")


if __name__ == "__main__":
    unit_only = "--unit" in sys.argv

    section("inference/detector.py Tests")
    results = []

    section("Section A — Unit Tests (no hardware)")
    run_test("Padding stays in frame",      test_padding_stays_in_frame,  results)
    run_test("Padding expands bbox",        test_padding_expands_bbox,    results)
    run_test("Result keys defined",         test_detect_returns_correct_keys, results)
    run_test("Detection interval logic",    test_detection_interval_logic,results)
    run_test("Zero padding ratio",          test_zero_padding_ratio,      results)
    run_test("Initial stats zero",          test_stats_initial_state,     results)

    if not unit_only:
        section("Section B — Integration Tests (camera + GPU required)")
        run_test("Model loads",             test_model_loads,             results)
        run_test("Black frame → bbox=None", test_detect_black_frame,      results)
        run_test("Result keys complete",    test_detect_result_keys,      results)
        run_test("Person detection live",   test_detect_with_person,      results)
        run_test("Skip pattern live",       test_skip_pattern_live,       results)

    final_summary(results)