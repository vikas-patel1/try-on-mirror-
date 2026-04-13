"""
tests/test_config.py
─────────────────────────────────────────────────────────────────
Tests for config.py — verifies all required keys exist,
types are correct, and values are within sensible ranges.
No hardware required.

Run:  python tests/test_config.py
─────────────────────────────────────────────────────────────────
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from test_utils import TestResult, section, run_test, final_summary


def test_keys_exist(r):
    """All expected config keys must be importable."""
    from config import (
        CAMERA_INDEX, CAMERA_WIDTH, CAMERA_HEIGHT, CAMERA_FPS,
        QUEUE_MAXSIZE,
        YOLO_MODEL_PATH, YOLO_CONFIDENCE, YOLO_DETECTION_INTERVAL,
        YOLO_INFER_WIDTH, YOLO_INFER_HEIGHT, YOLO_PADDING_RATIO,
        OSC_HOST, OSC_PORT, OSC_FPS,
    )
    r.ok("All config keys importable")


def test_types(r):
    """Config values must be the correct Python types."""
    from config import (
        CAMERA_INDEX, CAMERA_WIDTH, CAMERA_HEIGHT, CAMERA_FPS,
        QUEUE_MAXSIZE,
        YOLO_MODEL_PATH, YOLO_CONFIDENCE, YOLO_DETECTION_INTERVAL,
        YOLO_INFER_WIDTH, YOLO_INFER_HEIGHT, YOLO_PADDING_RATIO,
        OSC_HOST, OSC_PORT, OSC_FPS,
    )
    r.check(isinstance(CAMERA_INDEX,            int),   "CAMERA_INDEX is int")
    r.check(isinstance(CAMERA_WIDTH,            int),   "CAMERA_WIDTH is int")
    r.check(isinstance(CAMERA_HEIGHT,           int),   "CAMERA_HEIGHT is int")
    r.check(isinstance(CAMERA_FPS,              int),   "CAMERA_FPS is int")
    r.check(isinstance(QUEUE_MAXSIZE,           int),   "QUEUE_MAXSIZE is int")
    r.check(isinstance(YOLO_MODEL_PATH,         str),   "YOLO_MODEL_PATH is str")
    r.check(isinstance(YOLO_CONFIDENCE,         float), "YOLO_CONFIDENCE is float")
    r.check(isinstance(YOLO_DETECTION_INTERVAL, int),   "YOLO_DETECTION_INTERVAL is int")
    r.check(isinstance(YOLO_INFER_WIDTH,        int),   "YOLO_INFER_WIDTH is int")
    r.check(isinstance(YOLO_INFER_HEIGHT,       int),   "YOLO_INFER_HEIGHT is int")
    r.check(isinstance(YOLO_PADDING_RATIO,      float), "YOLO_PADDING_RATIO is float")
    r.check(isinstance(OSC_HOST,                str),   "OSC_HOST is str")
    r.check(isinstance(OSC_PORT,                int),   "OSC_PORT is int")
    r.check(isinstance(OSC_FPS,                 int),   "OSC_FPS is int")


def test_ranges(r):
    """Config values must be within sensible operational ranges."""
    from config import (
        CAMERA_WIDTH, CAMERA_HEIGHT, CAMERA_FPS,
        QUEUE_MAXSIZE,
        YOLO_CONFIDENCE, YOLO_DETECTION_INTERVAL,
        YOLO_INFER_WIDTH, YOLO_INFER_HEIGHT, YOLO_PADDING_RATIO,
        OSC_PORT, OSC_FPS,
    )
    r.check(CAMERA_WIDTH  >= 320,                   "CAMERA_WIDTH >= 320")
    r.check(CAMERA_HEIGHT >= 240,                   "CAMERA_HEIGHT >= 240")
    r.check(1 <= CAMERA_FPS <= 120,                 "CAMERA_FPS in 1–120")
    r.check(QUEUE_MAXSIZE >= 1,                     "QUEUE_MAXSIZE >= 1")
    r.check(0.0 < YOLO_CONFIDENCE < 1.0,            "YOLO_CONFIDENCE in (0, 1)")
    r.check(YOLO_DETECTION_INTERVAL >= 1,           "YOLO_DETECTION_INTERVAL >= 1")
    r.check(YOLO_INFER_WIDTH  >= 160,               "YOLO_INFER_WIDTH >= 160")
    r.check(YOLO_INFER_HEIGHT >= 120,               "YOLO_INFER_HEIGHT >= 120")
    r.check(0.0 <= YOLO_PADDING_RATIO <= 1.0,       "YOLO_PADDING_RATIO in [0, 1]")
    r.check(1024 <= OSC_PORT <= 65535,              "OSC_PORT in valid range")
    r.check(1 <= OSC_FPS <= 120,                    "OSC_FPS in 1–120")


def test_yolo_model_path(r):
    """YOLO model file must exist on disk."""
    from config import YOLO_MODEL_PATH
    from pathlib import Path
    ROOT  = Path(__file__).resolve().parents[1]
    model = ROOT / YOLO_MODEL_PATH
    r.check(model.exists(), f"YOLO model exists at {YOLO_MODEL_PATH}",
            f"Not found: {model}")
    if model.exists():
        size_mb = model.stat().st_size / 1024 / 1024
        r.check(size_mb > 1.0, f"YOLO model size > 1MB ({size_mb:.1f}MB)",
                "File may be corrupted or incomplete")


if __name__ == "__main__":
    section("config.py Tests")
    results = []
    run_test("Keys exist",       test_keys_exist,     results)
    run_test("Types correct",    test_types,          results)
    run_test("Ranges sensible",  test_ranges,         results)
    run_test("YOLO model file",  test_yolo_model_path,results)
    final_summary(results)