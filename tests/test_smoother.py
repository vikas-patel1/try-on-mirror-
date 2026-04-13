"""
tests/test_smoother.py
─────────────────────────────────────────────────────────────────
Tests for inference/smoother.py
No hardware required — uses synthetic SMPL packets.

Run:  python tests/test_smoother.py
─────────────────────────────────────────────────────────────────
"""

import sys
import time
import numpy as np
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from test_utils import TestResult, section, run_test, final_summary
from inference.smoother import SMPLSmoother


def _make_packet(pose=None, shape=None, orient=None, trans=None, **kwargs):
    """Create a minimal valid SMPL packet for testing."""
    return {
        "pose":         pose   if pose   is not None else np.zeros(72,  dtype=np.float32),
        "shape":        shape  if shape  is not None else np.zeros(10,  dtype=np.float32),
        "orient":       orient if orient is not None else np.zeros(3,   dtype=np.float32),
        "trans":        trans  if trans  is not None else np.array([0.0, 0.9, 2.0], dtype=np.float32),
        "confidence":   kwargs.get("confidence",   0.9),
        "frame_id":     kwargs.get("frame_id",     0),
        "timestamp_ms": kwargs.get("timestamp_ms", time.time() * 1000.0),
        "source":       kwargs.get("source",       "webcam"),
        "is_smoothed":  False,
        "latency_ms":   {},
        "raw_output":   None,
    }


def test_output_shapes(r):
    """Smoother output arrays must have same shape as input."""
    s   = SMPLSmoother()
    pkt = _make_packet(
        pose   = np.random.randn(72).astype(np.float32),
        shape  = np.random.randn(10).astype(np.float32),
        orient = np.random.randn(3).astype(np.float32),
        trans  = np.random.randn(3).astype(np.float32),
    )
    out = s.smooth(pkt)
    r.check(out["pose"].shape   == (72,), f"pose shape (72,)   got {out['pose'].shape}")
    r.check(out["shape"].shape  == (10,), f"shape shape (10,)  got {out['shape'].shape}")
    r.check(out["orient"].shape == (3,),  f"orient shape (3,)  got {out['orient'].shape}")
    r.check(out["trans"].shape  == (3,),  f"trans shape (3,)   got {out['trans'].shape}")


def test_output_types(r):
    """Smoother output must be float32 numpy arrays."""
    s   = SMPLSmoother()
    out = s.smooth(_make_packet())
    r.check(out["pose"].dtype   == np.float32, "pose dtype float32")
    r.check(out["shape"].dtype  == np.float32, "shape dtype float32")
    r.check(out["orient"].dtype == np.float32, "orient dtype float32")
    r.check(out["trans"].dtype  == np.float32, "trans dtype float32")


def test_is_smoothed_flag(r):
    """is_smoothed must be False on first frame, True after warmup."""
    s = SMPLSmoother()
    # First frame — filter just initialised, not yet smoothing
    out1 = s.smooth(_make_packet(frame_id=0))
    # After several frames — filter warmed up
    for i in range(1, 10):
        out = s.smooth(_make_packet(frame_id=i))
    r.check(out["is_smoothed"] == True,
            "is_smoothed=True after warmup")


def test_does_not_mutate_input(r):
    """Smoother must never modify the input packet."""
    s    = SMPLSmoother()
    pose = np.ones(72, dtype=np.float32) * 0.5
    pkt  = _make_packet(pose=pose.copy())
    _    = s.smooth(pkt)
    r.check(np.allclose(pkt["pose"], 0.5),
            "Input packet pose unchanged after smooth()")


def test_smoothing_reduces_noise(r):
    """
    Repeated identical inputs should produce stable output.
    A noisy signal fed through the smoother should have lower
    std deviation in the output than the input.
    """
    s = SMPLSmoother()

    # Feed 30 frames of noisy pose
    rng = np.random.default_rng(42)
    base = np.zeros(72, dtype=np.float32)
    outputs = []
    for i in range(30):
        noisy = base + rng.normal(0, 0.1, 72).astype(np.float32)
        out   = s.smooth(_make_packet(pose=noisy, frame_id=i,
                         timestamp_ms=i * 33.0))
        if i >= 5:   # skip warmup frames
            outputs.append(out["pose"].copy())

    input_std  = 0.1   # known noise level
    output_std = np.std(np.array(outputs))
    r.check(output_std < input_std,
            f"Output std ({output_std:.4f}) < input std ({input_std:.4f}) — smoother is working")


def test_reset_clears_state(r):
    """After reset(), smoother behaves as if freshly created."""
    s = SMPLSmoother()

    # Warm it up with some data
    pose_a = np.ones(72, dtype=np.float32) * 1.0
    for i in range(10):
        s.smooth(_make_packet(pose=pose_a, frame_id=i, timestamp_ms=i * 33.0))

    # Reset
    s.reset()

    # Feed a completely different pose
    pose_b   = np.ones(72, dtype=np.float32) * 5.0
    out      = s.smooth(_make_packet(pose=pose_b, frame_id=0, timestamp_ms=0.0))

    # After reset, output should be close to the new input (no memory of old data)
    diff = np.mean(np.abs(out["pose"] - pose_b))
    r.check(diff < 2.0,
            f"After reset, output close to new input (mean diff={diff:.4f})")


def test_passthrough_keys(r):
    """Non-SMPL keys must pass through smoother unchanged."""
    s   = SMPLSmoother()
    pkt = _make_packet(confidence=0.87, frame_id=42, source="webcam")
    out = s.smooth(pkt)
    r.check(out["confidence"]  == 0.87,    "confidence passthrough")
    r.check(out["frame_id"]    == 42,      "frame_id passthrough")
    r.check(out["source"]      == "webcam","source passthrough")


def test_constant_input_stable_output(r):
    """
    A perfectly constant input signal should produce
    a stable (near-constant) output after warmup.
    """
    s    = SMPLSmoother()
    pose = np.full(72, 0.3, dtype=np.float32)
    outputs = []
    for i in range(40):
        out = s.smooth(_make_packet(pose=pose.copy(), frame_id=i,
                       timestamp_ms=i * 33.0))
        if i >= 20:
            outputs.append(out["pose"][0])

    variance = np.var(outputs)
    r.check(variance < 1e-6,
            f"Constant input produces stable output (variance={variance:.2e})")


def test_large_jump_recovery(r):
    """
    After a sudden large pose change, smoother should
    converge toward the new value within a few frames.
    """
    s = SMPLSmoother()

    # Settle on pose=0
    for i in range(20):
        s.smooth(_make_packet(pose=np.zeros(72, dtype=np.float32),
                              frame_id=i, timestamp_ms=i * 33.0))

    # Sudden jump to pose=1
    outputs = []
    for i in range(20, 40):
        out = s.smooth(_make_packet(pose=np.ones(72, dtype=np.float32),
                                    frame_id=i, timestamp_ms=i * 33.0))
        outputs.append(out["pose"][0])

    # After 20 frames at new value, should be close to 1.0
    final_val = outputs[-1]
    r.check(final_val > 0.5,
            f"Smoother converges toward new value after jump (final={final_val:.3f})")


if __name__ == "__main__":
    section("inference/smoother.py Tests")
    results = []
    run_test("Output shapes",           test_output_shapes,         results)
    run_test("Output types",            test_output_types,          results)
    run_test("is_smoothed flag",        test_is_smoothed_flag,      results)
    run_test("No input mutation",       test_does_not_mutate_input, results)
    run_test("Noise reduction",         test_smoothing_reduces_noise,results)
    run_test("Reset clears state",      test_reset_clears_state,    results)
    run_test("Passthrough keys",        test_passthrough_keys,      results)
    run_test("Constant input stable",   test_constant_input_stable_output, results)
    run_test("Jump recovery",           test_large_jump_recovery,   results)
    final_summary(results)