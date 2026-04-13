"""
tests/run_all_tests.py
─────────────────────────────────────────────────────────────────
Master test runner — runs all test suites in order.

Usage:
  python tests/run_all_tests.py              # all tests
  python tests/run_all_tests.py --no-hw      # skip hardware tests
  python tests/run_all_tests.py --unit-only  # unit tests only, instant

Test suites:
  1. test_config.py      — no hardware
  2. test_smoother.py    — no hardware
  3. test_osc_sender.py  — no hardware
  4. test_detector.py    — unit: no hardware | integration: camera+GPU
  5. test_webcam.py      — camera required
  6. test_pipeline.py    — camera + GPU required
─────────────────────────────────────────────────────────────────
"""

import sys
import time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from test_utils import section, final_summary, TestResult
import threading as _threading

def run_test(name, fn, results_list, timeout=5.0):
    import traceback
    from test_utils import TestResult
    r = TestResult(name)
    print(f"\n  Testing: {name}")
    done  = _threading.Event()
    exc   = [None]

    def _run():
        try:
            fn(r)
        except Exception as e:
            exc[0] = traceback.format_exc()
        finally:
            done.set()

    t = _threading.Thread(target=_run, daemon=True)
    t.start()
    timed_out = not done.wait(timeout=timeout)

    if timed_out:
        r.fail("TEST TIMED OUT after 5s — hanging somewhere inside this test")
        print(f"    ✗  TIMED OUT")
    elif exc[0]:
        r.fail("Unexpected exception", exc[0].strip().split("\n")[-1])

    results_list.append(r)
    total = r.passed + r.failed
    status = "PASS" if r.failed == 0 else "FAIL"
    print(f"\n  [{status}] {name} — {r.passed}/{total} passed")
    return r.failed == 0

NO_HW      = "--no-hw"      in sys.argv
UNIT_ONLY  = "--unit-only"  in sys.argv

print("=" * 60)
print("  Virtual Try-On Mirror — CV Layer Test Suite")
print(f"  Mode: {'UNIT ONLY' if UNIT_ONLY else 'NO HARDWARE' if NO_HW else 'FULL'}")
print(f"  Time: {time.strftime('%Y-%m-%d %H:%M:%S')}")
print("=" * 60)

all_results = []

# ── 1. Config ─────────────────────────────────────────────────────
section("1 / 6  —  config.py")
from test_config import (
    test_keys_exist, test_types, test_ranges, test_yolo_model_path
)
run_test("Keys exist",       test_keys_exist,      all_results)
run_test("Types correct",    test_types,           all_results)
run_test("Ranges sensible",  test_ranges,          all_results)
run_test("YOLO model file",  test_yolo_model_path, all_results)

# ── 2. Smoother ───────────────────────────────────────────────────
section("2 / 6  —  inference/smoother.py")
from test_smoother import (
    test_output_shapes, test_output_types, test_is_smoothed_flag,
    test_does_not_mutate_input, test_smoothing_reduces_noise,
    test_reset_clears_state, test_passthrough_keys,
    test_constant_input_stable_output, test_large_jump_recovery,
)
run_test("Output shapes",         test_output_shapes,               all_results)
run_test("Output types",          test_output_types,                all_results)
run_test("is_smoothed flag",      test_is_smoothed_flag,            all_results)
run_test("No input mutation",     test_does_not_mutate_input,       all_results)
run_test("Noise reduction",       test_smoothing_reduces_noise,     all_results)
run_test("Reset clears state",    test_reset_clears_state,          all_results)
run_test("Passthrough keys",      test_passthrough_keys,            all_results)
run_test("Constant input stable", test_constant_input_stable_output,all_results)
run_test("Jump recovery",         test_large_jump_recovery,         all_results)

# ── 3. OSC Sender ─────────────────────────────────────────────────
section("3 / 6  —  transport/osc_sender.py")
from test_osc_sender import (
    test_properties_exist, test_stop_before_start, test_thread_is_daemon,
    test_queue_accepted, test_smpl_packet_structure,
    test_zero_confidence_packet_valid, test_interval_is_33ms,
    test_interp_threshold_positive, test_live_send_note,
)
run_test("Properties exist at 0",     test_properties_exist,             all_results)
run_test("Stop before start",         test_stop_before_start,            all_results)
run_test("Thread is daemon",          test_thread_is_daemon,             all_results)
run_test("Queue accepted",            test_queue_accepted,               all_results)
run_test("SMPL packet structure",     test_smpl_packet_structure,        all_results)
run_test("Zero confidence valid",     test_zero_confidence_packet_valid, all_results)
run_test("Interval is 33ms",          test_interval_is_33ms,             all_results)
run_test("Interp threshold sensible", test_interp_threshold_positive,    all_results)
run_test("Live send note",            test_live_send_note,               all_results)

# ── 4. Detector ───────────────────────────────────────────────────
section("4 / 6  —  inference/detector.py")
from test_detector import (
    test_padding_stays_in_frame, test_padding_expands_bbox,
    test_detect_returns_correct_keys, test_detection_interval_logic,
    test_zero_padding_ratio, test_stats_initial_state,
)
run_test("Padding stays in frame",   test_padding_stays_in_frame,      all_results)
run_test("Padding expands bbox",     test_padding_expands_bbox,        all_results)
run_test("Result keys defined",      test_detect_returns_correct_keys, all_results)
run_test("Detection interval logic", test_detection_interval_logic,    all_results)
run_test("Zero padding ratio",       test_zero_padding_ratio,          all_results)
run_test("Initial stats zero",       test_stats_initial_state,         all_results)

if not UNIT_ONLY:
    from test_detector import (
        test_model_loads, test_detect_black_frame,
        test_detect_result_keys, test_detect_with_person, test_skip_pattern_live,
    )
    run_test("Model loads",              test_model_loads,             all_results)
    run_test("Black frame → bbox=None",  test_detect_black_frame,      all_results)
    run_test("Result keys complete",     test_detect_result_keys,      all_results, timeout=15)
    if not NO_HW:
        run_test("Person detection live",test_detect_with_person,      all_results, timeout=20)
        run_test("Skip pattern live",    test_skip_pattern_live,       all_results, timeout=20)

# ── 5. Webcam ─────────────────────────────────────────────────────
if not UNIT_ONLY:
    section("5 / 6  —  capture/webcam.py")
    from test_webcam import (
        test_starts_and_stops, test_produces_frames, test_frame_packet_keys,
        test_frame_shape_and_type, test_frame_is_rgb,
        test_timestamp_increases, test_frame_id_increments,
        test_mock_z_value, test_drop_oldest_strategy, test_fps_reasonable,
        _shared_cam,
    )
    run_test("Starts and produces frames", test_starts_and_stops,      all_results, timeout=15)
    run_test("Produces frames",            test_produces_frames,       all_results, timeout=15)
    run_test("Frame packet keys",          test_frame_packet_keys,     all_results, timeout=15)
    run_test("Frame shape and type",       test_frame_shape_and_type,  all_results, timeout=15)
    run_test("Frame is RGB",               test_frame_is_rgb,          all_results, timeout=15)
    run_test("Timestamps increase",        test_timestamp_increases,   all_results, timeout=15)
    run_test("frame_id increments",        test_frame_id_increments,   all_results, timeout=15)
    run_test("mock_z value",               test_mock_z_value,          all_results, timeout=15)
    run_test("Drop-oldest strategy",       test_drop_oldest_strategy,  all_results, timeout=15)
    run_test("FPS reasonable",             test_fps_reasonable,        all_results, timeout=25)
    _shared_cam.stop()
    if hasattr(_shared_cam, "join"): _shared_cam.join(timeout=3.0)
    time.sleep(0.5)

# ── 6. Full pipeline ──────────────────────────────────────────────
if not UNIT_ONLY and not NO_HW:
    section("6 / 6  —  Full Pipeline Integration")
    from test_pipeline import (
        test_pipeline_starts_cleanly, test_pipeline_stops_cleanly,
        test_osc_bundles_delivered, test_thread2_processes_frames,
        test_queue_never_overflows, test_sender_interpolates,
        test_ctrl_c_graceful, test_repeated_start_stop,
    )
    run_test("Pipeline starts cleanly",   test_pipeline_starts_cleanly,  all_results, timeout=30)
    run_test("Pipeline stops cleanly",    test_pipeline_stops_cleanly,   all_results, timeout=30)
    run_test("OSC bundles delivered",     test_osc_bundles_delivered,    all_results, timeout=30)
    run_test("Thread 2 processes frames", test_thread2_processes_frames, all_results, timeout=30)
    run_test("Queues never overflow",     test_queue_never_overflows,    all_results, timeout=30)
    run_test("Sender interpolates",       test_sender_interpolates,      all_results, timeout=30)
    run_test("Graceful shutdown",         test_ctrl_c_graceful,          all_results, timeout=30)
    run_test("Repeated start/stop",       test_repeated_start_stop,      all_results, timeout=60)
    # Clean up any pipelines left running by timed-out tests
    try:
        from test_pipeline import _cleanup_all
        _cleanup_all()
    except: pass
    time.sleep(1.0)
    print("\n  NOTE: 'No person' test skipped in master runner.")
    print("  Run python tests/test_pipeline.py to test failure modes interactively.")

# ── Final ─────────────────────────────────────────────────────────
final_summary(all_results)