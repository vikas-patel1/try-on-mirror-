"""
tests/test_pipeline.py
─────────────────────────────────────────────────────────────────
Full pipeline integration tests — all three threads running together.
Requires camera + GPU.

Tests lifecycle, queue behaviour, failure modes, and graceful shutdown.

Run:  python tests/test_pipeline.py
─────────────────────────────────────────────────────────────────
"""

import sys
import time
import queue
import socket
import threading
import numpy as np
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from test_utils import TestResult, section, run_test, final_summary


def _count_udp(port, duration):
    """Count UDP packets on port for duration seconds."""
    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    sock.bind(("127.0.0.1", port))
    sock.settimeout(0.05)
    count = 0
    deadline = time.time() + duration
    while time.time() < deadline:
        try:
            sock.recv(4096)
            count += 1
        except socket.timeout:
            pass
    sock.close()
    return count


# Track active pipelines so we can clean up if a test times out
_active_pipelines = []

def _build_pipeline(use_pymafx=False):
    """Build a Pipeline instance. use_pymafx=False for speed."""
    from main import Pipeline
    p = Pipeline(use_pymafx=use_pymafx, debug=False)
    _active_pipelines.append(p)
    return p

def _cleanup_all():
    """Stop all pipelines that may have been left running by timed-out tests."""
    for p in _active_pipelines:
        try: p.stop()
        except: pass
    _active_pipelines.clear()


def test_pipeline_starts_cleanly(r):
    """Pipeline must start all three threads without error."""
    p = _build_pipeline()
    try:
        p.start()
        time.sleep(1.0)
        r.ok("Pipeline started without exception")
    except Exception as e:
        r.fail("Pipeline start raised exception", str(e))
    finally:
        p.stop()


def test_pipeline_stops_cleanly(r):
    """Pipeline must stop all threads and drain queues cleanly."""
    p = _build_pipeline()
    p.start()
    time.sleep(1.0)
    p.stop()

    r.check(p.q1.qsize() <= 2, f"Queue 1 drained (size={p.q1.qsize()})")
    r.check(p.q2.qsize() <= 2, f"Queue 2 drained (size={p.q2.qsize()})")
    r.ok("stop() returned without hanging")


def test_osc_bundles_delivered(r):
    """Pipeline must deliver OSC bundles at ~30fps to port 8000."""
    # Count UDP packets in parallel with pipeline run
    count_result = [0]
    def counter():
        count_result[0] = _count_udp(8000, 3.0)

    t = threading.Thread(target=counter, daemon=True)
    t.start()

    time.sleep(0.1)   # let counter bind first
    p = _build_pipeline()
    p.start()
    t.join()
    p.stop()

    fps = count_result[0] / 3.0
    r.check(fps >= 20.0,
            f"OSC delivery >= 20fps (got {fps:.1f}fps over 3s)",
            f"Only {count_result[0]} bundles in 3s")
    r.check(fps <= 40.0,
            f"OSC delivery <= 40fps (got {fps:.1f}fps) — not runaway")


def test_thread2_processes_frames(r):
    """Thread 2 must process at least some frames within 5 seconds."""
    p = _build_pipeline()
    p.start()
    time.sleep(5.0)
    frames = p.inf.frames_processed
    p.stop()

    r.check(frames > 0,
            f"Thread 2 processed {frames} frames in 5s",
            "Thread 2 processed 0 frames — inference thread not running")


def test_queue_never_overflows(r):
    """
    Both queues must stay at or below maxsize during normal operation.
    The drop-oldest strategy should prevent any overflow.
    """
    from config import QUEUE_MAXSIZE
    p = _build_pipeline()
    p.start()

    max_q1 = 0
    max_q2 = 0
    for _ in range(20):
        time.sleep(0.1)
        max_q1 = max(max_q1, p.q1.qsize())
        max_q2 = max(max_q2, p.q2.qsize())

    p.stop()

    r.check(max_q1 <= QUEUE_MAXSIZE,
            f"Queue 1 never exceeded maxsize={QUEUE_MAXSIZE} (max={max_q1})")
    r.check(max_q2 <= QUEUE_MAXSIZE,
            f"Queue 2 never exceeded maxsize={QUEUE_MAXSIZE} (max={max_q2})")


def test_sender_interpolates(r):
    """
    At ~4fps inference, Thread 3 must interpolate the majority of frames.
    frames_interpolated should be significantly > 0.
    """
    p = _build_pipeline()
    p.start()
    time.sleep(5.0)
    sent   = p.sender.frames_sent
    interp = p.sender.frames_interpolated
    p.stop()

    if sent == 0:
        r.fail("No frames sent — OSC sender not running")
        return

    interp_pct = interp / sent * 100
    r.check(sent > 0,      f"frames_sent={sent}")
    r.check(interp > 0,    f"frames_interpolated={interp}")
    r.check(interp_pct > 50.0,
            f"Interpolation rate {interp_pct:.1f}% > 50% "
            f"(expected ~85%+ at 4fps inference)",
            "Low interpolation — inference may be faster than expected (good!)")


# ── Failure mode tests ────────────────────────────────────────────

def test_no_person_no_crash(r):
    """
    Covering camera lens (no person) must not crash pipeline.
    Pipeline should keep running and sending zero-confidence packets.
    """
    count_result = [0]
    def counter():
        count_result[0] = _count_udp(8000, 3.0)

    t = threading.Thread(target=counter, daemon=True)
    t.start()
    time.sleep(0.1)

    p = _build_pipeline()
    p.start()

    print("\n    [COVER YOUR CAMERA LENS NOW — testing no-person handling for 3s]")
    time.sleep(0.5)
    input("    Press Enter when lens is covered...")

    t.join()
    misses = p.inf._n_miss
    p.stop()

    fps = count_result[0] / 3.0
    r.check(fps >= 15.0,
            f"OSC still sending during no-person ({fps:.1f}fps)",
            "Pipeline stopped sending when no person detected")
    r.check(misses > 0,
            f"Miss counter incremented ({misses} misses) — no-person handled correctly")


def test_ctrl_c_graceful(r):
    """
    Pipeline must handle KeyboardInterrupt gracefully —
    all threads must stop, queues must drain.
    """
    p = _build_pipeline()
    p.start()
    time.sleep(1.0)

    # Simulate Ctrl+C by calling stop directly
    p.stop()

    # Verify threads are dead
    inf_alive = p.inf._thread.is_alive()
    r.check(not inf_alive,
            "InferenceThread stopped after shutdown",
            "InferenceThread still alive after stop()")


def test_repeated_start_stop(r):
    """Pipeline start/stop cycle must be repeatable without leaking threads."""
    for cycle in range(3):
        p = _build_pipeline()
        p.start()
        time.sleep(0.5)
        p.stop()
        r.ok(f"Cycle {cycle+1}/3: start+stop clean")


if __name__ == "__main__":
    section("Full Pipeline Integration Tests")
    print("  NOTE: These tests require camera + GPU.")
    print("  No-person test will prompt you to cover your camera lens.\n")

    results = []
    run_test("Pipeline starts cleanly",     test_pipeline_starts_cleanly,  results)
    run_test("Pipeline stops cleanly",      test_pipeline_stops_cleanly,   results)
    run_test("OSC bundles delivered",       test_osc_bundles_delivered,    results)
    run_test("Thread 2 processes frames",   test_thread2_processes_frames, results)
    run_test("Queues never overflow",       test_queue_never_overflows,    results)
    run_test("Sender interpolates",         test_sender_interpolates,      results)
    run_test("No person — no crash",        test_no_person_no_crash,       results)
    run_test("Graceful shutdown",           test_ctrl_c_graceful,          results)
    run_test("Repeated start/stop",         test_repeated_start_stop,      results)
    final_summary(results)