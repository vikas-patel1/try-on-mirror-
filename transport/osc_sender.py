"""
transport/osc_sender.py
─────────────────────────────────────────────────────────────────────────────
Virtual Try-On Mirror — CV Layer
Thread 3 — OSC Sender

Responsibility
──────────────
  - Pull smoothed SMPL packets from Queue 2
  - Interpolate between PyMAF-X keyframes to produce a steady 30fps stream
  - Send OSC bundles to UE5 over UDP

This thread runs at a fixed 30fps timer. It never waits for Thread 2.
If no new packet has arrived, it holds/interpolates the last known pose.
UE5 always receives data at 30fps — it never sees the 8-10fps inference rate.

OSC Schema (one bundle per frame)
──────────────────────────────────
  /smpl/pose    float × 72   24 joints × 3 axis-angle
  /smpl/shape   float × 10   beta params
  /smpl/orient  float × 3    global root orientation
  /smpl/trans   float × 3    x, y, z translation
  /smpl/meta    float × 3    timestamp_ms, confidence, person_id

Interpolation
─────────────
  < OSC_INTERP_THRESHOLD_MS since last update → send last pose directly
  ≥ OSC_INTERP_THRESHOLD_MS                   → SLERP joints, LERP trans
  shape betas                                 → no interpolation (stable)

Protocol: UDP fire-and-forget. Dropped packets are silent — UE5 interpolates.
─────────────────────────────────────────────────────────────────────────────
"""

import logging
import math
import queue
import threading
import time

import numpy as np
from pythonosc import udp_client
from pythonosc.osc_bundle_builder import OscBundleBuilder
from pythonosc.osc_message_builder import OscMessageBuilder
from pythonosc import osc_bundle_builder as obb

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from config import (
    OSC_HOST,
    OSC_PORT,
    OSC_FPS,
    OSC_INTERP_THRESHOLD_MS,
)

logger = logging.getLogger(__name__)

# ─────────────────────────────────────────────────────────────────────────────
# SLERP helpers — axis-angle space
# ─────────────────────────────────────────────────────────────────────────────

def _slerp_axis_angle(a: np.ndarray, b: np.ndarray, t: float) -> np.ndarray:
    """
    Spherical linear interpolation between two axis-angle vectors.
    Each is shape (3,) — angle encoded as magnitude.

    For small angles or t=0/1 degeneracies, falls back to LERP.
    """
    angle_a = np.linalg.norm(a)
    angle_b = np.linalg.norm(b)

    # Degenerate: one or both are zero rotation
    if angle_a < 1e-8 or angle_b < 1e-8:
        return (1.0 - t) * a + t * b

    axis_a = a / angle_a
    axis_b = b / angle_b

    dot = float(np.clip(np.dot(axis_a, axis_b), -1.0, 1.0))

    # Axes nearly parallel — LERP is fine
    if abs(dot) > 0.9995:
        result = (1.0 - t) * a + t * b
        return result.astype(np.float32)

    theta = math.acos(abs(dot))   # half-angle between axes
    sin_theta = math.sin(theta)

    # If axes point opposite directions, flip b's axis
    if dot < 0:
        axis_b = -axis_b

    interp_axis = (
        math.sin((1.0 - t) * theta) / sin_theta * axis_a
        + math.sin(t * theta) / sin_theta * axis_b
    )
    interp_angle = (1.0 - t) * angle_a + t * angle_b

    return (interp_axis * interp_angle).astype(np.float32)


def _slerp_pose(pose_a: np.ndarray, pose_b: np.ndarray, t: float) -> np.ndarray:
    """SLERP across all 24 joints (72 values = 24 × 3)."""
    out = np.empty(72, dtype=np.float32)
    for i in range(24):
        s = i * 3
        e = s + 3
        out[s:e] = _slerp_axis_angle(pose_a[s:e], pose_b[s:e], t)
    return out


def _lerp(a: np.ndarray, b: np.ndarray, t: float) -> np.ndarray:
    return ((1.0 - t) * a + t * b).astype(np.float32)


# ─────────────────────────────────────────────────────────────────────────────
# OSC bundle builder helper
# ─────────────────────────────────────────────────────────────────────────────

def _build_bundle(pose, shape, orient, trans, timestamp_ms, confidence, person_id=0):
    """Pack all SMPL params into a single OSC bundle."""
    builder = OscBundleBuilder(obb.IMMEDIATELY)

    def _msg(address, values):
        mb = OscMessageBuilder(address=address)
        for v in values:
            mb.add_arg(float(v))
        return mb.build()

    builder.add_content(_msg("/smpl/pose",   pose.tolist()))
    builder.add_content(_msg("/smpl/shape",  shape.tolist()))
    builder.add_content(_msg("/smpl/orient", orient.tolist()))
    builder.add_content(_msg("/smpl/trans",  trans.tolist()))
    builder.add_content(_msg("/smpl/meta",   [timestamp_ms, confidence, float(person_id)]))

    return builder.build()


# ─────────────────────────────────────────────────────────────────────────────
# OSCSender — Thread 3
# ─────────────────────────────────────────────────────────────────────────────

class OSCSender:
    """
    Thread 3 — pulls SMPL packets from Queue 2, interpolates, sends to UE5.

    Usage
    ─────
      sender = OSCSender(smpl_queue)
      sender.start()
      ...
      sender.stop()
      sender.join()
    """

    def __init__(self, smpl_queue: queue.Queue):
        self._queue = smpl_queue
        self._client = None   # created lazily in _run() — avoids blocking __init__
        self._interval = 1.0 / OSC_FPS          # seconds between sends (33ms)
        self._stop_event = threading.Event()
        self._thread = threading.Thread(
            target=self._run,
            name="OSCSender",
            daemon=True,
        )

        # State — last two known SMPL keyframes for interpolation
        self._last_packet: dict | None = None
        self._prev_packet: dict | None = None

        # Stats
        self._frames_sent: int = 0
        self._frames_interpolated: int = 0
        self._frames_held: int = 0

        logger.info(
            "OSCSender ready | target=%s:%d | send_rate=%dfps | interp_threshold=%dms",
            OSC_HOST, OSC_PORT, OSC_FPS, OSC_INTERP_THRESHOLD_MS,
        )

    # ------------------------------------------------------------------
    def start(self):
        self._thread.start()
        logger.info("OSCSender thread started")

    def stop(self):
        self._stop_event.set()

    def join(self, timeout=2.0):
        self._thread.join(timeout=timeout)

    # ------------------------------------------------------------------
    def _run(self):
        # Create UDP client inside thread — avoids blocking __init__ on Windows
        self._client = udp_client.SimpleUDPClient(OSC_HOST, OSC_PORT)
        logger.info("OSCSender loop running → %s:%d", OSC_HOST, OSC_PORT)

        while not self._stop_event.is_set():
            loop_start = time.perf_counter()

            # ── 1. Drain queue — grab the freshest packet available ──
            fresh_packet = None
            try:
                while True:
                    fresh_packet = self._queue.get_nowait()
            except queue.Empty:
                pass   # exhausted — fresh_packet is the last one we got (or None)

            if fresh_packet is not None:
                self._prev_packet = self._last_packet
                self._last_packet = fresh_packet

            # ── 2. Nothing ever received — wait silently ──
            if self._last_packet is None:
                self._sleep_remainder(loop_start)
                continue

            # ── 3. Decide: hold, interpolate, or send directly ──
            now_ms = time.time() * 1000.0
            age_ms = now_ms - self._last_packet["timestamp_ms"]

            if age_ms < OSC_INTERP_THRESHOLD_MS or self._prev_packet is None:
                # Fresh enough — send last pose directly
                pose   = self._last_packet["pose"]
                orient = self._last_packet["orient"]
                trans  = self._last_packet["trans"]
                shape  = self._last_packet["shape"]
                self._frames_held += 1
            else:
                # Stale — interpolate between prev and last keyframe
                # t=0 → prev_packet,  t=1 → last_packet
                # age_ms tells us how far past the last keyframe we are.
                # We clamp t to [0, 1] so we never extrapolate.
                span_ms = (
                    self._last_packet["timestamp_ms"]
                    - self._prev_packet["timestamp_ms"]
                )
                if span_ms > 1e-3:
                    t = min(age_ms / span_ms, 1.0)
                else:
                    t = 1.0

                pose   = _slerp_pose(self._prev_packet["pose"],   self._last_packet["pose"],   t)
                orient = _slerp_axis_angle(self._prev_packet["orient"], self._last_packet["orient"], t)
                trans  = _lerp(self._prev_packet["trans"], self._last_packet["trans"], t)
                shape  = self._last_packet["shape"]   # no interpolation
                self._frames_interpolated += 1

            # ── 4. Build and send OSC bundle ──
            try:
                bundle = _build_bundle(
                    pose=pose,
                    shape=shape,
                    orient=orient,
                    trans=trans,
                    timestamp_ms=now_ms,
                    confidence=self._last_packet.get("confidence", 0.0),
                )
                self._client.send(bundle)
                self._frames_sent += 1
            except Exception as exc:
                # UDP send failure — log and continue, never crash
                logger.warning("OSCSender: send failed (frame %d): %s", self._frames_sent, exc)

            # ── 5. Periodic stats log ──
            if self._frames_sent % 300 == 0 and self._frames_sent > 0:
                logger.debug(
                    "OSCSender: %d sent | %d held | %d interpolated",
                    self._frames_sent,
                    self._frames_held,
                    self._frames_interpolated,
                )

            # ── 6. Sleep for remainder of 33ms interval ──
            self._sleep_remainder(loop_start)

        logger.info(
            "OSCSender stopped | total_sent=%d | interpolated=%d | held=%d",
            self._frames_sent,
            self._frames_interpolated,
            self._frames_held,
        )

    # ------------------------------------------------------------------
    def _sleep_remainder(self, loop_start: float):
        """Sleep for whatever time remains in the 33ms interval."""
        elapsed = time.perf_counter() - loop_start
        remaining = self._interval - elapsed
        if remaining > 0:
            time.sleep(remaining)

    # ------------------------------------------------------------------
    @property
    def frames_sent(self) -> int:
        return self._frames_sent

    @property
    def frames_interpolated(self) -> int:
        return self._frames_interpolated


# ─────────────────────────────────────────────────────────────────────────────
# Self-test — python transport/osc_sender.py
# Sends 90 frames (3 seconds) of synthetic SMPL data to localhost:8000
# Use a OSC monitor (e.g. OSCDataMonitor) to verify bundles arrive
# ─────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    logging.basicConfig(level=logging.DEBUG, format="%(levelname)s | %(message)s")

    import queue as Q

    smpl_q = Q.Queue(maxsize=2)
    sender = OSCSender(smpl_q)
    sender.start()

    rng = np.random.default_rng(0)
    base_ms = time.time() * 1000.0

    print("\n── Pushing 30 synthetic SMPL packets at ~9fps ──")
    print(f"   Sending OSC bundles → {OSC_HOST}:{OSC_PORT}")
    print("   Run an OSC monitor on port 8000 to verify.\n")

    for i in range(30):
        packet = {
            "pose":         rng.standard_normal(72).astype(np.float32) * 0.1,
            "shape":        rng.standard_normal(10).astype(np.float32) * 0.3,
            "orient":       rng.standard_normal(3).astype(np.float32)  * 0.1,
            "trans":        np.array([0.0, 0.9, 2.0], np.float32)
                            + rng.standard_normal(3).astype(np.float32) * 0.02,
            "confidence":   float(rng.uniform(0.8, 1.0)),
            "frame_id":     i,
            "timestamp_ms": base_ms + i * 111.0,   # ~9fps
            "source":       "webcam",
            "is_smoothed":  True,
        }
        # drop-oldest strategy matching Thread 1 / Thread 2 behaviour
        try:
            smpl_q.put_nowait(packet)
        except Q.Full:
            try:
                smpl_q.get_nowait()
            except Q.Empty:
                pass
            smpl_q.put_nowait(packet)

        time.sleep(1.0 / 9.0)   # simulate 9fps inference

    # Let sender drain and send remaining frames
    time.sleep(0.5)
    sender.stop()
    sender.join()

    print(f"\n── Results ──")
    print(f"  Frames sent:         {sender.frames_sent}")
    print(f"  Frames interpolated: {sender.frames_interpolated}")
    print(f"  Expected ~90 sent (30 keyframes × ~3 interp each)")

    assert sender.frames_sent > 0, "No frames sent!"
    assert sender.frames_interpolated > 0, "Interpolation never triggered!"
    print("\n✓ All assertions passed — osc_sender.py is working correctly.\n")
    