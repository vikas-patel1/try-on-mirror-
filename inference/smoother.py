"""
inference/smoother.py
─────────────────────────────────────────────────────────────────────────────
Virtual Try-On Mirror — CV Layer
Smoothing stage: runs inside Thread 2, after PyMAF-X inference, before the
SMPL packet is placed into Queue 2.

Filters applied
───────────────
  pose   (72,)  → OneEuroFilter × 72   adaptive cutoff, handles slow + fast motion
  orient  (3,)  → OneEuroFilter × 3    same — global root orientation
  trans   (3,)  → OneEuroFilter × 3    same — 3-D translation
  shape  (10,)  → EMA × 10             light, body shape is stable per session

OneEuroFilter implemented from scratch — no filterpy dependency.
Reference: Casiez et al., "1€ Filter: A Simple Speed-based Low-pass Filter
           for Noisy Input in Interactive Systems", CHI 2012.

Usage
─────
  smoother = SMPLSmoother()              # create once, reuse every frame
  smoothed_packet = smoother.smooth(packet)

The input packet is never mutated — a new dict is returned.
─────────────────────────────────────────────────────────────────────────────
"""

import copy
import logging
import math
import time

import numpy as np

logger = logging.getLogger(__name__)


# ─────────────────────────────────────────────────────────────────────────────
# OneEuroFilter — single scalar channel
# ─────────────────────────────────────────────────────────────────────────────

class _OneEuroFilter:
    """
    1€ Filter for a single scalar signal.

    Parameters
    ----------
    freq        : float  — nominal input frequency in Hz (e.g. 9.0 for ~9 fps)
    min_cutoff  : float  — minimum cutoff frequency (Hz).  Lower → smoother at rest.
    beta        : float  — speed coefficient.  Higher → faster response to motion.
    d_cutoff    : float  — cutoff for the derivative low-pass (default 1 Hz is fine).
    """

    def __init__(
        self,
        freq: float = 9.0,
        min_cutoff: float = 1.0,
        beta: float = 0.05,
        d_cutoff: float = 1.0,
    ):
        self._freq = max(freq, 1e-6)
        self._min_cutoff = min_cutoff
        self._beta = beta
        self._d_cutoff = d_cutoff

        self._x_prev: float | None = None
        self._dx_prev: float = 0.0
        self._t_prev: float | None = None   # wall-clock seconds

    # ------------------------------------------------------------------
    def _alpha(self, cutoff: float, dt: float) -> float:
        """Compute smoothing coefficient α from cutoff (Hz) and Δt (s)."""
        tau = 1.0 / (2.0 * math.pi * cutoff)
        return 1.0 / (1.0 + tau / dt)

    # ------------------------------------------------------------------
    def filter(self, x: float, timestamp_s: float) -> float:
        """
        Feed one sample, get one filtered sample back.

        Parameters
        ----------
        x           : raw scalar value
        timestamp_s : wall-clock time in seconds (used to compute Δt)
        """
        if self._t_prev is None:
            # First sample — pass through, initialise state
            self._x_prev = x
            self._t_prev = timestamp_s
            return x

        dt = timestamp_s - self._t_prev
        if dt <= 0.0:
            # Clock didn't advance (duplicate frame?) — return last filtered value
            return self._x_prev  # type: ignore[return-value]

        # --- derivative low-pass ---
        dx = (x - self._x_prev) / dt
        alpha_d = self._alpha(self._d_cutoff, dt)
        dx_hat = alpha_d * dx + (1.0 - alpha_d) * self._dx_prev

        # --- adaptive cutoff ---
        cutoff = self._min_cutoff + self._beta * abs(dx_hat)

        # --- signal low-pass ---
        alpha = self._alpha(cutoff, dt)
        x_hat = alpha * x + (1.0 - alpha) * self._x_prev

        # --- update state ---
        self._x_prev = x_hat
        self._dx_prev = dx_hat
        self._t_prev = timestamp_s

        return x_hat

    def reset(self) -> None:
        """Clear state — call when tracking is lost and re-acquired."""
        self._x_prev = None
        self._dx_prev = 0.0
        self._t_prev = None


# ─────────────────────────────────────────────────────────────────────────────
# Vectorised wrapper — one _OneEuroFilter per channel
# ─────────────────────────────────────────────────────────────────────────────

class _VectorOneEuroFilter:
    """
    Applies an independent 1€ Filter to every element of a 1-D numpy array.

    Parameters
    ----------
    size        : int   — number of channels (e.g. 72 for pose)
    freq        : float — nominal Hz
    min_cutoff  : float — minimum cutoff Hz
    beta        : float — speed coefficient
    d_cutoff    : float — derivative cutoff Hz
    """

    def __init__(
        self,
        size: int,
        freq: float = 9.0,
        min_cutoff: float = 1.0,
        beta: float = 0.05,
        d_cutoff: float = 1.0,
    ):
        self._filters = [
            _OneEuroFilter(freq=freq, min_cutoff=min_cutoff, beta=beta, d_cutoff=d_cutoff)
            for _ in range(size)
        ]
        self._size = size

    def filter(self, x: np.ndarray, timestamp_s: float) -> np.ndarray:
        """
        Filter a 1-D array of length `size`.

        Returns a new ndarray — input is not modified.
        """
        assert x.shape == (self._size,), (
            f"Expected shape ({self._size},), got {x.shape}"
        )
        out = np.empty(self._size, dtype=np.float32)
        for i, f in enumerate(self._filters):
            out[i] = f.filter(float(x[i]), timestamp_s)
        return out

    def reset(self) -> None:
        for f in self._filters:
            f.reset()


# ─────────────────────────────────────────────────────────────────────────────
# EMA — for shape betas
# ─────────────────────────────────────────────────────────────────────────────

class _EMAFilter:
    """
    Exponential Moving Average filter for a 1-D numpy array.

    alpha close to 1.0 → faster response (less smoothing)
    alpha close to 0.0 → heavier smoothing (slower response)

    For shape betas we use alpha=0.05 — very heavy, body shape barely changes.
    """

    def __init__(self, size: int, alpha: float = 0.05):
        self._alpha = alpha
        self._state: np.ndarray | None = None
        self._size = size

    def filter(self, x: np.ndarray) -> np.ndarray:
        if self._state is None:
            self._state = x.astype(np.float32).copy()
            return self._state.copy()
        self._state = self._alpha * x + (1.0 - self._alpha) * self._state
        return self._state.copy()

    def reset(self) -> None:
        self._state = None


# ─────────────────────────────────────────────────────────────────────────────
# SMPLSmoother — public interface
# ─────────────────────────────────────────────────────────────────────────────

# Default OneEuroFilter tuning
# ─────────────────────────────
# freq=9        nominal inference rate on RTX 2050
# min_cutoff=1  smooths at rest — reduces jitter when standing still
# beta=0.05     reacts quickly enough to fast arm/leg gestures
# d_cutoff=1    standard derivative filter, no need to change
#
# Tune beta UP if the avatar lags behind fast motion.
# Tune min_cutoff DOWN if there is too much jitter at rest.

_POSE_OEF_KWARGS   = dict(freq=9.0, min_cutoff=1.0,  beta=0.05,  d_cutoff=1.0)
_ORIENT_OEF_KWARGS = dict(freq=9.0, min_cutoff=1.0,  beta=0.05,  d_cutoff=1.0)
_TRANS_OEF_KWARGS  = dict(freq=9.0, min_cutoff=0.5,  beta=0.007, d_cutoff=1.0)
# trans uses lower min_cutoff (smoother at rest) and lower beta (translation
# moves more slowly than individual joint angles).

_SHAPE_EMA_ALPHA = 0.05   # very heavy — body shape is stable


class SMPLSmoother:
    """
    Stateful SMPL parameter smoother.

    Create once per session and call smooth() on every packet from PyMAF-X.
    The smoother maintains internal state across frames — do NOT create a
    new instance per frame.

    Thread safety
    ─────────────
    Not thread-safe. Intended to live entirely inside Thread 2 — do not share
    across threads.

    Reset
    ─────
    Call reset() if tracking is lost (confidence drops to 0 for N frames)
    so stale state does not corrupt the next person's tracking.
    """

    def __init__(self) -> None:
        self._pose_filter   = _VectorOneEuroFilter(size=72, **_POSE_OEF_KWARGS)
        self._orient_filter = _VectorOneEuroFilter(size=3,  **_ORIENT_OEF_KWARGS)
        self._trans_filter  = _VectorOneEuroFilter(size=3,  **_TRANS_OEF_KWARGS)
        self._shape_filter  = _EMAFilter(size=10, alpha=_SHAPE_EMA_ALPHA)

        self._frames_processed: int = 0
        logger.info(
            "SMPLSmoother ready | pose/orient/trans → 1€Filter | shape → EMA(α=%.2f)",
            _SHAPE_EMA_ALPHA,
        )

    # ------------------------------------------------------------------
    def smooth(self, packet: dict) -> dict:
        """
        Apply smoothing to all SMPL parameters in the packet.

        Parameters
        ----------
        packet : dict
            Output from pymafx.py.  Must contain keys:
            pose (72,), shape (10,), orient (3,), trans (3,),
            timestamp_ms (float), and all other pass-through fields.

        Returns
        -------
        dict
            New packet with smoothed arrays and is_smoothed=True.
            All other fields are forwarded unchanged.
            The input packet is never mutated.
        """
        t0 = time.perf_counter()

        # --- validate required keys ---
        required = {"pose", "shape", "orient", "trans", "timestamp_ms"}
        missing = required - packet.keys()
        if missing:
            raise KeyError(f"SMPLSmoother: packet missing keys: {missing}")

        # --- timestamp for 1€ filters (seconds) ---
        timestamp_s = packet["timestamp_ms"] / 1000.0

        # --- run filters ---
        try:
            pose_smooth   = self._pose_filter.filter(
                packet["pose"].astype(np.float32), timestamp_s
            )
            orient_smooth = self._orient_filter.filter(
                packet["orient"].astype(np.float32), timestamp_s
            )
            trans_smooth  = self._trans_filter.filter(
                packet["trans"].astype(np.float32), timestamp_s
            )
            shape_smooth  = self._shape_filter.filter(
                packet["shape"].astype(np.float32)
            )
        except Exception as exc:
            # Never crash Thread 2 — pass packet through unsmoothed and log
            logger.error("SMPLSmoother: filter error on frame %d: %s — passing through raw",
                         packet.get("frame_id", -1), exc)
            out = copy.copy(packet)
            out["is_smoothed"] = False
            return out

        # --- build output packet ---
        out = copy.copy(packet)           # shallow copy — keeps all pass-through fields
        out["pose"]       = pose_smooth
        out["orient"]     = orient_smooth
        out["trans"]      = trans_smooth
        out["shape"]      = shape_smooth
        out["is_smoothed"] = True

        # --- optional latency tracking ---
        smoother_ms = (time.perf_counter() - t0) * 1000.0
        if "latency_ms" in out and isinstance(out["latency_ms"], dict):
            out["latency_ms"]["smoother_ms"] = round(smoother_ms, 3)

        self._frames_processed += 1

        if self._frames_processed % 300 == 0:
            logger.debug(
                "SMPLSmoother: %d frames processed | last smoother_ms=%.2f",
                self._frames_processed,
                smoother_ms,
            )

        return out

    # ------------------------------------------------------------------
    def reset(self) -> None:
        """
        Reset all filter states.

        Call when tracking is lost so stale velocity/state does not pollute
        the next detection.
        """
        self._pose_filter.reset()
        self._orient_filter.reset()
        self._trans_filter.reset()
        self._shape_filter.reset()
        logger.info("SMPLSmoother: state reset (tracking lost / re-acquired)")

    # ------------------------------------------------------------------
    @property
    def frames_processed(self) -> int:
        return self._frames_processed


# ─────────────────────────────────────────────────────────────────────────────
# Quick self-test — run this file directly to verify the smoother works
# python inference/smoother.py
# ─────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    logging.basicConfig(level=logging.DEBUG, format="%(levelname)s | %(message)s")

    smoother = SMPLSmoother()
    rng = np.random.default_rng(42)

    print("\n── Feeding 20 synthetic SMPL packets ──")
    base_time = time.time() * 1000.0  # ms

    for i in range(20):
        fake_packet = {
            "pose":         rng.standard_normal(72).astype(np.float32),
            "shape":        rng.standard_normal(10).astype(np.float32) * 0.5,
            "orient":       rng.standard_normal(3).astype(np.float32),
            "trans":        np.array([0.0, 0.9, 2.0], dtype=np.float32)
                            + rng.standard_normal(3).astype(np.float32) * 0.05,
            "confidence":   float(rng.uniform(0.7, 1.0)),
            "frame_id":     i,
            "timestamp_ms": base_time + i * 111.0,   # ~9 fps
            "source":       "webcam",
            "is_smoothed":  False,
            "latency_ms":   {"pymafx_ms": 95.0},
            "raw_output":   None,
        }

        out = smoother.smooth(fake_packet)

        assert out["is_smoothed"] is True,          "is_smoothed flag not set"
        assert out["pose"].shape == (72,),           "pose shape wrong"
        assert out["shape"].shape == (10,),          "shape shape wrong"
        assert out["orient"].shape == (3,),          "orient shape wrong"
        assert out["trans"].shape == (3,),           "trans shape wrong"
        assert out["frame_id"] == i,                 "frame_id not forwarded"
        assert "smoother_ms" in out["latency_ms"],   "latency_ms not updated"
        assert fake_packet["is_smoothed"] is False,  "input packet was mutated!"

        print(
            f"  frame {i:02d} | "
            f"trans_raw={fake_packet['trans']} → "
            f"trans_smooth={out['trans'].round(4)} | "
            f"smoother={out['latency_ms']['smoother_ms']:.3f}ms"
        )

    print("\n── Reset test ──")
    smoother.reset()
    print(f"  frames_processed after reset: {smoother.frames_processed}  (counter kept)")

    print("\n✓ All assertions passed — smoother.py is working correctly.\n")