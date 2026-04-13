"""
motion_smpl_dataset.py
----------------------
Continuous slow-motion SMPL stream for Unreal Engine 5 joint testing.

Replaces the static pose dataset with a looping animation that smoothly
interpolates through keyframes covering all 24 SMPL joints.  The character
never snaps — every transition is a slow, sine-eased blend so the UE5 team
can watch each joint move individually and verify skinning / rigging.

Sequence overview (one full loop ≈ 54 seconds):
  Phase 1  — Full-body warm-up  : T-pose → neutral stand          (4 s)
  Phase 2  — Spine wave         : spine1/2/3 flex & lateral bend  (6 s)
  Phase 3  — Head & neck        : neck tilt / head nod & turn     (6 s)
  Phase 4  — Shoulders          : raise / lower / roll            (6 s)
  Phase 5  — Elbows & wrists    : bend elbow, rotate wrist        (6 s)
  Phase 6  — Hands              : hand curl / open                (4 s)
  Phase 7  — Hip swing          : left-right hip sway             (6 s)
  Phase 8  — Knees & ankles     : deep squat → stand              (6 s)
  Phase 9  — Feet               : ankle flex / toe point          (4 s)
  Phase 10 — Global turn        : full 360° orient rotation       (6 s)
  (then seamlessly back to Phase 1)

Usage:
  python motion_smpl_dataset.py                        # loop forever (default)
  python motion_smpl_dataset.py --fps 30               # set frame rate
  python motion_smpl_dataset.py --host 192.168.1.x     # remote UE5 machine
  python motion_smpl_dataset.py --port 8000
  python motion_smpl_dataset.py --preview              # print joint values, no OSC

Press Ctrl+C to stop cleanly.

Requirements:
  pip install python-osc numpy
"""

import numpy as np
import time
import argparse
import math
import sys

# ── SMPL Constants ────────────────────────────────────────────────────────────

JOINT_NAMES = [
    "Pelvis",        # 0
    "Left Hip",      # 1
    "Right Hip",     # 2
    "Spine 1",       # 3
    "Left Knee",     # 4
    "Right Knee",    # 5
    "Spine 2",       # 6
    "Left Ankle",    # 7
    "Right Ankle",   # 8
    "Spine 3",       # 9
    "Left Foot",     # 10
    "Right Foot",    # 11
    "Neck",          # 12
    "Left Collar",   # 13
    "Right Collar",  # 14
    "Head",          # 15
    "Left Shoulder", # 16
    "Right Shoulder",# 17
    "Left Elbow",    # 18
    "Right Elbow",   # 19
    "Left Wrist",    # 20
    "Right Wrist",   # 21
    "Left Hand",     # 22
    "Right Hand",    # 23
]

# Average body shape — constant throughout
SHAPE_NEUTRAL = np.zeros(10, dtype=np.float32)

# SMPL Y-up convention: rotate -90 deg around X to face camera
ORIENT_FACING = np.array([-1.5708, 0.0, 0.0], dtype=np.float32)

# Centred at 2.5 m from camera
TRANS_CENTRE = np.array([0.0, 0.0, 2.5], dtype=np.float32)

# ── Easing & Helpers ──────────────────────────────────────────────────────────

def ease_inout(t: float) -> float:
    """Smoothstep — removes snap at boundaries."""
    t = max(0.0, min(1.0, t))
    return t * t * (3.0 - 2.0 * t)

def sine_wave(t: float, period: float = 1.0, phase: float = 0.0) -> float:
    """Oscillates between -1 and +1."""
    return math.sin(2.0 * math.pi * (t / period + phase))

def lerp_pose(a: np.ndarray, b: np.ndarray, t: float) -> np.ndarray:
    alpha = ease_inout(t)
    return (1.0 - alpha) * a + alpha * b

# ── Base Poses ────────────────────────────────────────────────────────────────

def zero_pose() -> np.ndarray:
    return np.zeros(72, dtype=np.float32)

def neutral_stand() -> np.ndarray:
    p = zero_pose()
    p[16*3:16*3+3] = [0.0, 0.0,  0.4]   # L shoulder slightly down
    p[17*3:17*3+3] = [0.0, 0.0, -0.4]   # R shoulder slightly down
    p[18*3:18*3+3] = [0.0, -0.15, 0.0]  # L elbow soft bend
    p[19*3:19*3+3] = [0.0,  0.15, 0.0]  # R elbow soft bend
    p[6*3:6*3+3]   = [0.05, 0.0, 0.0]   # spine2 natural lean
    return p

# ── Motion Phases ─────────────────────────────────────────────────────────────
# Each function receives t in [0, 1] and returns (pose_72, orient_3, trans_3).

def phase_warmup(t):
    """T-pose → neutral stand."""
    pose = lerp_pose(zero_pose(), neutral_stand(), t)
    return pose, ORIENT_FACING.copy(), TRANS_CENTRE.copy()


def phase_spine(t):
    """Spine 1/2/3: forward flex and lateral bend."""
    p = neutral_stand()
    flex    = 0.35 * sine_wave(t)
    lateral = 0.20 * sine_wave(t, phase=0.25)
    p[3*3:3*3+3]  = [flex * 0.50, lateral * 0.50, 0.0]   # Spine 1
    p[6*3:6*3+3]  = [flex * 0.35, lateral * 0.35, 0.0]   # Spine 2
    p[9*3:9*3+3]  = [flex * 0.15, lateral * 0.15, 0.0]   # Spine 3
    return p, ORIENT_FACING.copy(), TRANS_CENTRE.copy()


def phase_head_neck(t):
    """Neck (J12) and Head (J15): nod, tilt, turn."""
    p = neutral_stand()
    nod  =  0.40 * sine_wave(t)
    tilt =  0.25 * sine_wave(t, phase=0.33)
    turn =  0.35 * sine_wave(t, phase=0.67)
    p[12*3:12*3+3] = [nod * 0.5, tilt * 0.5, turn * 0.5]   # Neck
    p[15*3:15*3+3] = [nod * 0.5, tilt * 0.5, turn * 0.5]   # Head
    return p, ORIENT_FACING.copy(), TRANS_CENTRE.copy()


def phase_shoulders(t):
    """Collars (J13,14) and Shoulders (J16,17): raise, lower, forward roll."""
    p = neutral_stand()
    raise_v = 0.90 * sine_wave(t)
    roll    = 0.30 * sine_wave(t, phase=0.25)
    p[13*3:13*3+3] = [roll * 0.3, 0.0,  raise_v * 0.2]    # L collar
    p[14*3:14*3+3] = [roll * 0.3, 0.0, -raise_v * 0.2]    # R collar
    p[16*3:16*3+3] = [roll,       0.0,  raise_v + 0.4]     # L shoulder
    p[17*3:17*3+3] = [roll,       0.0, -(raise_v + 0.4)]   # R shoulder
    return p, ORIENT_FACING.copy(), TRANS_CENTRE.copy()


def phase_elbows_wrists(t):
    """Elbows (J18,19): flex. Wrists (J20,21): pronate/supinate."""
    p = neutral_stand()
    bend    = 1.2 * (0.5 - 0.5 * math.cos(2 * math.pi * t))  # 0 → 1.2 → 0
    pronate = 1.2 * sine_wave(t)
    p[16*3:16*3+3] = [0.0, 0.0,  0.8]        # arms out for visibility
    p[17*3:17*3+3] = [0.0, 0.0, -0.8]
    p[18*3:18*3+3] = [0.0, -bend,     0.0]   # L elbow bend
    p[19*3:19*3+3] = [0.0,  bend,     0.0]   # R elbow bend
    p[20*3:20*3+3] = [ pronate, 0.0, 0.0]    # L wrist
    p[21*3:21*3+3] = [-pronate, 0.0, 0.0]    # R wrist
    return p, ORIENT_FACING.copy(), TRANS_CENTRE.copy()


def phase_hands(t):
    """Hands (J22,23): curl and open."""
    p = neutral_stand()
    p[16*3:16*3+3] = [0.0, 0.0,  0.8]    # arms out
    p[17*3:17*3+3] = [0.0, 0.0, -0.8]
    p[18*3:18*3+3] = [0.0, -0.9, 0.0]    # elbows bent
    p[19*3:19*3+3] = [0.0,  0.9, 0.0]
    curl = 0.6 * sine_wave(t)
    p[22*3:22*3+3] = [curl,  curl * 0.3, 0.0]   # L hand
    p[23*3:23*3+3] = [curl, -curl * 0.3, 0.0]   # R hand
    return p, ORIENT_FACING.copy(), TRANS_CENTRE.copy()


def phase_hips(t):
    """Hips (J1,2): lateral sway."""
    p = neutral_stand()
    sway = 0.30 * sine_wave(t)
    flex = 0.15 * sine_wave(t, phase=0.25)
    p[1*3:1*3+3] = [flex, 0.0, sway]         # L hip
    p[2*3:2*3+3] = [flex, 0.0, sway]         # R hip (symmetric sway)
    p[6*3:6*3+3] = [0.0,  0.0, -sway * 0.5]  # spine counter-rotation
    trans = TRANS_CENTRE.copy()
    trans[0] = sway * 0.15                    # body drifts with hips
    return p, ORIENT_FACING.copy(), trans


def phase_knees_ankles(t):
    """Knees (J4,5) and Ankles (J7,8): deep squat and rise."""
    p = neutral_stand()
    s = 0.85 * (0.5 - 0.5 * math.cos(2 * math.pi * t))   # 0 → 0.85 → 0
    p[1*3:1*3+3] = [ s * 0.45, 0.0,  0.12]   # L hip flex
    p[2*3:2*3+3] = [ s * 0.45, 0.0, -0.12]   # R hip flex
    p[4*3:4*3+3] = [-s * 1.20, 0.0,  0.0]    # L knee bend
    p[5*3:5*3+3] = [-s * 1.20, 0.0,  0.0]    # R knee bend
    p[7*3:7*3+3] = [ s * 0.50, 0.0,  0.0]    # L ankle dorsiflexion
    p[8*3:8*3+3] = [ s * 0.50, 0.0,  0.0]    # R ankle dorsiflexion
    p[3*3:3*3+3] = [ s * 0.20, 0.0,  0.0]    # Spine 1 lean
    p[6*3:6*3+3] = [ s * 0.15, 0.0,  0.0]    # Spine 2 lean
    trans = TRANS_CENTRE.copy()
    trans[1] = -s * 0.25                      # body drops
    return p, ORIENT_FACING.copy(), trans


def phase_feet(t):
    """Feet (J10,11): plantarflex and toe point."""
    p = neutral_stand()
    point = 0.45 * sine_wave(t)
    p[10*3:10*3+3] = [point,        0.0, 0.0]   # L foot
    p[11*3:11*3+3] = [point,        0.0, 0.0]   # R foot
    p[7*3:7*3+3]   = [-point * 0.3, 0.0, 0.0]   # L ankle compensate
    p[8*3:8*3+3]   = [-point * 0.3, 0.0, 0.0]   # R ankle compensate
    return p, ORIENT_FACING.copy(), TRANS_CENTRE.copy()


def phase_global_turn(t):
    """Full 360° root orientation — tests global orient pipeline."""
    p = neutral_stand()
    angle = 2.0 * math.pi * t
    orient = np.array([-1.5708, 0.0, angle], dtype=np.float32)
    return p, orient, TRANS_CENTRE.copy()


# ── Phase Schedule ─────────────────────────────────────────────────────────────

PHASES = [
    (phase_warmup,        4.0,  "Phase 1  — Warm-up : T-pose → Neutral Stand"),
    (phase_spine,         6.0,  "Phase 2  — Spine 1/2/3 : Flex & Lateral Bend"),
    (phase_head_neck,     6.0,  "Phase 3  — Neck & Head : Nod, Tilt, Turn"),
    (phase_shoulders,     6.0,  "Phase 4  — Collars & Shoulders : Raise & Roll"),
    (phase_elbows_wrists, 6.0,  "Phase 5  — Elbows : Bend  |  Wrists : Pronate"),
    (phase_hands,         4.0,  "Phase 6  — Hands : Curl & Open"),
    (phase_hips,          6.0,  "Phase 7  — Hips : Lateral Sway"),
    (phase_knees_ankles,  6.0,  "Phase 8  — Knees : Squat  |  Ankles : Dorsiflex"),
    (phase_feet,          4.0,  "Phase 9  — Feet : Plantarflex / Toe Point"),
    (phase_global_turn,   6.0,  "Phase 10 — Root Orient : Full 360° Turn"),
]

LOOP_DURATION_S = sum(d for _, d, _ in PHASES)

# ── OSC Schema ─────────────────────────────────────────────────────────────────

OSC_SCHEMA = f"""
OSC Schema — Continuous Motion Stream
======================================
Protocol : UDP
Port     : 8000  (override with --port)
Host     : 127.0.0.1  (override with --host)
Rate     : configurable fps (default 30)

All messages sent as a single OSC bundle per frame.

Address          Type          Description
-------          ----          -----------
/smpl/pose       float × 72   Body pose — 24 joints × 3 axis-angle values
/smpl/shape      float × 10   Body shape beta parameters
/smpl/orient     float × 3    Global root orientation (axis-angle)
/smpl/trans      float × 3    Body translation [x, y, z] in metres
/smpl/meta       float × 4    [timestamp_ms, confidence, person_id, loop_phase]

Coordinate system : SMPL (Y-up, right-handed)
UE5 team must convert to UE5 (Z-up, left-handed).

Joint order for /smpl/pose (24 joints × 3 = 72 floats):
  J00 Pelvis         J06 Spine 2       J12 Neck           J18 Left Elbow
  J01 Left Hip       J07 Left Ankle    J13 Left Collar    J19 Right Elbow
  J02 Right Hip      J08 Right Ankle   J14 Right Collar   J20 Left Wrist
  J03 Spine 1        J09 Spine 3       J15 Head           J21 Right Wrist
  J04 Left Knee      J10 Left Foot     J16 Left Shoulder  J22 Left Hand
  J05 Right Knee     J11 Right Foot    J17 Right Shoulder J23 Right Hand

Motion loop ≈ {LOOP_DURATION_S:.0f} s — all 24 joints exercised each loop.
Runs until you press Ctrl+C.
"""

# ── Motion Generator (infinite) ───────────────────────────────────────────────

def motion_generator(fps: int = 30):
    """
    Infinite generator. Yields one frame at a time:
      (pose_72, shape_10, orient_3, trans_3, phase_idx, phase_label)
    """
    while True:
        for phase_idx, (phase_fn, duration, label) in enumerate(PHASES):
            n_frames = max(1, int(duration * fps))
            for f in range(n_frames):
                t = f / max(1, n_frames - 1)      # 0.0 … 1.0
                pose, orient, trans = phase_fn(t)
                yield (
                    pose.astype(np.float32),
                    SHAPE_NEUTRAL.copy(),
                    orient.astype(np.float32),
                    trans.astype(np.float32),
                    phase_idx,
                    label,
                )

# ── OSC Send Loop ─────────────────────────────────────────────────────────────

def run_osc(host: str, port: int, fps: int):
    try:
        from pythonosc import udp_client, osc_bundle_builder, osc_message_builder
    except ImportError:
        print("ERROR: python-osc is not installed.")
        print("Run:   pip install python-osc")
        sys.exit(1)

    client       = udp_client.SimpleUDPClient(host, port)
    frame_period = 1.0 / fps
    gen          = motion_generator(fps)

    print(OSC_SCHEMA)
    print(f"Streaming to {host}:{port}  at {fps} fps")
    print("Press Ctrl+C to stop\n")

    current_phase = -1
    loop_num      = 0
    frame_idx     = 0

    try:
        while True:
            t0 = time.perf_counter()

            pose, shape, orient, trans, phase_idx, label = next(gen)

            if phase_idx == 0 and current_phase != 0:
                loop_num += 1
                print(f"\n══ Loop {loop_num} ══")
            if phase_idx != current_phase:
                current_phase = phase_idx
                print(f"  ▶  {label}")

            # Build OSC bundle ------------------------------------------------
            bundle = osc_bundle_builder.OscBundleBuilder(
                osc_bundle_builder.IMMEDIATELY
            )

            def add_msg(address, values):
                msg = osc_message_builder.OscMessageBuilder(address=address)
                for v in values:
                    msg.add_arg(float(v))
                bundle.add_content(msg.build())

            add_msg('/smpl/pose',   pose.tolist())
            add_msg('/smpl/shape',  shape.tolist())
            add_msg('/smpl/orient', orient.tolist())
            add_msg('/smpl/trans',  trans.tolist())
            add_msg('/smpl/meta',   [time.time() * 1000,
                                      1.0,            # confidence
                                      0.0,            # person_id
                                      float(phase_idx)])

            client.send(bundle.build())
            # -----------------------------------------------------------------

            frame_idx += 1
            elapsed = time.perf_counter() - t0
            sleep   = frame_period - elapsed
            if sleep > 0:
                time.sleep(sleep)

    except KeyboardInterrupt:
        print(f"\nStopped after {frame_idx} frames  ({frame_idx / fps:.1f} s).")

# ── Preview Mode (no OSC) ─────────────────────────────────────────────────────

def run_preview(fps: int):
    """Prints active joint angles to stdout — useful without a UE5 target."""
    gen           = motion_generator(fps)
    frame_period  = 1.0 / fps
    current_phase = -1
    frame_idx     = 0

    print("Preview mode — printing active joint angles (radians)")
    print("Press Ctrl+C to stop\n")

    try:
        while True:
            t0 = time.perf_counter()
            pose, shape, orient, trans, phase_idx, label = next(gen)

            if phase_idx != current_phase:
                current_phase = phase_idx
                print(f"\n▶  {label}")
                print(f"   {'Joint':<18}  X        Y        Z")
                print(f"   {'─'*50}")

            # Print every 15th frame so output stays readable
            if frame_idx % 15 == 0:
                for j in range(NUM_JOINTS := 24):
                    v = pose[j*3:j*3+3]
                    if np.any(np.abs(v) > 0.01):
                        print(f"   J{j:02d} {JOINT_NAMES[j]:<16}  "
                              f"{v[0]:+.3f}   {v[1]:+.3f}   {v[2]:+.3f}")

            frame_idx += 1
            elapsed = time.perf_counter() - t0
            sleep   = frame_period - elapsed
            if sleep > 0:
                time.sleep(sleep)

    except KeyboardInterrupt:
        print(f"\nStopped after {frame_idx} frames.")

# ── Entry Point ───────────────────────────────────────────────────────────────

if __name__ == '__main__':
    parser = argparse.ArgumentParser(
        description="Continuous slow-motion SMPL stream for UE5 joint testing"
    )
    parser.add_argument('--host',    default='127.0.0.1',
                        help='UE5 machine IP  (default: 127.0.0.1)')
    parser.add_argument('--port',    type=int, default=8000,
                        help='OSC UDP port    (default: 8000)')
    parser.add_argument('--fps',     type=int, default=30,
                        help='Frames per second (default: 30)')
    parser.add_argument('--preview', action='store_true',
                        help='Print joint angles only — no OSC required')
    args = parser.parse_args()

    if args.preview:
        run_preview(args.fps)
    else:
        run_osc(args.host, args.port, args.fps)