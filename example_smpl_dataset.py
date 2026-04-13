"""
example_smpl_dataset.py
-----------------------
Example SMPL parameter dataset for Unreal Engine 5 developer evaluation.

This file contains:
  1. Example SMPL packets (what the CV layer sends in production)
  2. A description of each pose
  3. The OSC schema the UE5 team must implement
  4. A live OSC sender they can run to test their UE5 integration

Usage:
  python example_smpl_dataset.py --mode static    # print one pose as JSON
  python example_smpl_dataset.py --mode stream    # stream all poses via OSC
  python example_smpl_dataset.py --mode loop      # loop poses forever via OSC

Requirements:
  pip install python-osc numpy

Author: CV Layer Team
"""

import numpy as np
import json
import time
import argparse

# ── SMPL Parameter Description ────────────────────────────────────────────────
"""
SMPL Parameters — What Each Value Means
----------------------------------------

pose (72 floats):
  24 joints × 3 values each (axis-angle rotation)
  Joint order:
    0:  Pelvis (root)          1:  Left Hip
    2:  Right Hip              3:  Spine 1
    4:  Left Knee              5:  Right Knee
    6:  Spine 2                7:  Left Ankle
    8:  Right Ankle            9:  Spine 3
    10: Left Foot              11: Right Foot
    12: Neck                   13: Left Collar
    14: Right Collar           15: Head
    16: Left Shoulder          17: Right Shoulder
    18: Left Elbow             19: Right Elbow
    20: Left Wrist             21: Right Wrist
    22: Left Hand              23: Right Hand

  Each joint has 3 values = axis-angle rotation vector
  Magnitude = angle in radians
  Direction = rotation axis

shape (10 floats):
  Body shape beta parameters
  Controls body proportions (height, weight, limb length)
  Range typically -3 to +3
  0 = average body shape

orient (3 floats):
  Global root orientation (pelvis)
  Axis-angle: direction=rotation axis, magnitude=angle in radians
  Controls which way the person faces

trans (3 floats):
  Body translation in 3D space
  [x, y, z] in metres
  x = left/right
  y = up/down
  z = depth (distance from camera)
"""

# ── Pose Library ──────────────────────────────────────────────────────────────

def make_zero_pose():
    """T-pose — all joints at rest, arms out."""
    return np.zeros(72, dtype=np.float32)

def make_neutral_stand():
    """Natural standing pose — arms slightly down from T-pose."""
    pose = np.zeros(72, dtype=np.float32)
    # Left shoulder — rotate down slightly
    pose[16*3:16*3+3] = [0.0, 0.0,  0.4]
    # Right shoulder — rotate down slightly
    pose[17*3:17*3+3] = [0.0, 0.0, -0.4]
    # Left elbow — slight bend
    pose[18*3:18*3+3] = [0.0, -0.2, 0.0]
    # Right elbow — slight bend
    pose[19*3:19*3+3] = [0.0,  0.2, 0.0]
    # Spine — very slight forward lean
    pose[6*3:6*3+3]   = [0.05, 0.0, 0.0]
    return pose

def make_arms_raised():
    """Arms raised — like measuring shoulder width."""
    pose = np.zeros(72, dtype=np.float32)
    # Left shoulder — raise up
    pose[16*3:16*3+3] = [0.0, 0.0,  1.2]
    # Right shoulder — raise up
    pose[17*3:17*3+3] = [0.0, 0.0, -1.2]
    # Left elbow — slight bend
    pose[18*3:18*3+3] = [0.0, -0.3, 0.0]
    # Right elbow — slight bend
    pose[19*3:19*3+3] = [0.0,  0.3, 0.0]
    return pose

def make_arms_forward():
    """Arms reaching forward — like checking jacket sleeves."""
    pose = np.zeros(72, dtype=np.float32)
    # Left shoulder — forward
    pose[16*3:16*3+3] = [-1.2, 0.0, 0.3]
    # Right shoulder — forward
    pose[17*3:17*3+3] = [-1.2, 0.0, -0.3]
    # Left elbow — extended
    pose[18*3:18*3+3] = [0.0, -0.1, 0.0]
    # Right elbow — extended
    pose[19*3:19*3+3] = [0.0,  0.1, 0.0]
    return pose

def make_turn_left():
    """Person turning body left — shows garment from side."""
    pose = make_neutral_stand()
    return pose

def make_turn_right():
    """Person turning body right."""
    pose = make_neutral_stand()
    return pose

def make_slight_squat():
    """Slight squat — tests garment deformation at hips/knees."""
    pose = np.zeros(72, dtype=np.float32)
    # Hips — flex forward
    pose[1*3:1*3+3] = [0.3, 0.0, 0.15]   # left hip
    pose[2*3:2*3+3] = [0.3, 0.0, -0.15]  # right hip
    # Knees — bend
    pose[4*3:4*3+3] = [-0.5, 0.0, 0.0]   # left knee
    pose[5*3:5*3+3] = [-0.5, 0.0, 0.0]   # right knee
    # Spine — lean forward slightly
    pose[3*3:3*3+3] = [0.15, 0.0, 0.0]
    pose[6*3:6*3+3] = [0.15, 0.0, 0.0]
    # Arms — balance out
    pose[16*3:16*3+3] = [0.3, 0.0,  0.5]
    pose[17*3:17*3+3] = [0.3, 0.0, -0.5]
    return pose

# ── Shape Profiles ─────────────────────────────────────────────────────────────

def shape_average():
    """Average body shape — all betas at zero."""
    return np.zeros(10, dtype=np.float32)

def shape_tall_slim():
    """Tall slim body type."""
    shape = np.zeros(10, dtype=np.float32)
    shape[0] =  1.5   # taller
    shape[1] = -1.2   # slimmer
    shape[2] =  0.3
    return shape

def shape_average_build():
    """Average build with slight muscle."""
    shape = np.zeros(10, dtype=np.float32)
    shape[0] =  0.3
    shape[1] =  0.5
    shape[2] = -0.2
    return shape

# ── Orient Profiles ───────────────────────────────────────────────────────────

def orient_facing_camera():
    """Person facing camera directly."""
    # Standard SMPL Y-up: rotate -90deg around X to face camera
    return np.array([-1.5708, 0.0, 0.0], dtype=np.float32)

def orient_facing_left():
    """Person facing left (from camera perspective)."""
    return np.array([-1.5708, 0.0,  1.0], dtype=np.float32)

def orient_facing_right():
    """Person facing right (from camera perspective)."""
    return np.array([-1.5708, 0.0, -1.0], dtype=np.float32)

def orient_facing_away():
    """Person facing away — shows garment back."""
    return np.array([-1.5708, 0.0,  3.14], dtype=np.float32)

# ── Build Dataset ─────────────────────────────────────────────────────────────

POSES = [
    {
        'name':        'T-Pose',
        'description': 'Reference T-pose. All joints at zero. Use for rigging verification.',
        'duration_s':  3.0,
        'pose':        make_zero_pose(),
        'shape':       shape_average(),
        'orient':      orient_facing_camera(),
        'trans':       np.array([0.0, 0.0, 2.5], dtype=np.float32),
        'confidence':  1.0,
    },
    {
        'name':        'Natural Stand — Facing Camera',
        'description': 'Relaxed standing pose facing camera. Primary try-on view.',
        'duration_s':  4.0,
        'pose':        make_neutral_stand(),
        'shape':       shape_average(),
        'orient':      orient_facing_camera(),
        'trans':       np.array([0.0, 0.0, 2.5], dtype=np.float32),
        'confidence':  0.97,
    },
    {
        'name':        'Arms Raised',
        'description': 'Arms raised horizontally. Tests garment deformation at underarms and shoulders.',
        'duration_s':  3.0,
        'pose':        make_arms_raised(),
        'shape':       shape_average(),
        'orient':      orient_facing_camera(),
        'trans':       np.array([0.0, 0.0, 2.5], dtype=np.float32),
        'confidence':  0.95,
    },
    {
        'name':        'Arms Forward',
        'description': 'Arms reaching forward. Tests sleeve length and shoulder seam.',
        'duration_s':  3.0,
        'pose':        make_arms_forward(),
        'shape':       shape_average(),
        'orient':      orient_facing_camera(),
        'trans':       np.array([0.0, 0.0, 2.5], dtype=np.float32),
        'confidence':  0.94,
    },
    {
        'name':        'Turn Left',
        'description': 'Body turned left ~45 degrees. Shows garment side profile.',
        'duration_s':  3.0,
        'pose':        make_turn_left(),
        'shape':       shape_average(),
        'orient':      orient_facing_left(),
        'trans':       np.array([0.0, 0.0, 2.5], dtype=np.float32),
        'confidence':  0.93,
    },
    {
        'name':        'Turn Right',
        'description': 'Body turned right ~45 degrees. Shows garment opposite side.',
        'duration_s':  3.0,
        'pose':        make_turn_right(),
        'shape':       shape_average(),
        'orient':      orient_facing_right(),
        'trans':       np.array([0.0, 0.0, 2.5], dtype=np.float32),
        'confidence':  0.93,
    },
    {
        'name':        'Facing Away',
        'description': 'Person facing away from camera. Tests garment back view.',
        'duration_s':  3.0,
        'pose':        make_neutral_stand(),
        'shape':       shape_average(),
        'orient':      orient_facing_away(),
        'trans':       np.array([0.0, 0.0, 2.5], dtype=np.float32),
        'confidence':  0.91,
    },
    {
        'name':        'Slight Squat',
        'description': 'Slight squat position. Tests garment deformation at hips and knees.',
        'duration_s':  3.0,
        'pose':        make_slight_squat(),
        'shape':       shape_average(),
        'orient':      orient_facing_camera(),
        'trans':       np.array([0.0, -0.1, 2.5], dtype=np.float32),
        'confidence':  0.89,
    },
    {
        'name':        'Tall Slim Body Shape',
        'description': 'Same neutral stand with tall slim body shape betas. Tests garment scaling.',
        'duration_s':  4.0,
        'pose':        make_neutral_stand(),
        'shape':       shape_tall_slim(),
        'orient':      orient_facing_camera(),
        'trans':       np.array([0.0, 0.0, 2.5], dtype=np.float32),
        'confidence':  0.97,
    },
    {
        'name':        'Average Build Body Shape',
        'description': 'Same neutral stand with average build shape betas.',
        'duration_s':  4.0,
        'pose':        make_neutral_stand(),
        'shape':       shape_average_build(),
        'orient':      orient_facing_camera(),
        'trans':       np.array([0.0, 0.0, 2.5], dtype=np.float32),
        'confidence':  0.97,
    },
]

# ── Serialise To JSON ─────────────────────────────────────────────────────────

def to_json(poses):
    out = []
    for p in poses:
        out.append({
            'name':        p['name'],
            'description': p['description'],
            'duration_s':  p['duration_s'],
            'pose':        p['pose'].tolist(),
            'shape':       p['shape'].tolist(),
            'orient':      p['orient'].tolist(),
            'trans':       p['trans'].tolist(),
            'confidence':  p['confidence'],
        })
    return json.dumps(out, indent=2)

# ── OSC Sender ────────────────────────────────────────────────────────────────

OSC_SCHEMA = """
OSC Schema — What UE5 Must Receive
====================================
Protocol:  UDP
Port:      8000
Host:      127.0.0.1 (localhost) or IP of UE5 machine

All messages sent as a single OSC bundle per frame at 30fps.

Address         Type            Description
-------         ----            -----------
/smpl/pose      float × 72      Body pose — 24 joints × 3 axis-angle values
/smpl/shape     float × 10      Body shape beta parameters
/smpl/orient    float × 3       Global root orientation (axis-angle)
/smpl/trans     float × 3       Body translation [x, y, z] in metres
/smpl/meta      float × 3       [timestamp_ms, confidence (0-1), person_id]

Coordinate system: SMPL (Y-up, right-handed)
UE5 team must handle conversion to UE5 (Z-up, left-handed)

Joint order for /smpl/pose (24 joints × 3 = 72 floats):
  Joint 0:  Pelvis       Joint 8:  Right Ankle   Joint 16: Left Shoulder
  Joint 1:  Left Hip     Joint 9:  Spine 3        Joint 17: Right Shoulder
  Joint 2:  Right Hip    Joint 10: Left Foot      Joint 18: Left Elbow
  Joint 3:  Spine 1      Joint 11: Right Foot     Joint 19: Right Elbow
  Joint 4:  Left Knee    Joint 12: Neck           Joint 20: Left Wrist
  Joint 5:  Right Knee   Joint 13: Left Collar    Joint 21: Right Wrist
  Joint 6:  Spine 2      Joint 14: Right Collar   Joint 22: Left Hand
  Joint 7:  Left Ankle   Joint 15: Head           Joint 23: Right Hand
"""

def send_osc(host='127.0.0.1', port=8000, loop=False):
    """Stream example poses via OSC to UE5."""
    try:
        from pythonosc import udp_client, osc_bundle_builder, osc_message_builder
    except ImportError:
        print('ERROR: python-osc not installed.')
        print('Run: pip install python-osc')
        return

    client = udp_client.SimpleUDPClient(host, port)
    fps = 30
    frame_time = 1.0 / fps

    print(f'Streaming to {host}:{port} at {fps}fps')
    print('Press Ctrl+C to stop\n')

    def send_pose(pose_data, frame_id):
        bundle = osc_bundle_builder.OscBundleBuilder(
            osc_bundle_builder.IMMEDIATELY
        )

        def add_msg(address, values):
            msg = osc_message_builder.OscMessageBuilder(address=address)
            for v in values:
                msg.add_arg(float(v))
            bundle.add_content(msg.build())

        add_msg('/smpl/pose',   pose_data['pose'].tolist())
        add_msg('/smpl/shape',  pose_data['shape'].tolist())
        add_msg('/smpl/orient', pose_data['orient'].tolist())
        add_msg('/smpl/trans',  pose_data['trans'].tolist())
        add_msg('/smpl/meta',   [time.time() * 1000,
                                  pose_data['confidence'],
                                  0.0])  # person_id=0

        client.send(bundle.build())

    def run_once():
        frame_id = 0
        for pose_data in POSES:
            print(f'  Pose: {pose_data["name"]}')
            t_end = time.time() + pose_data['duration_s']
            while time.time() < t_end:
                t0 = time.time()
                send_pose(pose_data, frame_id)
                frame_id += 1
                elapsed = time.time() - t0
                sleep_time = frame_time - elapsed
                if sleep_time > 0:
                    time.sleep(sleep_time)

    try:
        if loop:
            iteration = 0
            while True:
                print(f'\n--- Loop {iteration + 1} ---')
                run_once()
                iteration += 1
        else:
            run_once()
            print('\nDone.')
    except KeyboardInterrupt:
        print('\nStopped.')

# ── Main ──────────────────────────────────────────────────────────────────────

if __name__ == '__main__':
    parser = argparse.ArgumentParser(
        description='SMPL example dataset for UE5 developer evaluation'
    )
    parser.add_argument('--mode', choices=['static', 'stream', 'loop'],
                        default='static',
                        help='static=print JSON, stream=send once, loop=send forever')
    parser.add_argument('--host', default='127.0.0.1',
                        help='UE5 machine IP (default: 127.0.0.1)')
    parser.add_argument('--port', type=int, default=8000,
                        help='OSC port (default: 8000)')
    args = parser.parse_args()

    if args.mode == 'static':
        print('=== OSC Schema ===')
        print(OSC_SCHEMA)
        print('\n=== Example Dataset (JSON) ===')
        print(to_json(POSES))

    elif args.mode == 'stream':
        print(OSC_SCHEMA)
        send_osc(host=args.host, port=args.port, loop=False)

    elif args.mode == 'loop':
        print(OSC_SCHEMA)
        send_osc(host=args.host, port=args.port, loop=True)