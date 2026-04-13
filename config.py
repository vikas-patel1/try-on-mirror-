"""
config.py

Single source of truth for all tunable values in the CV pipeline.
Every module imports from here — never hardcode values in individual files.

Rule: only values that have actual code using them live here.
New values get added as new modules are written.
"""

# ── Camera ──────────────────────────────────────────────────────────
CAMERA_INDEX        = 0       # 0 = default webcam, 1 = external webcam
CAMERA_WIDTH        = 800       # actual resolution your camera delivers
CAMERA_HEIGHT       = 600
CAMERA_FPS          = 30

# ── Queue ───────────────────────────────────────────────────────────
QUEUE_MAXSIZE       = 2         # drop-oldest strategy — never grow unbounded

# ── YOLO Detection ──────────────────────────────────────────────────
YOLO_MODEL_PATH         = "models/yolov8n.pt"
YOLO_CONFIDENCE         = 0.5   # minimum confidence to accept a detection
YOLO_DETECTION_INTERVAL = 5     # run YOLO every N frames, hold bbox in between
YOLO_INFER_WIDTH        = 320   # downscale for faster inference
YOLO_INFER_HEIGHT       = 240   # half of 800x600 aspect ratio
YOLO_PADDING_RATIO      = 0.2   # 20% padding around person bbox for PyMAF-X

# ── OSC Transport ────────────────────────────────────────────────────
OSC_HOST            = "127.0.0.1"   # localhost — change to UE5 machine IP if remote
OSC_PORT            = 8000          # UE5 listens on this port
OSC_FPS             = 30            # send rate to UE5
OSC_INTERP_THRESHOLD_MS = 50        # if last PyMAF-X update > 50ms ago, interpolate