"""
main.py
─────────────────────────────────────────────────────────────────────────────
Virtual Try-On Mirror — CV Layer
Entry point. Creates queues, wires all three threads, manages lifecycle.

Threading Architecture
──────────────────────
  Thread 1  WebcamCapture      ~21fps  camera → Queue 1
  Thread 2  InferenceThread    8-10fps Queue 1 → detector → pymafx → smoother → Queue 2
  Thread 3  OSCSender          30fps   Queue 2 → interpolate → UE5
  Main      debug window       30fps   cv2.imshow must run on main thread (Windows)

Usage
─────
  python main.py                        # headless, no window
  python main.py --no-pymafx            # skip PyMAF-X, send zero SMPL packets
  python main.py --debug                # open debug window
  python main.py --no-pymafx --debug    # recommended first run
  Ctrl+C to stop cleanly.
─────────────────────────────────────────────────────────────────────────────
"""

import argparse
import logging
import queue
import sys
import threading
import time
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from config import (
    QUEUE_MAXSIZE, CAMERA_INDEX, CAMERA_WIDTH, CAMERA_HEIGHT, CAMERA_FPS,
    YOLO_MODEL_PATH, YOLO_CONFIDENCE, YOLO_DETECTION_INTERVAL, YOLO_PADDING_RATIO,
    OSC_HOST, OSC_PORT, OSC_FPS,
)
from capture.webcam       import WebcamCapture
from inference.detector   import PersonDetector
from inference.smoother   import SMPLSmoother
from transport.osc_sender import OSCSender

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] [%(name)s] %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger("Main")


# ── Shared debug state ────────────────────────────────────────────────────────

class _DebugState:
    def __init__(self):
        self.latest_frame  = None
        self.latest_bbox   = None
        self.latest_conf   = 0.0
        self.inference_fps = 0.0
        self.t2_frames     = 0
        self.t3_sent       = 0
        self.t3_interp     = 0
        self._itimes       = []

    def record_inference(self):
        now = time.perf_counter()
        self._itimes.append(now)
        self._itimes = [t for t in self._itimes if now - t < 2.0]
        if len(self._itimes) > 1:
            self.inference_fps = len(self._itimes) / (self._itimes[-1] - self._itimes[0] + 1e-6)


# ── Thread 2 ──────────────────────────────────────────────────────────────────

class InferenceThread:
    def __init__(self, frame_queue, smpl_queue, use_pymafx, debug_state):
        self._fq   = frame_queue
        self._sq   = smpl_queue
        self._pymafx_on = use_pymafx
        self._dbg  = debug_state
        self._stop = threading.Event()
        self._detector = PersonDetector(
            model_path=YOLO_MODEL_PATH,
            confidence_threshold=YOLO_CONFIDENCE,
            detection_interval=YOLO_DETECTION_INTERVAL,
            padding_ratio=YOLO_PADDING_RATIO,
        )
        self._smoother = SMPLSmoother()
        self._pymafx   = None
        self._n_frames = 0
        self._n_miss   = 0
        self._n_err    = 0
        self._last_smpl = None
        self._thread = threading.Thread(target=self._run, name="InferenceThread", daemon=True)

    def start(self):
        logger.info("Loading detector...")
        self._detector.load()
        logger.info("Detector ready")
        if self._pymafx_on:
            logger.info("Loading PyMAF-X...")
            from inference.pymafX import PyMAFXWrapper
            self._pymafx = PyMAFXWrapper(mode='body_only', precision='fp32')
            self._pymafx.load()
            self._pymafx.warmup()
            logger.info("PyMAF-X ready")
        else:
            logger.warning("PyMAF-X disabled — zero SMPL packets")
        self._thread.start()
        logger.info("InferenceThread started")

    def stop(self):  self._stop.set()
    def join(self, timeout=5.0): self._thread.join(timeout=timeout)

    @property
    def frames_processed(self): return self._n_frames

    def _run(self):
        while not self._stop.is_set():
            try:
                fp = self._fq.get(timeout=1.0)
            except queue.Empty:
                continue

            if self._dbg:
                self._dbg.latest_frame = fp["frame"]

            try:
                det = self._detector.detect(fp)
            except Exception as e:
                logger.error("Detector: %s", e)
                continue

            if det["bbox"] is None:
                self._n_miss += 1
                if self._dbg:
                    self._dbg.latest_bbox = None
                    self._dbg.latest_conf = 0.0
                if self._last_smpl:
                    held = dict(self._last_smpl)
                    held["confidence"]   = 0.0
                    held["timestamp_ms"] = time.time() * 1000.0
                    self._push(held)
                self._n_frames += 1
                continue

            if self._dbg:
                self._dbg.latest_bbox = det["bbox"]
                self._dbg.latest_conf = float(det["confidence"] or 0.0)
                self._dbg.record_inference()

            if self._pymafx_on:
                try:
                    pkt = self._pymafx.infer(det)
                except Exception as e:
                    logger.error("PyMAF-X frame %d: %s", self._n_frames, e)
                    self._n_err += 1
                    if self._last_smpl: self._push(self._last_smpl)
                    self._n_frames += 1
                    continue
            else:
                pkt = {
                    "pose":  np.zeros(72, dtype=np.float32),
                    "shape": np.zeros(10, dtype=np.float32),
                    "orient":np.zeros(3,  dtype=np.float32),
                    "trans": np.array([0.0, 0.9, 2.0], dtype=np.float32),
                    "confidence":   float(det.get("confidence") or 0.0),
                    "frame_id":     det.get("frame_id", 0),
                    "timestamp_ms": det.get("timestamp_ms", time.time()*1000.0),
                    "source":       det.get("source", "webcam"),
                    "is_smoothed":  False,
                    "latency_ms":   {},
                    "raw_output":   None,
                }

            try:
                pkt = self._smoother.smooth(pkt)
            except Exception as e:
                logger.error("Smoother: %s", e)
                pkt["is_smoothed"] = False

            self._last_smpl = pkt
            self._push(pkt)
            self._n_frames += 1

            if self._n_frames % 100 == 0:
                logger.info("InferenceThread: %d frames | %d miss | %d err",
                            self._n_frames, self._n_miss, self._n_err)

        logger.info("InferenceThread stopped | frames=%d miss=%d err=%d",
                    self._n_frames, self._n_miss, self._n_err)

    def _push(self, pkt):
        try:
            self._sq.put_nowait(pkt)
        except queue.Full:
            try: self._sq.get_nowait()
            except queue.Empty: pass
            self._sq.put_nowait(pkt)


# ── Debug overlay drawing ─────────────────────────────────────────────────────

FONT = cv2.FONT_HERSHEY_SIMPLEX

def _txt(img, text, pos, scale=0.55, col=(255,255,255), pad=4):
    (tw, th), bl = cv2.getTextSize(text, FONT, scale, 1)
    x, y = pos
    cv2.rectangle(img, (x-pad, y-th-pad), (x+tw+pad, y+bl+pad), (40,40,40), cv2.FILLED)
    cv2.putText(img, text, (x, y), FONT, scale, col, 1, cv2.LINE_AA)

def _ccol(c):
    return (0,220,80) if c>=0.75 else (0,210,255) if c>=0.4 else (0,50,220)

def draw_debug(frame_rgb, state, cam_fps):
    img = cv2.cvtColor(frame_rgb, cv2.COLOR_RGB2BGR)
    h, w = img.shape[:2]

    if state.latest_bbox is not None:
        x1,y1,x2,y2 = [int(v) for v in state.latest_bbox]
        col = _ccol(state.latest_conf)
        cv2.rectangle(img, (x1,y1), (x2,y2), col, 2)
        k = 18
        for px,py,dx,dy in [(x1,y1,1,1),(x2,y1,-1,1),(x1,y2,1,-1),(x2,y2,-1,-1)]:
            cv2.line(img,(px,py),(px+dx*k,py),col,3)
            cv2.line(img,(px,py),(px,py+dy*k),col,3)
        _txt(img, f"PERSON  {state.latest_conf:.2f}", (x1, max(y1-8,14)), col=col)
    else:
        _txt(img, "NO PERSON DETECTED", (w//2-120, h//2), scale=0.7, col=(0,50,220))

    _txt(img, f"CAM   {cam_fps:5.1f} fps",        (10, 24), col=(255,255,255))
    _txt(img, f"INFER {state.inference_fps:4.1f} fps", (10, 52), col=(255,210,0))

    conf = state.latest_conf
    col  = _ccol(conf)
    lbl  = f"CONF  {conf:.2f}"
    (tw,_),_ = cv2.getTextSize(lbl, FONT, 0.55, 1)
    _txt(img, lbl, (w-tw-24, 24), col=col)
    bx,by,bw,bh = w-140,34,120,6
    cv2.rectangle(img,(bx,by),(bx+bw,by+bh),(40,40,40),cv2.FILLED)
    if conf>0: cv2.rectangle(img,(bx,by),(bx+int(bw*conf),by+bh),col,cv2.FILLED)

    cv2.rectangle(img,(0,h-32),(w,h),(40,40,40),cv2.FILLED)
    cv2.putText(img,
        f"T2={state.t2_frames}  T3_sent={state.t3_sent}  "
        f"T3_interp={state.t3_interp}  OSC→{OSC_HOST}:{OSC_PORT}",
        (10,h-10), FONT, 0.45, (255,255,255), 1, cv2.LINE_AA)

    return img


# ── Pipeline ──────────────────────────────────────────────────────────────────

class Pipeline:
    def __init__(self, use_pymafx=True, debug=False):
        self.q1      = queue.Queue(maxsize=QUEUE_MAXSIZE)
        self.q2      = queue.Queue(maxsize=QUEUE_MAXSIZE)
        self.debug   = debug
        self.dbg     = _DebugState() if debug else None
        self.webcam  = WebcamCapture(frame_queue=self.q1)
        self.inf     = InferenceThread(self.q1, self.q2, use_pymafx, self.dbg)
        self.sender  = OSCSender(smpl_queue=self.q2)

    def start(self):
        logger.info("="*60)
        logger.info("Virtual Try-On Mirror starting")
        logger.info("  OSC → %s:%d @ %dfps | debug=%s", OSC_HOST, OSC_PORT, OSC_FPS, self.debug)
        logger.info("="*60)
        self.inf.start()
        self.webcam.start()
        self.sender.start()

    def stop(self):
        logger.info("Shutting down...")
        self.webcam.stop()
        self.inf.stop()
        self.sender.stop()
        if hasattr(self.webcam, "join"): self.webcam.join()
        self.inf.join()
        self.sender.join()
        logger.info("Final | T2=%d T3_sent=%d T3_interp=%d Q1=%d Q2=%d",
            self.inf.frames_processed, self.sender.frames_sent,
            self.sender.frames_interpolated, self.q1.qsize(), self.q2.qsize())

    def run_forever(self):
        self.start()

        if self.debug:
            cv2.namedWindow("Try-On Mirror", cv2.WINDOW_NORMAL)
            cv2.resizeWindow("Try-On Mirror", 800, 600)
            fps_times = []
            try:
                while True:
                    now = time.perf_counter()
                    fps_times.append(now)
                    fps_times = [t for t in fps_times if now-t < 2.0]
                    cam_fps = (len(fps_times)/(fps_times[-1]-fps_times[0]+1e-6)
                               if len(fps_times)>1 else 0.0)

                    self.dbg.t2_frames = self.inf.frames_processed
                    self.dbg.t3_sent   = self.sender.frames_sent
                    self.dbg.t3_interp = self.sender.frames_interpolated

                    if self.dbg.latest_frame is not None:
                        cv2.imshow("Try-On Mirror", draw_debug(self.dbg.latest_frame, self.dbg, cam_fps))

                    if cv2.waitKey(1) & 0xFF in (ord("q"), ord("Q"), 27):
                        logger.info("Q pressed — stopping")
                        break

                    time.sleep(0.033)

            except KeyboardInterrupt:
                logger.info("Ctrl+C")
            finally:
                cv2.destroyAllWindows()
                self.stop()
        else:
            try:
                while True:
                    time.sleep(0.5)
            except KeyboardInterrupt:
                logger.info("Ctrl+C")
            finally:
                self.stop()


# ── Entry point ───────────────────────────────────────────────────────────────

if __name__ == "__main__":
    p = argparse.ArgumentParser(description="Virtual Try-On Mirror — CV Layer")
    p.add_argument("--no-pymafx", action="store_true")
    p.add_argument("--debug",     action="store_true")
    p.add_argument("--duration",  type=float, default=None)
    args = p.parse_args()

    pipeline = Pipeline(use_pymafx=not args.no_pymafx, debug=args.debug)

    if args.duration:
        pipeline.start()
        time.sleep(args.duration)
        pipeline.stop()
    else:
        pipeline.run_forever()