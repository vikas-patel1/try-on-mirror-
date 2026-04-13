"""
inference/pymafx.py
-------------------
PyMAF-X wrapper for Thread 2 inference.

Responsibilities:
  - Load PyMAF-X model once at startup
  - Accept detection packet from detector.py
  - Preprocess crop into model input
  - Run inference
  - Extract SMPL params from output
  - Return SMPL packet ready for smoother.py

Mode support:
  - 'body'      : body encoder only (~80-100ms, Phase 1)
  - 'full_body' : body + hands + face (~200ms, Phase 2)

Author: CV Layer
"""

import sys
import os
import time
import logging
import numpy as np
import torch
from torchvision import transforms

# ── Path setup ────────────────────────────────────────────────────────────────
# Must be added before any PyMAF-X imports
ROOT         = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PYMAFX_ROOT  = os.path.join(ROOT, 'third_party', 'pymafx')
sys.path.insert(0, PYMAFX_ROOT)

# PyMAF-X uses relative paths internally (e.g. 'data/smpl', 'configs/')
# We must set cwd to PYMAFX_ROOT so all internal relative paths resolve correctly
os.chdir(PYMAFX_ROOT)

# ── PyMAF-X imports ───────────────────────────────────────────────────────────
from core.cfgs import cfg, update_cfg
from models.pymaf_net import PyMAF
from utils.geometry import rotation_matrix_to_angle_axis

# ── Logging ───────────────────────────────────────────────────────────────────
logger = logging.getLogger(__name__)

# ── Constants ─────────────────────────────────────────────────────────────────
PYMAFX_CONFIG   = os.path.join(PYMAFX_ROOT, 'configs', 'pymafx_config.yaml')
SMPL_MEAN_PARAMS = os.path.join(PYMAFX_ROOT, 'data', 'smpl_mean_params.npz')
CHECKPOINT_PATH = os.path.join(PYMAFX_ROOT, 'data', 'pretrained_model',
                                'PyMAF-X_model_checkpoint_v1.1.pt')

# ImageNet normalization — standard for PyMAF-X
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD  = [0.229, 0.224, 0.225]

# Input size PyMAF-X expects
INPUT_SIZE = 224


class PyMAFXWrapper:
    """
    Clean wrapper around PyMAF-X for real-time inference.

    Usage:
        wrapper = PyMAFXWrapper(mode='body_only', precision='fp16')
        wrapper.load()
        wrapper.warmup()

        # In Thread 2 loop:
        smpl_packet = wrapper.infer(detection_packet)
    """

    def __init__(self,
                 mode='body_only',
                 precision='fp32'):
        """
        Args:
            mode      : 'body_only' (fast, Phase 1) or 'full_body' (accurate, Phase 2)
            precision : 'fp32' only — fp16 is incompatible with SMPL/MANO internal
                        ops which are hardcoded to Float32. Do not change.

        Note: N_ITER is locked to 3 — the checkpoint was trained with N_ITER=3
              and attention layer dimensions are baked into the weights.
              Changing N_ITER causes size mismatch errors.
        """
        self.mode      = mode
        self.precision = 'fp32'   # locked — SMPL/MANO ops require Float32
        self.n_iter    = 3        # locked — baked into checkpoint architecture
        self.model     = None
        self.is_ready  = False

        # Preprocessing pipeline
        self.preprocess = transforms.Compose([
            transforms.ToPILImage(),
            transforms.Resize((INPUT_SIZE, INPUT_SIZE)),
            transforms.ToTensor(),
            transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD)
        ])

        logger.info(f'PyMAFXWrapper created — mode={mode} '
                    f'precision={precision} n_iter={self.n_iter} (locked)')

    # ── Model Loading ──────────────────────────────────────────────────────────

    def load(self):
        """
        Load PyMAF-X model and weights. Call once at Thread 2 startup.
        Takes 10-15 seconds on first load.
        """
        logger.info('Loading PyMAF-X model...')
        t0 = time.time()

        # Load and patch config
        update_cfg(PYMAFX_CONFIG)
        self._apply_config_overrides()

        # Build model
        self.model = PyMAF(
            smpl_mean_params=SMPL_MEAN_PARAMS,
            device=torch.device('cuda'),
            is_train=False
        )

        # Load pretrained weights
        logger.info('Loading checkpoint...')
        checkpoint = torch.load(CHECKPOINT_PATH, map_location='cuda')
        missing, unexpected = self.model.load_state_dict(
            checkpoint['model'], strict=False
        )
        if missing:
            logger.warning(f'Missing keys: {len(missing)}')
        if unexpected:
            logger.warning(f'Unexpected keys: {len(unexpected)}')

        # Move to GPU
        self.model.cuda()

        # Apply precision
        if self.precision == 'fp16':
            try:
                self.model.half()
                logger.info('FP16 precision enabled')
            except Exception as e:
                logger.warning(f'FP16 failed, falling back to FP32: {e}')
                self.precision = 'fp32'

        # Set eval mode
        self.model.eval()

        elapsed = time.time() - t0
        logger.info(f'PyMAF-X loaded in {elapsed:.1f}s — '
                    f'mode={self.mode} precision={self.precision} '
                    f'n_iter={self.n_iter}')

    def _apply_config_overrides(self):
        """
        Apply runtime config overrides before model build.

        IMPORTANT: Always build in full_body mode — the checkpoint was trained
        in full_body mode and its feature dimensions are incompatible with
        body_only mode. We control which parts are ACTIVE via vis scores
        in _build_input_batch, not via cfg.TRAIN.BHF_MODE.
        """
        # Always full_body for checkpoint compatibility
        cfg.TRAIN.BHF_MODE = 'full_body'

        if self.mode == 'body_only':
            logger.info('Body-only mode — model built full_body for checkpoint '
                        'compatibility, hand/face vis set to 0.0 at inference')
        else:
            logger.info('Full-body mode — all encoders active')

        # Iteration count
        cfg.MODEL.PyMAF.N_ITER = self.n_iter
        logger.info(f'MAF iterations set to {self.n_iter}')

    # ── Warmup ────────────────────────────────────────────────────────────────

    def warmup(self, n_runs=3):
        """
        Run dummy inference to trigger CUDA JIT compilation.
        Call after load(), before processing live frames.
        First real frame will be fast after this.
        """
        logger.info(f'Warming up GPU ({n_runs} dummy runs)...')
        dummy_batch = self._make_dummy_batch()

        for i in range(n_runs):
            t0 = time.time()
            with torch.no_grad():
                _ = self.model(input_batch=dummy_batch)
            elapsed = (time.time() - t0) * 1000
            logger.info(f'  Warmup run {i+1}/{n_runs}: {elapsed:.1f}ms')

        self.is_ready = True
        logger.info('GPU warmed up — ready for live inference')

    def _make_dummy_batch(self):
        """Create a dummy input batch for warmup — always all 7 keys."""
        dummy = np.zeros((INPUT_SIZE, INPUT_SIZE, 3), dtype=np.uint8)
        tensor = self._preprocess_crop(dummy)

        vis_val = 0.0 if self.mode == 'body_only' else 0.9
        vis = torch.tensor([vis_val])
        if self.precision == 'fp16':
            vis = vis.half()
        vis = vis.cuda()

        return {
            'img_body':  tensor,
            'img_lhand': tensor,
            'img_rhand': tensor,
            'img_face':  tensor,
            'vis_lhand': vis,
            'vis_rhand': vis,
            'vis_face':  vis,
        }

    # ── Inference ─────────────────────────────────────────────────────────────

    def infer(self, detection_packet):
        """
        Run PyMAF-X inference on a detection packet from detector.py.

        Args:
            detection_packet: dict from PersonDetector with keys:
                frame     : RGB numpy array (full frame)
                bbox      : (x1, y1, x2, y2) padded bounding box
                confidence: float 0-1
                frame_id  : int
                timestamp_ms: float
                mock_z    : float placeholder depth

        Returns:
            smpl_packet: dict with SMPL params ready for smoother.py
                pose        : (72,) axis-angle body pose
                shape       : (10,) beta params
                orient      : (3,)  global root orientation
                trans       : (3,)  translation (x, y, mock_z)
                confidence  : float
                frame_id    : int
                timestamp_ms: float
                source      : str
                is_smoothed : bool (always False here)
                raw_output  : dict (full mesh_out for extractor.py)
        """
        if not self.is_ready:
            logger.warning('Model not warmed up — call warmup() first')

        try:
            t0 = time.time()

            # Step 1 — Extract body crop
            frame = detection_packet['frame']
            bbox  = detection_packet['bbox']
            body_crop = self._extract_crop(frame, bbox)

            # Step 2 — Build input batch
            input_batch = self._build_input_batch(
                body_crop=body_crop,
                frame=frame,
                bbox=bbox
            )

            # Step 3 — Forward pass
            with torch.no_grad():
                output = self.model(input_batch=input_batch)

            # Step 4 — Extract SMPL params from last iteration
            smpl_params = self._extract_smpl_params(output)

            # Step 5 — Build packet
            elapsed = (time.time() - t0) * 1000
            smpl_packet = {
                'pose':         smpl_params['pose'],
                'shape':        smpl_params['shape'],
                'orient':       smpl_params['orient'],
                'trans':        smpl_params['trans'],
                'confidence':   detection_packet['confidence'],
                'frame_id':     detection_packet['frame_id'],
                'timestamp_ms': detection_packet['timestamp_ms'],
                'source':       detection_packet.get('source', 'webcam'),
                'is_smoothed':  False,
                'latency_ms':   elapsed,
                'raw_output':   output[0]['mesh_out'][-1],  # for extractor.py
            }

            logger.debug(f'Inference OK — {elapsed:.1f}ms '
                         f'frame_id={detection_packet["frame_id"]}')

            return smpl_packet

        except Exception as e:
            logger.error(f'Inference failed on frame '
                         f'{detection_packet.get("frame_id", "?")}: {e}')
            return None

    # ── Preprocessing ─────────────────────────────────────────────────────────

    def _extract_crop(self, frame, bbox):
        """
        Extract and crop region from frame using bounding box.

        Args:
            frame : RGB numpy array (H, W, 3)
            bbox  : (x1, y1, x2, y2) — padded bounding box

        Returns:
            crop  : RGB numpy array (crop_h, crop_w, 3)
        """
        x1, y1, x2, y2 = [int(v) for v in bbox]

        # Clamp to frame boundaries
        h, w = frame.shape[:2]
        x1 = max(0, x1)
        y1 = max(0, y1)
        x2 = min(w, x2)
        y2 = min(h, y2)

        crop = frame[y1:y2, x1:x2]
        return crop

    def _preprocess_crop(self, crop):
        """
        Convert RGB numpy crop to normalised GPU tensor.

        Args:
            crop : RGB numpy array (H, W, 3)

        Returns:
            tensor : (1, 3, 224, 224) on CUDA
        """
        tensor = self.preprocess(crop)        # (3, 224, 224)
        tensor = tensor.unsqueeze(0).cuda()   # (1, 3, 224, 224)

        if self.precision == 'fp16':
            tensor = tensor.half()

        return tensor

    def _build_input_batch(self, body_crop, frame, bbox):
        """
        Build the input dict PyMAF-X forward() expects.

        Always sends all 7 keys (full_body checkpoint requires them).

        body_only mode: vis_lhand=0, vis_rhand=0, vis_face=0
                        → hand/face encoders run but contribute nothing
                        → body params unaffected, slight speed cost vs true
                          body_only (but checkpoint is compatible)

        full_body mode: vis=0.9 for all parts
                        → all encoders contribute fully
        """
        body_tensor = self._preprocess_crop(body_crop)

        # For now use body crop for hands/face too
        # TODO Phase 2: extract real hand/face crops from frame
        hand_tensor = self._preprocess_crop(body_crop)
        face_tensor = self._preprocess_crop(body_crop)

        # Visibility scores control how much hand/face encoders contribute
        if self.mode == 'body_only':
            vis_val = 0.0   # hands/face encode but are ignored in fusion
        else:
            vis_val = 0.9   # full contribution

        vis = torch.tensor([vis_val])
        if self.precision == 'fp16':
            vis = vis.half()
        vis = vis.cuda()

        return {
            'img_body':  body_tensor,
            'img_lhand': hand_tensor,
            'img_rhand': hand_tensor,
            'img_face':  face_tensor,
            'vis_lhand': vis,
            'vis_rhand': vis,
            'vis_face':  vis,
        }

    # ── Output Extraction ─────────────────────────────────────────────────────

    def _extract_smpl_params(self, output):
        """
        Extract SMPL parameters from PyMAF-X output.

        PyMAF-X output structure:
            output[0]['mesh_out']       : list of 4 dicts (iterations)
            output[0]['mesh_out'][-1]   : last iteration (most refined)

        From last iteration:
            theta  (1, 85) = cam(3) + shape(10) + pose(72)
            rotmat (1, 24, 3, 3) = rotation matrices (orient = rotmat[:,0])

        Returns:
            dict with pose(72,) shape(10,) orient(3,) trans(3,) as numpy
        """
        # Get last iteration output — most refined
        last = output[0]['mesh_out'][-1]

        # ── theta: cam(3) + shape(10) + pose(72) ──────────────────────────────
        theta = last['theta']                               # (1, 85)
        cam   = theta[:, :3]                                # (1, 3)
        shape = theta[:, 3:13].cpu().float().numpy().squeeze()   # (10,)
        pose  = theta[:, 13:85].cpu().float().numpy().squeeze()  # (72,)

        # ── orient: global root rotation from rotmat ───────────────────────────
        # rotmat[:,0] = root joint rotation matrix (3×3)
        # convert to axis-angle (3,) for OSC
        root_rotmat = last['rotmat'][:, 0, :, :]            # (1, 3, 3)
        orient = rotation_matrix_to_angle_axis(
            root_rotmat.reshape(-1, 3, 3)
        ).cpu().float().numpy().squeeze()                    # (3,)

        # ── trans: from weak perspective camera params ─────────────────────────
        # cam = [scale, tx, ty] — weak perspective
        # Z comes from depth sensor (Orbbec) — mock_z for now
        # We store cam params as trans for now — extractor.py overrides Z later
        trans = cam.cpu().float().numpy().squeeze()          # (3,)

        return {
            'pose':   pose,    # (72,) axis-angle body pose
            'shape':  shape,   # (10,) beta params
            'orient': orient,  # (3,)  global root orientation
            'trans':  trans,   # (3,)  translation (cam params for now)
        }

    # ── Utilities ─────────────────────────────────────────────────────────────

    def benchmark(self, n_runs=20):
        """
        Benchmark inference speed on dummy input.
        Call after warmup() for accurate numbers.
        """
        logger.info(f'Benchmarking {n_runs} runs...')
        dummy_batch = self._make_dummy_batch()
        times = []

        for _ in range(n_runs):
            t0 = time.time()
            with torch.no_grad():
                _ = self.model(input_batch=dummy_batch)
            times.append((time.time() - t0) * 1000)

        times = np.array(times)
        logger.info(f'Benchmark results ({n_runs} runs):')
        logger.info(f'  Mean:   {times.mean():.1f}ms')
        logger.info(f'  Median: {np.median(times):.1f}ms')
        logger.info(f'  Min:    {times.min():.1f}ms')
        logger.info(f'  Max:    {times.max():.1f}ms')
        logger.info(f'  Std:    {times.std():.1f}ms')
        logger.info(f'  FPS:    {1000/times.mean():.1f}')

        return {
            'mean_ms':   float(times.mean()),
            'median_ms': float(np.median(times)),
            'min_ms':    float(times.min()),
            'max_ms':    float(times.max()),
            'fps':       float(1000 / times.mean()),
        }

    @property
    def device(self):
        return next(self.model.parameters()).device if self.model else None


# ── Standalone Test ───────────────────────────────────────────────────────────

if __name__ == '__main__':
    import cv2

    logging.basicConfig(
        level=logging.INFO,
        format='[%(levelname)s] %(name)s — %(message)s'
    )

    print('=' * 60)
    print('PyMAFXWrapper — Standalone Test')
    print('=' * 60)

    # ── Test 1: body only, fp16, n_iter=2 (Phase 1 config) ────────────────────
    print('\n[Test 1] Body-only mode, FP32')
    wrapper = PyMAFXWrapper(mode='body_only', precision='fp32')
    wrapper.load()
    wrapper.warmup(n_runs=3)

    # Benchmark
    stats = wrapper.benchmark(n_runs=20)
    print(f'\nPhase 1 config benchmark:')
    print(f'  Mean:  {stats["mean_ms"]:.1f}ms')
    print(f'  FPS:   {stats["fps"]:.1f}')

    # ── Test 2: simulate a detection packet ───────────────────────────────────
    print('\n[Test 2] Simulated detection packet inference')

    # Create a dummy frame (as if from webcam)
    dummy_frame = np.random.randint(0, 255, (600, 800, 3), dtype=np.uint8)

    # Simulate a detection packet from detector.py
    detection_packet = {
        'frame':        dummy_frame,
        'bbox':         (100, 50, 500, 580),   # x1,y1,x2,y2
        'bbox_raw':     (120, 70, 480, 560),
        'confidence':   0.92,
        'frame_id':     42,
        'timestamp_ms': time.time() * 1000,
        'source':       'webcam',
        'depth':        None,
        'mock_z':       2.0,
    }

    smpl_packet = wrapper.infer(detection_packet)

    if smpl_packet:
        print(f'\nSMPL packet extracted successfully:')
        print(f'  pose:       {smpl_packet["pose"].shape} '
              f'min={smpl_packet["pose"].min():.3f} '
              f'max={smpl_packet["pose"].max():.3f}')
        print(f'  shape:      {smpl_packet["shape"].shape} '
              f'values={smpl_packet["shape"][:3].round(3)}')
        print(f'  orient:     {smpl_packet["orient"].shape} '
              f'values={smpl_packet["orient"].round(3)}')
        print(f'  trans:      {smpl_packet["trans"].shape} '
              f'values={smpl_packet["trans"].round(3)}')
        print(f'  confidence: {smpl_packet["confidence"]}')
        print(f'  frame_id:   {smpl_packet["frame_id"]}')
        print(f'  latency_ms: {smpl_packet["latency_ms"]:.1f}ms')
        print(f'  is_smoothed:{smpl_packet["is_smoothed"]}')
    else:
        print('Inference returned None — check logs')

    print('\n[DONE] pymafx.py test complete')

    