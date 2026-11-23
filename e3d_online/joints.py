"""SMPL-X forward kinematics of real and generated motion (22 body joints), used by evaluate_motion.py for the jerk ratio.
Needs the SMPL-X model files (neutral) from the SMPL-X website."""
from __future__ import annotations
import logging
from pathlib import Path
from typing import Optional
import numpy as np
import smplx
import torch
from common import _ensure_2d_frame_major

log = logging.getLogger(__name__)

def load_gt_motion(session_dir: str | Path, subject: str, smplx_model_dir: str) -> tuple[np.ndarray, np.ndarray]:
    """
    Load ground truth SMPL-X for one subject from your dataset layout:

        <session_dir>/<subject>/smplx_mesh_*/   ← pose parts
        <session_dir>/<subject>/missing/         ← bad-tracking frame mask

    Returns
    -------
    joints  : (T, 22, 3)  joint positions in metres
    missing : (T,)        bool array — True = frame had tracking failure
    """
    subject_dir = Path(session_dir) / subject

    def load_part(part_name: str) -> Optional[np.ndarray]:
        folder = subject_dir / part_name
        if not folder.exists():
            return None
        files = sorted(folder.glob("*.npy"))
        if not files:
            return None
        arr = np.load(files[0], allow_pickle=False)
        log.info("  Loaded %-35s → shape %s", part_name, arr.shape)
        return arr

    global_orient = load_part("smplx_mesh_global_orient")    # (T, 3)
    body_pose     = load_part("smplx_mesh_body_pose")        # (T, 63)
    left_hand     = load_part("smplx_mesh_left_hand_pose")   # (T, 45)
    right_hand    = load_part("smplx_mesh_right_hand_pose")  # (T, 45)
    transl        = load_part("smplx_mesh_transl")           # (T, 3)
    betas         = load_part("smplx_mesh_betas")            # (1, 10) or (T, 10)
    missing_raw   = load_part("missing")                     # (T,) or (T, 1) — frame indices or bool

    if body_pose is None:
        raise FileNotFoundError(f"smplx_mesh_body_pose not found under {subject_dir}")

    T = body_pose.shape[0]

    if global_orient is None:
        global_orient = np.zeros((T, 3), dtype=np.float32)
    if transl is None:
        transl = np.zeros((T, 3), dtype=np.float32)
    if left_hand is None:
        left_hand = np.zeros((T, 45), dtype=np.float32)
    if right_hand is None:
        right_hand = np.zeros((T, 45), dtype=np.float32)

    global_orient = global_orient[:T]
    transl        = transl[:T]
    left_hand     = _ensure_2d_frame_major(left_hand, T)[:T]
    right_hand    = _ensure_2d_frame_major(right_hand, T)[:T]
    betas         = _ensure_2d_frame_major(betas, T)[:T] if betas is not None else None

    # Build missing mask
    missing_mask = np.zeros(T, dtype=bool)
    if missing_raw is not None:
        flat = missing_raw.flatten()
        if flat.dtype == bool:
            missing_mask[:len(flat)] = flat[:T]
        else:
            # Treat as frame indices
            idx = flat.astype(int)
            valid = idx[(idx >= 0) & (idx < T)]
            missing_mask[valid] = True
    log.info("  Missing frames: %d / %d  (%.1f%%)", missing_mask.sum(), T,
             100 * missing_mask.sum() / max(T, 1))

    joints = _real_smplx_fk(global_orient, body_pose, left_hand, right_hand,
                             transl, betas, smplx_model_dir)
    return joints.astype(np.float32), missing_mask


def load_gt_betas(session_dir: str | Path, subject: str) -> Optional[np.ndarray]:
    """The subject's own body shape (1, N), or None if the dataset has no betas. The model
    predicts pose only, so the prediction must be rendered on THIS shape: with SMPL-X's
    default neutral body, even a perfect pose scores 8-50 mm MPJPE purely from bone-length
    differences (measured by scoring the exact GT motion against itself)."""
    folder = Path(session_dir) / subject / "smplx_mesh_betas"
    files = sorted(folder.glob("*.npy")) if folder.exists() else []
    if not files:
        return None
    b = np.load(files[0], allow_pickle=False)
    return b.reshape(-1, b.shape[-1])[:1].astype(np.float32)


def load_pred_motion(npy_path: str | Path, smplx_model_dir: str,
                     betas: Optional[np.ndarray] = None) -> np.ndarray:
    """
    Load predicted motion from inference .npy  (T, 159).
    Layout must match pipeline output:
        [:3]   global_orient
        [3:66] body_pose (21 joints × 3)
        [66:111] left_hand_pose
        [111:156] right_hand_pose
        [156:]  transl (absolute, already integrated from velocity)

    Returns (T, 22, 3) joint positions.
    """
    arr = np.load(str(npy_path), allow_pickle=False)
    log.info("Predicted array shape: %s", arr.shape)

    if arr.ndim != 2 or arr.shape[1] < 66:
        raise ValueError(f"Expected (T, ≥66) predicted array, got {arr.shape}")

    T = arr.shape[0]
    global_orient = arr[:, :3]
    body_pose     = arr[:, 3:66]
    left_hand     = arr[:, 66:111]  if arr.shape[1] >= 111 else np.zeros((T, 45), dtype=np.float32)
    right_hand    = arr[:, 111:156] if arr.shape[1] >= 156 else np.zeros((T, 45), dtype=np.float32)
    transl        = arr[:, -3:]     if arr.shape[1] >= 159 else np.zeros((T, 3), dtype=np.float32)

    # The model never predicts shape; `betas` (1, N) is the target subject's own, tiled over
    # frames. None falls back to SMPL-X's neutral body.
    if betas is not None:
        betas = np.repeat(betas[:1], T, axis=0)
    joints = _real_smplx_fk(global_orient, body_pose, left_hand, right_hand,
                             transl, betas, smplx_model_dir)
    return joints.astype(np.float32)


# =============================================================================
# Forward kinematics via the real SMPL-X body model
# =============================================================================

def _real_smplx_fk(global_orient: np.ndarray, body_pose: np.ndarray,
                    left_hand: np.ndarray, right_hand: np.ndarray,
                    transl: np.ndarray, betas: Optional[np.ndarray],
                    smplx_model_dir: str) -> np.ndarray:
    """Runs the actual SMPL-X body model — not an approximation — and returns
    the first 22 body joints, matching SMPLX_SKELETON_EDGES. Used for both the
    GT and predicted panels so any comparison reflects real model error, not
    approximate-FK error (generic bone lengths, no hands, no body shape)."""
    T = body_pose.shape[0]
    model = smplx.create(
        model_path=smplx_model_dir, model_type="smplx", gender="neutral",
        use_pca=False, batch_size=T,
    )
    kwargs = dict(
        global_orient=torch.FloatTensor(global_orient),
        body_pose=torch.FloatTensor(body_pose),
        left_hand_pose=torch.FloatTensor(left_hand),
        right_hand_pose=torch.FloatTensor(right_hand),
        transl=torch.FloatTensor(transl),
    )
    if betas is not None:
        # This dataset stores the full 300-component SMPL-X shape-PCA space (the
        # standard release format), but smplx.create() defaults to num_betas=10 —
        # internally it concatenates betas with a 10-dim expression vector before
        # multiplying against its fixed 20-wide shape+expression basis, so passing
        # all 300 columns raises a dimension mismatch. PCA components are ordered
        # by decreasing shape variance, so truncating to the model's expected
        # width keeps the most significant (and discards the least meaningful)
        # components — the standard way to use a subset of a larger shape space.
        n = model.num_betas
        if betas.shape[-1] >= n:
            betas = betas[:, :n]
        else:
            betas = np.pad(betas, ((0, 0), (0, n - betas.shape[-1])))
        kwargs["betas"] = torch.FloatTensor(betas)
    with torch.no_grad():
        output = model(**kwargs)
    return output.joints.numpy()[:, :22, :]


# =============================================================================
# Axis limits helper
# =============================================================================

def _resample(joints: np.ndarray, T: int) -> np.ndarray:
    if len(joints) == T:
        return joints
    idx = np.round(np.linspace(0, len(joints)-1, T)).astype(int)
    return joints[idx]

def _resample_mask(mask: np.ndarray, T: int) -> np.ndarray:
    if len(mask) == T:
        return mask
    idx = np.round(np.linspace(0, len(mask)-1, T)).astype(int)
    return mask[idx]


# =============================================================================
# Diagnostic  (no video, just prints)
# =============================================================================
