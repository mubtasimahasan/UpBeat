"""SMPL-X sequence loading (Embody 3D layout) and 6D rotations, shared by the metrics."""
from __future__ import annotations
from pathlib import Path
from typing import Dict, List, Optional
import numpy as np
from scipy.spatial.transform import Rotation

SMPLX_PARTS = [
    "smplx_mesh_global_orient",
    "smplx_mesh_body_pose",
    "smplx_mesh_left_hand_pose",
    "smplx_mesh_right_hand_pose",
    "smplx_mesh_transl",
]

# ==========================================
# 1. SMPL-X Loading & Preprocessing
# ==========================================
def _load_single_npy_from_folder(folder: Path, expected_stem: Optional[str] = None) -> np.ndarray:
    if not folder.exists() or not folder.is_dir():
        raise FileNotFoundError(f"Missing folder: {folder}")
    npy_files = sorted(folder.glob("*.npy"))
    if not npy_files:
        raise FileNotFoundError(f"No .npy files found in: {folder}")
    if expected_stem is not None:
        for f in npy_files:
            if f.stem == expected_stem:
                return np.load(f, allow_pickle=False)
    return np.load(npy_files[0], allow_pickle=False)

def _ensure_2d_frame_major(arr: np.ndarray, seq_len: int) -> np.ndarray:
    arr = np.asarray(arr)
    if arr.ndim == 1:
        return np.repeat(arr[None, :], seq_len, axis=0)
    if arr.shape[0] == seq_len:
        return arr.reshape(seq_len, -1)
    if arr.shape[0] == 1:
        return np.repeat(arr, seq_len, axis=0).reshape(seq_len, -1)
    raise ValueError(f"Cannot align array with shape {arr.shape} to seq_len={seq_len}")

def load_smplx_sequence(motion_dirname: str | Path, include_betas: bool = False) -> np.ndarray:
    motion_dir = Path(motion_dirname)
    if not motion_dir.exists():
        raise FileNotFoundError(f"Motion directory not found: {motion_dir}")
    expected_stem = motion_dir.parent.name
    parts = list(SMPLX_PARTS)
    if include_betas:
        parts.append("smplx_mesh_betas")

    arrays: Dict[str, np.ndarray] = {}
    for part in parts:
        part_dir = motion_dir / part
        if part_dir.exists():
            arrays[part] = _load_single_npy_from_folder(part_dir, expected_stem=expected_stem)

    if not arrays:
        raise FileNotFoundError(f"No SMPL-X parts found in {motion_dir}")

    lengths = [arr.shape[0] for arr in arrays.values() if arr.ndim >= 1]
    T = min(lengths)

    blocks: List[np.ndarray] = []
    for part in parts:
        arr = arrays.get(part)
        if arr is None:
            if part == "smplx_mesh_global_orient":
                block = np.zeros((T, 3), dtype=np.float32)
            elif part == "smplx_mesh_body_pose":
                block = np.zeros((T, 63), dtype=np.float32)
            elif part in ("smplx_mesh_left_hand_pose", "smplx_mesh_right_hand_pose"):
                block = np.zeros((T, 45), dtype=np.float32)
            elif part == "smplx_mesh_transl":
                block = np.zeros((T, 3), dtype=np.float32)
            elif part == "smplx_mesh_betas":
                block = np.zeros((T, 10), dtype=np.float32)
            else:
                continue
        else:
            block = _ensure_2d_frame_major(arr, T).astype(np.float32)
        blocks.append(block[:T])

    return np.concatenate(blocks, axis=-1)

def rotvec_to_6d(rotvec: np.ndarray) -> np.ndarray:
    """(T, 3J) axis-angle for J joints -> (T, 6J): per joint, the first two columns of its
    rotation matrix (Zhou et al., "On the Continuity of Rotation Representations"). Exact for
    any rotation vector, including norms above pi, and continuous in the rotation."""
    T = rotvec.shape[0]
    m = Rotation.from_rotvec(rotvec.reshape(-1, 3)).as_matrix()
    return np.concatenate([m[:, :, 0], m[:, :, 1]], axis=-1).reshape(T, -1).astype(np.float32)
