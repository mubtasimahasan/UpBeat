from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional

import os
import re
import numpy as np
from scipy.spatial.transform import Rotation
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from tqdm import tqdm
from vector_quantize_pytorch import ResidualVQ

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

def sixd_to_rotvec(x: np.ndarray) -> np.ndarray:
    """(T, 6J) -> (T, 3J) axis-angle. Gram-Schmidt, so a slightly-off network output still
    decodes to a valid rotation."""
    T = x.shape[0]
    x = x.reshape(-1, 6)
    a1, a2 = x[:, :3], x[:, 3:6]
    b1 = a1 / (np.linalg.norm(a1, axis=-1, keepdims=True) + 1e-8)
    b2 = a2 - (b1 * a2).sum(-1, keepdims=True) * b1
    b2 = b2 / (np.linalg.norm(b2, axis=-1, keepdims=True) + 1e-8)
    m = np.stack([b1, b2, np.cross(b1, b2)], axis=-1)
    return Rotation.from_matrix(m).as_rotvec().reshape(T, -1).astype(np.float32)

def heading_yaw(rotvec: np.ndarray) -> float:
    """yaw (rad) about world +Y of the body's forward axis (+Z) for one axis-angle root rotation"""
    f = Rotation.from_rotvec(rotvec).apply([0.0, 0.0, 1.0])
    return float(np.arctan2(f[0], f[2]))

def feature_dim(pose_repr: str) -> int:
    """Width of preprocess_motion's output: orient(6) + body + left/right hand + transl(3)."""
    return 6 + 3 + (126 + 180 if pose_repr == "6d" else 63 + 90)

def feature_channel_weights(pose_repr: str, hand_weight: float, transl_weight: float = 8.0) -> np.ndarray:
    """Per-channel reconstruction-loss weights matching preprocess_motion's layout. Hands are
    90 of the 162 axis-angle channels (180 of 315 in 6D) but the evaluation only scores 22
    body joints, so at equal weight the codebook spends most of its capacity on fingers."""
    n_body, n_hand = (126, 90) if pose_repr == "6d" else (63, 45)
    w = np.ones(feature_dim(pose_repr), dtype=np.float32)
    h0 = 6 + n_body
    w[h0:h0 + 2 * n_hand] = hand_weight
    w[-3:] = transl_weight
    return w

def preprocess_motion(motion: np.ndarray, orient_repr: str = "6d", pose_repr: str = "6d") -> np.ndarray:
    global_orient = motion[:, :3]
    body = motion[:, 3:66]
    left_hand = motion[:, 66:111]
    right_hand = motion[:, 111:156]
    # Clip-relative position (delta from this sequence's own first frame), NOT
    # absolute world position and NOT velocity.
    #
    # Velocity + cumsum-at-decode was tried and correctly rejected: (a) velocity alone
    # loses the start position entirely (everything reconstructs at the origin);
    # (b) stuffing the absolute start into frame 0 of the velocity channel makes that
    # frame a +-60-85 sigma outlier after normalization (unrepresentable by the
    # codebook), AND cumsum accumulates per-frame reconstruction error into metres of
    # drift over a clip.
    #
    # Absolute world position (the original fix here) shares neither problem — bounded,
    # normalizes cleanly, decodes drift-free — but has a different one, invisible until
    # evaluated on a held-out session: every capture session has its own arbitrary room
    # origin, uncorrelated with audio content. A model can only reproduce a specific
    # session's absolute offset by having memorized that exact session — measured on a
    # genuinely held-out session, absolute position accounted for 2181 of 2196mm total
    # MPJPE (99.3%), vs. 118 of 135mm (88%) on a memorized one — not incrementally worse,
    # categorically wrong, because the target itself isn't predictable from audio.
    #
    # Subtracting this sequence's own frame-0 position keeps every one of the original
    # fix's properties (bounded, clean normalization, drift-free decode — this is still
    # directly-predicted absolute position each frame, not integrated velocity) while
    # removing the per-session arbitrary offset: every clip now starts at (0,0,0), so
    # what's left to predict is actual movement, which audio can plausibly inform.
    # build_joint_jsonl always keeps frames from the start of a row's session (see
    # max_duration_sec truncation), so "this sequence's frame 0" and "this training
    # example's frame 0" are the same frame — this is not a per-window rebase.
    transl = motion[:, 156:159] - motion[0, 156:159]

    # orient_repr="6d_rel": also remove the window's starting heading (yaw about the
    # world up axis, +Y in Embody-3D). Which way a person faces in the room is as unpredictable
    # from audio as the room position above, and with absolute facing every model had to guess it
    # (the user saw generated people facing the wrong way). Turning during the window is kept.
    if orient_repr == "6d_rel":
        rot = Rotation.from_euler("y", -heading_yaw(global_orient[0]))
        global_orient = (rot * Rotation.from_rotvec(global_orient)).as_rotvec()
        transl = rot.apply(transl)

    # global_orient is a large-swing rotation whose axis-angle norm exceeds pi in raw mocap
    # data (up to 9.8 rad here). "sin/cos of each axis-angle component" (orient_repr="sincos",
    # the original encoding) is continuous, but it is NOT invertible to the same rotation:
    # arctan2 wraps each component separately, which changes the rotation whenever the vector
    # norm passes pi. Measured with no tokenizer in the loop (encode GT -> decode -> score):
    # +25 mm root-relative MPJPE on the BWW760 target and +253 mm on GBM952 -- an error floor
    # no codebook size can remove. 6D rotation (first two matrix columns) is exact and
    # continuous, and takes the same 6 channels, so the feature width stays 162.
    if orient_repr in ("6d", "6d_rel"):
        global_orient_feat = rotvec_to_6d(global_orient)
    elif orient_repr == "sincos":
        global_orient_feat = np.concatenate([np.sin(global_orient), np.cos(global_orient)], axis=-1)
    else:
        raise ValueError(f"unknown orient_repr {orient_repr!r}")

    # Body and finger joints are axis-angle too, with the same non-canonical-norm problem
    # (values up to 6.2 rad, 70 single-frame jumps > 3 rad across 26 ten-second windows) that
    # L1 on raw components can't treat as "the same rotation". pose_repr="6d" encodes them
    # like the root: 21 body + 30 hand joints x 6 = 306 channels instead of 153.
    if pose_repr == "6d":
        body, left_hand, right_hand = rotvec_to_6d(body), rotvec_to_6d(left_hand), rotvec_to_6d(right_hand)
    elif pose_repr != "aa":
        raise ValueError(f"unknown pose_repr {pose_repr!r}")

    return np.concatenate(
        [global_orient_feat, body, left_hand, right_hand, transl], axis=-1
    ).astype(np.float32)

def features_to_smplx(feat: np.ndarray, orient_repr: str = "6d", pose_repr: str = "6d") -> np.ndarray:
    """Inverse of preprocess_motion: de-normalized features -> (T, 159) SMPL-X
    [global_orient(3) | body(63) | left_hand(45) | right_hand(45) | transl(3)], translation
    still clip-relative as trained."""
    if orient_repr in ("6d", "6d_rel"):      # 6d_rel decodes facing +Z at frame 0 (re-apply a heading to place it)
        global_orient = sixd_to_rotvec(feat[:, 0:6])
    else:
        global_orient = np.arctan2(feat[:, 0:3], feat[:, 3:6])
    rest = feat[:, 6:]
    if pose_repr == "6d":
        body = sixd_to_rotvec(rest[:, 0:126])
        left_hand = sixd_to_rotvec(rest[:, 126:216])
        right_hand = sixd_to_rotvec(rest[:, 216:306])
        transl = rest[:, 306:309]
    else:
        body, left_hand, right_hand, transl = rest[:, 0:63], rest[:, 63:108], rest[:, 108:153], rest[:, 153:156]
    return np.concatenate([global_orient, body, left_hand, right_hand, transl], axis=-1).astype(np.float32)

def smooth_features(feat: np.ndarray, sigma: float) -> np.ndarray:
    """Gaussian smoothing over time (sigma in frames) of de-normalized features, before
    features_to_smplx. Safe for 6D channels: sixd_to_rotvec re-orthonormalizes. sigma 0 is a no-op; sigma < 0 is a
    one-sided half-Gaussian of width -sigma over past frames only (causal, for online output)."""
    if sigma < 0:                                   # one-sided (past frames only): no future motion, for online use
        k = np.exp(-0.5 * (np.arange(int(4 * -sigma) + 1) / sigma) ** 2); k /= k.sum()
        pad = np.concatenate([np.repeat(feat[:1], len(k) - 1, 0), feat], 0)
        out = sum(w * pad[len(k) - 1 - i:len(pad) - i] for i, w in enumerate(k)).astype(feat.dtype)
        # RENDER_LEADCOMP=<g> (causal lag compensation): the half-Gaussian delays motion by sum(i k_i)
        # frames; add g x that delay x the smoothed velocity (past frames only), i.e. extrapolate the smoothed signal
        # forward by its own delay (alpha-beta / lead filter). g = 0 (default) is the plain one-sided smoothing.
        g = float(os.environ.get("RENDER_LEADCOMP", "0"))
        if g:
            d = g * float((np.arange(len(k)) * k).sum())
            vel = np.concatenate([np.zeros_like(out[:1]), np.diff(out, axis=0)], 0)
            vs = float(os.environ.get("RENDER_LEADCOMP_VS", "0"))   # one-sided smoothing of the velocity
            if vs:                                                  # (raw velocity x2 amplified jitter: eval jerk 7.4)
                kv = np.exp(-0.5 * (np.arange(int(4 * vs) + 1) / vs) ** 2); kv /= kv.sum()
                pv = np.concatenate([np.repeat(vel[:1], len(kv) - 1, 0), vel], 0)
                vel = sum(w * pv[len(kv) - 1 - i:len(pv) - i] for i, w in enumerate(kv))
                d = d + g * float((np.arange(len(kv)) * kv).sum())      # the velocity's own delay is compensated too
            out = (out + d * vel).astype(feat.dtype)
        return out
    if sigma == 0:
        return feat
    from scipy.ndimage import gaussian_filter1d
    return gaussian_filter1d(feat, sigma, axis=0, mode="nearest").astype(feat.dtype)

class Normalizer:
    def __init__(self, orient_repr: str = "6d", pose_repr: str = "6d"):
        self.mean: Optional[np.ndarray] = None
        self.std: Optional[np.ndarray] = None
        # Which rotation encodings these statistics (and the tokenizer trained with them) use.
        # Saved with the file so inference decodes the way training encoded, and so tokenizers
        # trained before 6D (sin/cos orient + raw axis-angle pose) keep decoding as trained.
        self.orient_repr = orient_repr
        self.pose_repr = pose_repr

    def fit(self, data: np.ndarray) -> None:
        self.mean = data.mean(axis=0, keepdims=True)
        self.std = data.std(axis=0, keepdims=True) + 1e-6

    def transform(self, data: np.ndarray) -> np.ndarray:
        return (data - self.mean) / self.std

    def save(self, path: str | Path) -> None:
        np.savez(path, mean=self.mean, std=self.std, orient_repr=np.array(self.orient_repr),
                 pose_repr=np.array(self.pose_repr))

    def load(self, path: str | Path) -> None:
        d = np.load(path)
        self.mean = d["mean"]
        self.std = d["std"]
        self.orient_repr = str(d["orient_repr"]) if "orient_repr" in d.files else "sincos"
        self.pose_repr = str(d["pose_repr"]) if "pose_repr" in d.files else "aa"

# ==========================================
# 2. VQ-VAE Architecture
# ==========================================
class CausalDecoder(nn.Module):
    """Drop-in for MotionVQVAE.decoder with no look-ahead: each token makes its own 2 frames (no overlapping transposed
    conv), then left-padded convs, so frame 2k and 2k+1 depend only on tokens <= k (the decoder of
    train/train_causal_decoder.py; the symmetric one reaches 5 frames back from a token, audit/decoder_probe.py).
    future=f > 0 lets token k's frames also see tokens k+1..k+f (f / 15 s of output latency), for the latency curve."""
    def __init__(self, latent_dim=256, hidden_dim=256, input_dim=162, future=0):
        super().__init__()
        self.register_buffer("future", torch.tensor(future))
        self.up = nn.Conv1d(latent_dim, 2 * hidden_dim, kernel_size=1)
        self.convs = nn.ModuleList([nn.Conv1d(hidden_dim, hidden_dim, 3), nn.Conv1d(hidden_dim, hidden_dim, 5),
                                    nn.Conv1d(hidden_dim, input_dim, 3)])

    def forward(self, z):                                       # (B, latent, T) -> (B, input_dim, 2T)
        f = int(self.future)
        if f:                                                   # position k reads tokens up to k + f
            z = torch.cat([z[:, :, f:], z[:, :, -1:].expand(-1, -1, f)], -1)
        h = self.up(z)
        h = h.view(h.shape[0], 2, -1, h.shape[-1]).permute(0, 2, 3, 1).reshape(h.shape[0], -1, 2 * h.shape[-1])
        for i, c in enumerate(self.convs):
            h = F.leaky_relu(h, 0.2)
            h = c(F.pad(h, (c.kernel_size[0] - 1, 0)))
        return h


class MotionVQVAE(nn.Module):
    # 1D-conv encoder / decoder around a residual VQ (UpBeat: 8 levels x 1024 codes, 2x temporal downsampling).
    def __init__(self, input_dim=162, hidden_dim=256, latent_dim=256, codebook_size=1024,
                 num_quantizers=2, causal_decoder=False, dec_hidden=None, dec_future=0):
        super().__init__()
        
        # Encoder (2x temporal downsampling). Was 4x: each token covered an 8-16fps-
        # equivalent chunk, forcing a brief dynamic burst (e.g. starting to walk) to
        # share a handful of coarse blocks with the surrounding static motion. 2x
        # gives dynamic bursts more dedicated codes/tokens to be represented with.
        self.encoder = nn.Sequential(
            nn.Conv1d(input_dim, hidden_dim, kernel_size=4, stride=2, padding=1),
            nn.LeakyReLU(0.2),
            nn.Conv1d(hidden_dim, hidden_dim, kernel_size=3, stride=1, padding=1),
            nn.LeakyReLU(0.2),
            nn.Conv1d(hidden_dim, latent_dim, kernel_size=3, stride=1, padding=1),
        )
        
        # Residual VQ, mirroring EnCodec's design on the audio side. A single
        # code per 2-frame block = 10 bits for the entire 162-dim body state —
        # enough for static poses, structurally too little for dynamic bursts
        # (walking + turning + limb swings at once), which is why dynamics kept
        # reconstructing at a fraction of GT energy no matter how the loss was
        # weighted. Each RVQ level quantizes the residual the previous level
        # missed, giving num_quantizers x the bits per block; coarse levels carry
        # the dominant pose, finer levels carry exactly the high-energy detail
        # that was being lost. Euclidean distance (RVQ default), not cosine —
        # cosine discards magnitude, which had shrunk amplitudes to ~0.45x GT.
        self.quantizer = ResidualVQ(
            dim=latent_dim,
            num_quantizers=num_quantizers,
            codebook_size=codebook_size,
            decay=0.8,
            commitment_weight=1.0,
            kmeans_init=True,            # seed codes from real encoder outputs, not random init
            kmeans_iters=10,
            threshold_ema_dead_code=2,    # reset codes that stop getting used instead of leaving them dead
            # Was targeted at levels 2-3 (dropped randomly during training so coarse
            # levels 0-1 must carry the real signal) back when num_quantizers=4. With
            # num_quantizers=2 above, cutoff_index=1 means "levels 0-1 always present"
            # covers every remaining level — nothing is ever dropped now, so this is
            # currently an inert no-op. Left in place (harmless) rather than removed, in
            # case num_quantizers goes back up later; don't assume it's doing anything
            # at the current num_quantizers=2 config.
            quantize_dropout=True,
            quantize_dropout_cutoff_index=1,
        )
        
        # Decoder (2x temporal upsampling, matching the encoder)
        self.decoder = nn.Sequential(
            nn.ConvTranspose1d(latent_dim, hidden_dim, kernel_size=4, stride=2, padding=1),
            nn.LeakyReLU(0.2),
            nn.Conv1d(hidden_dim, hidden_dim, kernel_size=3, stride=1, padding=1),
            nn.LeakyReLU(0.2),
            # Runs at full framerate and spans across token-block boundaries,
            # giving the decoder room to blend adjacent blocks instead of
            # concatenating independently-decoded blocks raw.
            nn.Conv1d(hidden_dim, hidden_dim, kernel_size=5, stride=1, padding=2),
            nn.LeakyReLU(0.2),
            nn.Conv1d(hidden_dim, input_dim, kernel_size=3, stride=1, padding=1),
        )

        if causal_decoder:
            self.decoder = CausalDecoder(latent_dim, dec_hidden or hidden_dim, input_dim, dec_future)

    def forward(self, x):
        encoded = self.encoder(x).permute(0, 2, 1)
        quantized, indices, vq_loss = self.quantizer(encoded)  # indices (B,T,Q), vq_loss (Q,)
        decoded = self.decoder(quantized.permute(0, 2, 1))
        return decoded, vq_loss.sum(), indices

    @torch.no_grad()
    def encode_to_tokens(self, x):
        encoded = self.encoder(x).permute(0, 2, 1)
        _, indices, _ = self.quantizer(encoded)
        return indices

    @torch.no_grad()
    def decode_from_tokens(self, token_ids):
        quantized = self.quantizer.get_output_from_indices(token_ids)
        return self.decoder(quantized.permute(0, 2, 1))

class _WindowDataset(Dataset):
    """Wraps a list of (window_size, input_dim) numpy arrays without stacking them into
    one big array upfront. Returns a 1-tuple per item, matching TensorDataset's calling
    convention, so the training loop's `batch[0]` keeps working unchanged."""
    def __init__(self, chunks: List[np.ndarray]):
        self.chunks = chunks

    def __len__(self) -> int:
        return len(self.chunks)

    def __getitem__(self, idx: int):
        return (torch.from_numpy(self.chunks[idx]).float(),)

# ==========================================
# 3. Tokenizer Interface Wrapper
# ==========================================
class VQVAETokenizer:
    def __init__(self, n_clusters: int = 1024, device: str = "cuda", num_quantizers: int = 2,
                 input_dim: int = 162, hidden_dim: int = 256):
        self.device = device if torch.cuda.is_available() else "cpu"
        self.n_clusters = n_clusters
        self.model = MotionVQVAE(input_dim=input_dim, hidden_dim=hidden_dim, codebook_size=n_clusters,
                                 num_quantizers=num_quantizers).to(self.device)

    @property
    def num_quantizers(self) -> int:
        return len(self.model.quantizer.layers)

    def fit(self, chunks: List[np.ndarray], epochs: int = 500, batch_size: int = 16,
            checkpoint_path: str | Path | None = None, resume: bool = True,
            channel_weights: Optional[np.ndarray] = None, acc_weight: float = 0.0) -> None:
        # TensorDataset(torch.tensor(np.array(chunks))) stacks the whole corpus into one
        # contiguous array THEN copies it again into a tensor — two full-corpus copies on
        # top of the chunks list itself. Fine at 4-clip scale; measured at full Embody-3D
        # scale (~90GB of windows) that briefly needs ~3x that (~270GB) just to build the
        # dataset, on a machine with ~278GB RAM — enough to risk OOM before training even
        # starts. _WindowDataset converts one chunk to a tensor per __getitem__ instead of
        # stacking upfront, so peak memory stays ~1x the chunks list.
        dataset = _WindowDataset(chunks)
        dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=True)
        optimizer = torch.optim.AdamW(self.model.parameters(), lr=2e-4)

        # Resumability: a crash/interruption mid-run, or simply deciding --epochs was too
        # low after watching the loss curve, used to mean starting over from epoch 0 —
        # everything (including the ~9,171-row disk load that got you here) had to be
        # redone. This restores model + optimizer state and picks up where it left off.
        # Only the epoch loop resumes this way; data loading still reruns on every invocation; that's a much
        # smaller cost (disk I/O, not GPU training) and out of scope here.
        start_epoch = 0
        if checkpoint_path is not None and resume and Path(checkpoint_path).exists():
            ckpt = torch.load(checkpoint_path, map_location=self.device)
            self.model.load_state_dict(ckpt["model_state_dict"])
            optimizer.load_state_dict(ckpt["optimizer_state_dict"])
            start_epoch = ckpt["epoch"] + 1
            print(f"Resuming from checkpoint: epoch {start_epoch} already done ({checkpoint_path})")
            if start_epoch >= epochs:
                print(f"Checkpoint already covers the requested {epochs} epochs — nothing to train. "
                      f"Pass --epochs with a higher number to continue past it.")
                return

        # Translation is only the last 3 of ~162 channels. Under a plain, unweighted
        # L1 sum it gets numerically drowned out by the other ~159 pose/hand
        # channels, so rare-but-real events (e.g. starting to walk) get averaged
        # away in favor of the dominant near-static frames. Upweight it so its
        # gradient contribution is comparable to the rest of the feature vector.
        input_dim = next(self.model.decoder[-1].parameters()).shape[0]
        if channel_weights is not None:
            loss_weights = torch.as_tensor(channel_weights, dtype=torch.float32, device=self.device)
            assert loss_weights.shape == (input_dim,), (loss_weights.shape, input_dim)
        else:
            loss_weights = torch.ones(input_dim, device=self.device)
            loss_weights[-3:] = 8.0
        loss_weights = loss_weights.view(1, -1, 1)

        self.model.train()
        print("Training VQ-VAE Codebook...")
        for epoch in range(start_epoch, epochs):
            total_loss = 0
            pbar = tqdm(dataloader, desc=f"Epoch {epoch+1}/{epochs}", leave=False)
            for batch in pbar:
                x = batch[0].permute(0, 2, 1).to(self.device) # (B, input_dim, T)
                optimizer.zero_grad()

                reconstructed, vq_loss, _ = self.model(x)

                # Long static/slow stretches vastly outnumber brief dynamic bursts
                # (e.g. starting to walk) within a clip. An unweighted per-frame
                # average lets the optimizer spend the codebook's limited capacity
                # on the dominant static regime and smooth the rare dynamic frames
                # away. Weight each frame by its own GT motion energy (relative to
                # the chunk's mean) so dynamic frames aren't averaged out.
                with torch.no_grad():
                    frame_energy = torch.zeros(x.shape[0], 1, x.shape[2], device=self.device)
                    frame_energy[:, :, 1:] = x[:, :, 1:].sub(x[:, :, :-1]).abs().mean(dim=1, keepdim=True)
                    frame_energy[:, :, 0] = frame_energy[:, :, 1]
                    frame_weight = 1.0 + 5.0 * frame_energy / (frame_energy.mean(dim=2, keepdim=True) + 1e-6)

                # Reconstruction loss (per-part + per-frame weighted) + Velocity loss + Quantization loss
                rec_loss = (loss_weights * frame_weight * (reconstructed - x).abs()).mean()
                # Velocity loss gets the same frame AND channel weighting. The
                # channel weights matter here: the normalizer's transl std is
                # dominated by between-subject studio positions (~1m), so real
                # per-frame root velocity is minuscule in normalized units and an
                # unweighted velocity term can't suppress quantization noise on
                # the root — which shows up as the character jittering/gliding
                # around its true position.
                vel_err = (reconstructed[:, :, 1:] - reconstructed[:, :, :-1]) - (x[:, :, 1:] - x[:, :, :-1])
                vel_loss = (loss_weights * frame_weight[:, :, 1:] * vel_err.pow(2)).mean()

                loss = rec_loss + vq_loss + vel_loss
                # Acceleration term, same weighting. The decoded ceiling had 7x GT jerk at 1000 rows
                # even with the velocity loss; 0 keeps the old objective.
                if acc_weight > 0:
                    acc_err = (reconstructed[:, :, 2:] - 2 * reconstructed[:, :, 1:-1] + reconstructed[:, :, :-2]) \
                              - (x[:, :, 2:] - 2 * x[:, :, 1:-1] + x[:, :, :-2])
                    loss = loss + acc_weight * (loss_weights * frame_weight[:, :, 2:] * acc_err.pow(2)).mean()
                loss.backward()
                optimizer.step()
                total_loss += loss.item()
                pbar.set_postfix(loss=f"{loss.item():.4f}")

            # Unconditional now — "every 50 epochs" made sense at 500 epochs (4-clip
            # set) but would print at most twice at the handful of epochs a full-scale
            # run actually uses. The per-batch tqdm bar above covers within-epoch
            # progress; this is the persistent per-epoch record (tqdm's bar is cleared
            # after each epoch via leave=False, so this is what survives in a log file).
            print(f"Epoch {epoch+1}/{epochs} | Loss: {total_loss/len(dataloader):.4f}")

            if checkpoint_path is not None:
                Path(checkpoint_path).parent.mkdir(parents=True, exist_ok=True)
                torch.save({
                    "epoch": epoch,
                    "model_state_dict": self.model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                }, checkpoint_path)

    def encode(self, motion: np.ndarray) -> np.ndarray:
        self.model.eval()
        T = motion.shape[0]
        # Pad to multiple of 2 for CNN (matches the encoder's 2x downsampling)
        pad_len = (2 - (T % 2)) % 2
        if pad_len > 0:
            motion = np.pad(motion, ((0, pad_len), (0, 0)), mode='edge')
            
        x = torch.tensor(motion, dtype=torch.float32).unsqueeze(0).permute(0, 2, 1).to(self.device)
        with torch.no_grad():
            tokens = self.model.encode_to_tokens(x)
        # (1, T, Q) -> (T, Q): one row per temporal block, one column per RVQ level
        return tokens.squeeze(0).cpu().numpy().astype(np.int32)

    def decode(self, tokens: np.ndarray) -> np.ndarray:
        """tokens: (T, Q) int array — Q residual-VQ levels per temporal block."""
        self.model.eval()
        t_tensor = torch.tensor(tokens, dtype=torch.long).unsqueeze(0).to(self.device)
        with torch.no_grad():
            motion = self.model.decode_from_tokens(t_tensor)
        # Safely squeeze ONLY the batch dimension
        return motion.squeeze(0).permute(1, 0).cpu().numpy()

    def save(self, path: str | Path) -> None:
        torch.save(self.model.state_dict(), path)

    def load(self, path: str | Path) -> None:
        state = torch.load(path, map_location=self.device)
        # The level count lives in the weights (quantizer.layers.<i>.*), so callers never
        # have to pass it (or get it wrong) just to load: rebuild the model to match.
        n_levels = 1 + max(int(m.group(1)) for k in state
                           for m in [re.match(r"quantizer\.layers\.(\d+)\.", k)] if m)
        input_dim = state["encoder.0.weight"].shape[1]
        hidden_dim = state["encoder.0.weight"].shape[0]
        latent_dim = state["encoder.4.weight"].shape[0]
        codebook_size = state["quantizer.layers.0._codebook.embed"].shape[-2]
        causal = "decoder.up.weight" in state
        if causal and "decoder.future" not in state:          # causal decoders saved before the future option
            state["decoder.future"] = torch.tensor(0)
        dec_kw = dict(dec_hidden=state["decoder.up.weight"].shape[0] // 2, dec_future=int(state["decoder.future"])) if causal else {}
        if (causal or isinstance(self.model.decoder, CausalDecoder) or n_levels != self.num_quantizers or input_dim != self.model.encoder[0].in_channels
                or hidden_dim != self.model.encoder[0].out_channels
                or latent_dim != self.model.encoder[4].out_channels
                or codebook_size != self.n_clusters):
            self.n_clusters = codebook_size
            self.model = MotionVQVAE(input_dim=input_dim, hidden_dim=hidden_dim, latent_dim=latent_dim,
                                     codebook_size=codebook_size, num_quantizers=n_levels,
                                     causal_decoder=causal, **dec_kw).to(self.device)
        self.model.load_state_dict(state)




def motion_ids_to_smplx(motion_ids, tokenizer_path, normalizer_path, smooth_sigma=0.0, decode_translation=False):
    """(T, Q) motion-token ids -> (2T, 159) SMPL-X array (global_orient, body+hands, transl)."""
    motion_tok = VQVAETokenizer()
    motion_tok.load(tokenizer_path)
    if motion_tok.num_quantizers != motion_ids.shape[1]:
        raise ValueError(f"{tokenizer_path} has {motion_tok.num_quantizers} RVQ levels but the ids have "
                         f"{motion_ids.shape[1]}; they must match (and match training).")
    norm = Normalizer()
    norm.load(normalizer_path)

    motion_feat = motion_tok.decode(motion_ids)
    motion_feat = (motion_feat * norm.std) + norm.mean
    motion_feat = smooth_features(motion_feat, smooth_sigma)

    # motion_feat layout matches preprocess_motion's output (162 dims); features_to_smplx
    # undoes the global_orient encoding this tokenizer was trained with (6D, or sin/cos for
    # older runs — recorded in normalizer.npz). Translation was trained clip-relative.
    smplx_feat = features_to_smplx(motion_feat, norm.orient_repr, norm.pose_repr)
    global_orient = smplx_feat[:, 0:3]
    body_and_hands = smplx_feat[:, 3:156]
    transl = smplx_feat[:, 156:159]

    # By default the decoded translation is DISCARDED and the root held fixed. Measured (GT
    # tokens -> decode, i.e. the best any generator could do): the decoded root jitters by tens of
    # cm to metres — a speaker who really moved 12 cm decoded to a 2.4 m wander / 10.5 m of
    # path — because 3 of 162 channels normalized by a ~1 m dataset std leave real cm-scale
    # motion far below the tokenizer's noise floor. That single channel was ~60-90% of the
    # total MPJPE (pose alone: 64-76 mm on 4 clips, ~155-160 mm on 100 rows), and
    # dropping it from the tokenizer doesn't change pose quality (64 vs 70 mm). Pass
    # --decode_translation to get the old behavior.
    #
    # Root translation is physically low-frequency (a body can't oscillate its
    # pelvis several cm per frame), but codebook quantization noise on the transl
    # channels un-normalizes into exactly that kind of frame-level wobble, which
    # renders as the character floating/gliding. A centered moving average
    # (~0.5s at 30fps output) removes the wobble while preserving real walking
    # trajectories, which live at much lower frequencies. Measured on real data:
    # widening from 11->15 improves jitter and GT-velocity correlation with no
    # added lag; lag starts appearing beyond ~19, so this is deliberately not
    # wider despite further (diminishing) correlation gains out there.
    win = 15
    if not decode_translation:
        transl = np.zeros_like(transl)
    elif len(transl) >= win:
        kernel = np.ones(win) / win
        pad = win // 2
        padded = np.pad(transl, ((pad, pad), (0, 0)), mode="edge")
        transl = np.stack(
            [np.convolve(padded[:, c], kernel, mode="valid") for c in range(3)], axis=-1
        )

    return np.concatenate([global_orient, body_and_hands, transl], axis=-1)
