"""Generate motion for the E3D-Online evaluation windows with an UpBeat (or teacher / online base) checkpoint.

Writes one SMPL-X file per window and draw, in the format the benchmark reads:
  <out_dir>/val<val_index>_<subject>_<mode>.npy   (300, 159) axis-angle at 30 fps: global orientation, body, hands, translation
  <out_dir>/val<val_index>_<subject>_<mode>_ids.npy   the generated motion tokens (150, 8)

Modes (comma list):
  sample<T>[p<P>][f<n>][g<s>|a<gmin>-<gmax>][s<k>]
      T = sampling temperature, P = top-p (1 = off), f<n> = the first n motion slots forced to the real tokens (seeded
      evaluation; leave out for the main, unseeded protocol), g<s> = fixed guidance scale s, a<gmin>-<gmax> =
      uncertainty-adaptive guidance, s<k> = a further independent draw with the same settings.
      UpBeat's deployed decoding is sample1.3p1a2-5 (draws: sample1.3p1a2-5, sample1.3p1a2-5s1, ...).
  ceiling   the real tokens decoded (the tokenizer's reconstruction)
  static    the training mean pose held still

usage: python generate/generate.py <ckpt_dir> <data_dir> <tok_dir> <out_dir> --group 1 --modes sample1.3p1a2-5 [--sigma -2.5]
  <data_dir>   streamed validation features (prepare/stream_val_features.py) for online models; full-window ones
               (prepare/build_windows.py) for the offline teacher
  <tok_dir>    the motion tokenizer with the causal decoder (train/train_causal_decoder.py) for zero look-ahead output
  --sigma      render smoothing: negative = one-sided (causal) half-Gaussian, as used for every online result
"""
import os, sys, csv, re, argparse
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, ROOT)
import numpy as np
import torch
from upbeat.model import load_trained, generate
from upbeat.tokenizer import Normalizer, features_to_smplx, load_smplx_sequence, heading_yaw, motion_ids_to_smplx

ap = argparse.ArgumentParser()
ap.add_argument("ckpt"); ap.add_argument("data"); ap.add_argument("tok_dir"); ap.add_argument("out")
ap.add_argument("--group", type=int, default=1, help="evaluation group (1-7 are reported; 0 = development)")
ap.add_argument("--modes", default="sample1.3p1a2-5")
ap.add_argument("--sigma", type=float, default=-2.5)
ap.add_argument("--splits", default=os.path.join(ROOT, "e3d_online", "splits"))
ap.add_argument("--seed", type=int, default=-1, help=">= 0: seed every draw (reproducible); -1: unseeded, as in the paper")
args = ap.parse_args()
os.makedirs(args.out, exist_ok=True)
modes = args.modes.split(",")
tok, nz = f"{args.tok_dir}/tokenizer.pt", f"{args.tok_dir}/normalizer.npz"

va_w = list(csv.DictReader(open(f"{args.data}/val_windows.csv")))
va_f = np.load(f"{args.data}/val_hubert.npy", mmap_mode="r"); va_m = np.load(f"{args.data}/val_motion.npy")
pick = [int(r["val_index"]) for r in csv.DictReader(open(f"{args.splits}/eval_windows.csv")) if r["eval_group"] == str(args.group)]
assert pick, f"no windows in group {args.group}"

lm = io = bos = None
if set(modes) - {"ceiling", "static"}:
    lm, io, bos = load_trained(args.ckpt)
norm = Normalizer(); norm.load(nz)
static = features_to_smplx(np.repeat(np.asarray(norm.mean).reshape(1, -1), 300, 0), norm.orient_repr, norm.pose_repr)[:, :159]
static[:, 156:] = 0


def place(motion, audio, start):
    """6d_rel tokenizers decode facing +Z at frame 0 (the window's starting heading is removed in training): turn the
    output to the real person's starting heading (only the first frame's facing is used, as a seed pose would be)"""
    if norm.orient_repr != "6d_rel":
        return motion
    from scipy.spatial.transform import Rotation
    g0 = load_smplx_sequence(os.path.dirname(os.path.dirname(audio)))[round(start * 30)]
    rot = Rotation.from_euler("y", heading_yaw(g0[:3]))
    out = motion.copy()
    out[:, :3] = (rot * Rotation.from_rotvec(motion[:, :3])).as_rotvec()
    out[:, 156:159] = rot.apply(motion[:, 156:159])
    return out


MODE = re.compile(r"sample([0-9.]*)(?:p([0-9.]+))?(?:c(\d+))?(?:f(\d+))?(?:g([0-9.]+))?(?:a([0-9.]+)-([0-9.]+))?(?:s(\d+))?$")
for i in pick:
    w, f, m = va_w[i], va_f[i], va_m[i]
    audio, start = w["audio_filename"], float(w["start_sec"])
    subj = os.path.basename(os.path.dirname(os.path.dirname(audio)))
    for j, mode in enumerate(modes):
        tag = f"val{i}_{subj}_{mode}"
        npy = f"{args.out}/{tag}.npy"
        if os.path.exists(npy):
            continue
        if mode == "static":
            np.save(npy, place(static, audio, start)); continue
        if mode == "ceiling":
            ids = m[(m >= 0).all(1)].astype(np.int64)
        else:
            mt = MODE.match(mode)
            assert mt, f"unknown mode {mode}"
            kw = {"temperature": float(mt.group(1) or 1)}
            if mt.group(2):
                kw["top_p"] = float(mt.group(2))
            if mt.group(3):
                kw["temp_levels"] = int(mt.group(3))
            if mt.group(4):
                kw["prefix"] = m[:int(mt.group(4))].astype(np.int64)
            if mt.group(5):
                kw["guidance"] = float(mt.group(5))
            if mt.group(6):
                kw["adapt"] = (float(mt.group(6)), float(mt.group(7)))
            if args.seed >= 0:
                torch.manual_seed(args.seed * 1_000_003 + i * 101 + j)
            ids = generate(lm, io, bos, f, do_sample=True, **kw)
        np.save(f"{args.out}/{tag}_ids.npy", ids)
        np.save(npy, place(motion_ids_to_smplx(ids, tok, nz, args.sigma), audio, start))
        print(f"generated {tag}", flush=True)
print(f"done: group {args.group}, {len(pick)} windows, modes {','.join(modes)} -> {args.out}")
