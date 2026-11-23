"""Streamed (zero-look-ahead) speech representations of the validation windows, the online models' evaluation input.
The online model masks audio slots after slot t, but full-window HuBERT features come from one bidirectional pass over
the whole window, so slot t would already carry future audio (6.9 s of look-ahead in our audit). HubertFeaturizer.stream
recomputes the features pooled into each motion slot from the audio up to the end of that slot only.
Writes <out_dir>/ = <data_dir> (prepare/build_windows.py) with val_hubert.npy replaced by streamed features of every
validation window; the other files are symlinked. --rows a:b streams only rows a..b-1 (to split the work over several
processes; run the first one alone until it has created <out_dir>/val_hubert.npy).
--check: on one window, replace the audio after slot 80 by noise and report how much the features of slots < 80
change (full-window features: > 0; streamed: 0).

usage: python prepare/stream_val_features.py <data_dir> <out_dir> [--rows a:b] [--check]
"""
import os, sys, csv, json, random, argparse
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, ROOT)
import numpy as np
from upbeat.features import read_window, HubertFeaturizer, T_M, FPS_M

ap = argparse.ArgumentParser()
ap.add_argument("data"); ap.add_argument("out"); ap.add_argument("--check", action="store_true")
ap.add_argument("--rows", default="", help="a:b, stream these rows only (the output must exist)")
args = ap.parse_args()
L = json.load(open(f"{args.data}/meta.json"))["lookahead"]
DUR, S = (T_M + L) / FPS_M, T_M + L
va_w = list(csv.DictReader(open(f"{args.data}/val_windows.csv")))
va_f = np.load(f"{args.data}/val_hubert.npy", mmap_mode="r")
NF = va_f.shape[1]
feat = HubertFeaturizer()


def pooled(wav):
    h = feat(wav[None])[0, :2 * NF].astype(np.float32)
    return (h[0::2] + h[1::2]) / 2


def slot_frames(j):                                   # 25 fps frames before slot j's first frame
    return j * NF // S


if args.check:
    w = read_window(va_w[0]["audio_filename"], float(va_w[0]["start_sec"]), DUR)
    w2 = w.copy(); cut = round(80 * 16000 / FPS_M); w2[cut:] = np.random.default_rng(0).normal(0, w.std(), len(w) - cut)
    a = slot_frames(80)
    old = np.abs(pooled(w)[:a] - pooled(w2)[:a]).max()
    new = np.abs(feat.stream(w, NF, S)[:a].astype(np.float32) - feat.stream(w2, NF, S)[:a].astype(np.float32)).max()
    ref = np.abs(pooled(w)[:a]).mean()
    full = np.abs(pooled(w) - feat.stream(w, NF, S).astype(np.float32)).mean()
    print(f"CHECK future audio changed after slot 80: max change of frames < slot 80: old {old:.4f}, streamed {new:.4f} "
          f"(mean |feature| {ref:.3f}); old vs streamed, same audio: mean |diff| {full:.3f}", flush=True)
    sys.exit(0)

os.makedirs(args.out, exist_ok=True)
for f in os.listdir(args.data):
    if f != "val_hubert.npy" and not os.path.exists(f"{args.out}/{f}"):
        os.symlink(os.path.abspath(f"{args.data}/{f}"), f"{args.out}/{f}")
r0, r1 = map(int, args.rows.split(":")) if args.rows else (0, len(va_w))
if not os.path.exists(f"{args.out}/val_hubert.npy"):
    np.lib.format.open_memmap(f"{args.out}/val_hubert.npy", "w+", np.float16, va_f.shape).flush()
out = np.load(f"{args.out}/val_hubert.npy", mmap_mode="r+")
for i in range(r0, min(r1, len(va_w))):
    out[i] = feat.stream(read_window(va_w[i]["audio_filename"], float(va_w[i]["start_sec"]), DUR), NF, S)
    if i % 50 == 0:
        print(f"streamed {i + 1}/{len(va_w)}", flush=True)
out.flush()
print(f"wrote {args.out}/val_hubert.npy (rows {r0}..{min(r1, len(va_w)) - 1} streamed)", flush=True)
