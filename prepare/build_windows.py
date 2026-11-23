"""Training and validation windows for UpBeat (Embody 3D), from the released splits.

Train: every 10 s window (stride --stride s) of every training recording (e3d_online/splits/train_recordings.txt).
--gate upper keeps the windows whose audio RMS is at least the recording's median window RMS; --gate lower keeps the
rest (UpBeat trains on both, as two directories). Val: the 531 windows of e3d_online/splits/eval_windows.csv.
  motion  sliced from the window start, preprocessed (6D rotations, facing and translation relative to the window's
          first frame), normalized and encoded into 8 RVQ levels at 15 fps by the motion tokenizer
  audio   HuBERT-large layer 12 over the window + 8 motion slots of tail, adjacent 50 fps frames averaged to 25 fps.
          These are full-window (offline) features, the teacher's input; the online student's streamed features are
          made by prepare/stream_train_features.py and prepare/stream_val_features.py.
--windows_only writes only train_windows.csv / val_windows.csv (what train/train_tokenizer.py needs).

usage: python prepare/build_windows.py <out_dir> [--root .] [--splits e3d_online/splits] [--tok_dir <tokenizer dir>]
         [--gate upper|lower|none] [--stride 10] [--windows_only]
Paths in the split files start with full_dataset/ (the Embody 3D root); --root is the directory that contains it.
"""
import os, sys, csv, json, argparse
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, ROOT)
import numpy as np
import soundfile as sf

ap = argparse.ArgumentParser()
ap.add_argument("out")
ap.add_argument("--root", default=".", help="directory that contains full_dataset/ (the Embody 3D root)")
ap.add_argument("--splits", default=os.path.join(ROOT, "e3d_online", "splits"))
ap.add_argument("--stride", type=float, default=10.0)
ap.add_argument("--gate", default="upper", choices=["upper", "lower", "none"],
                help="upper: windows at or above the recording's median RMS (default); lower: the rest; none: all")
ap.add_argument("--tok_dir", default="", help="motion tokenizer dir (tokenizer.pt + normalizer.npz)")
ap.add_argument("--windows_only", action="store_true", help="write the window lists only (for tokenizer training)")
ap.add_argument("--max_recs", type=int, default=0, help="smoke test: first N recordings only (val is cut to 32)")
args = ap.parse_args()
os.makedirs(args.out, exist_ok=True)
Q, L = 8, 8                                   # RVQ levels; motion slots of audio tail per window
T_M, FPS_M, FPS_RAW = 150, 15, 30
DUR = (T_M + L) / FPS_M                       # audio seconds per window (window + lookahead)
NF50 = int(DUR * 50) - 1                      # 50 fps HuBERT frames (529 at L=8)
NF = NF50 // 2                                # 25 fps frames stored


def candidates(rec):
    """(audio, motion_dir) -> [start_sec] of windows passing the RMS gate."""
    audio, mdir = rec
    try:
        info = sf.info(audio)
        wav, sr = sf.read(audio, dtype="float32", always_2d=True)
        wav = wav.mean(1)
        from upbeat.tokenizer import load_smplx_sequence
        n_mot = len(load_smplx_sequence(mdir))
    except Exception:
        return []
    starts, rms = [], []
    s = 0.0
    while s + DUR <= len(wav) / sr and round(s * FPS_RAW) + 2 * T_M <= n_mot:
        seg = wav[int(s * sr):int((s + 10) * sr)]
        starts.append(s); rms.append(float(np.sqrt(np.mean(seg.astype(np.float64) ** 2))))
        s += args.stride
    if not starts:
        return []
    gate = np.median(rms)
    if args.gate == "none":
        return starts
    if args.gate == "lower":
        return [st for st, r in zip(starts, rms) if not (r >= gate and r > 0)]
    return [st for st, r in zip(starts, rms) if r >= gate and r > 0]


def main():
    import torch
    from upbeat.features import read_window, HubertFeaturizer
    from upbeat.tokenizer import VQVAETokenizer, Normalizer, load_smplx_sequence, preprocess_motion
    path = lambda rec: os.path.normpath(os.path.join(args.root, rec))
    recs = [path(l.strip()) for l in open(f"{args.splits}/train_recordings.txt") if l.strip()]
    recs = sorted((a, os.path.dirname(os.path.dirname(a))) for a in recs)
    if args.max_recs:
        recs = recs[:args.max_recs]
    with ProcessPoolExecutor(32) as ex:
        starts = list(ex.map(candidates, recs, chunksize=8))
    wins = [(a, m, s) for (a, m), ss in zip(recs, starts) for s in ss]
    print(f"{len(recs)} recordings -> {len(wins)} windows ({len(wins) * 10 / 3600:.1f} h)", flush=True)
    va = [(path(r["recording"]), float(r["start_sec"])) for r in csv.DictReader(open(f"{args.splits}/eval_windows.csv"))]
    nva = 32 if args.max_recs else len(va)
    va = va[:nva]
    with open(f"{args.out}/train_windows.csv", "w", newline="") as f:
        csv.writer(f).writerows([("audio_filename", "start_sec")] + [(a, s) for a, _, s in wins])
    with open(f"{args.out}/val_windows.csv", "w", newline="") as f:
        csv.writer(f).writerows([("audio_filename", "start_sec")] + va)
    if args.windows_only:
        print(f"wrote the window lists to {args.out}", flush=True)
        return

    tok_dir = args.tok_dir
    tok = VQVAETokenizer(num_quantizers=Q); tok.load(f"{tok_dir}/tokenizer.pt")
    norm = Normalizer(); norm.load(f"{tok_dir}/normalizer.npz")
    def encode(ws, fp16):
        """10 s of motion from each window start -> (T_M, Q) tokens (train features pass through float16, as in our
        tokenizer's feature cache, so the tokens are exactly those UpBeat was trained on)"""
        mot = np.full((len(ws), T_M, Q), -1, np.int16)
        cur, seq = None, None
        for i, (mdir, s) in enumerate(ws):
            if mdir != cur:
                cur, seq = mdir, load_smplx_sequence(mdir)
            off = round(s * FPS_RAW)
            x = preprocess_motion(seq[off:off + 2 * T_M], norm.orient_repr, norm.pose_repr)
            x = x.astype(np.float16).astype(np.float32) if fp16 else x.astype(np.float32)
            c = tok.encode(norm.transform(x))[:T_M]
            mot[i, :len(c)] = c
            if i % 5000 == 0:
                print(f"motion {i}/{len(ws)}", flush=True)
        return mot
    np.save(f"{args.out}/train_motion.npy", encode([(m, s) for _, m, s in wins], True))
    np.save(f"{args.out}/val_motion.npy", encode([(os.path.dirname(os.path.dirname(a)), s) for a, s in va], False))

    feat = HubertFeaturizer()

    def hubert(split, ws):
        out = np.lib.format.open_memmap(f"{args.out}/{split}_hubert.npy", "w+", np.float16, (len(ws), NF, 1024))
        with ThreadPoolExecutor(16) as ex:
            nxt = ex.map(lambda w: read_window(w[0], w[1], DUR), ws[0:16])
            for i in range(0, len(ws), 16):
                wavs = list(nxt)
                if i + 16 < len(ws):
                    nxt = ex.map(lambda w: read_window(w[0], w[1], DUR), ws[i + 16:i + 32])
                h = feat(np.stack(wavs))[:, :2 * NF].astype(np.float32)
                out[i:i + len(wavs)] = ((h[:, 0::2] + h[:, 1::2]) / 2).astype(np.float16)
                if i % 3200 == 0:
                    print(f"{split} hubert {i}/{len(ws)}", flush=True)
        out.flush()

    hubert("val", va)
    hubert("train", [(a, s) for a, _, s in wins])
    json.dump({"lookahead": L, "num_quantizers": Q, "hubert_fps": 25, "dense_stride": args.stride, "gate": args.gate,
               "tokenizer_dir": tok_dir, "orient_repr": norm.orient_repr},
              open(f"{args.out}/meta.json", "w"))
    print(f"built {args.out}: {len(wins)} train windows", flush=True)


if __name__ == "__main__":
    main()
