"""Jerk ratio (generated / real) of each system in one evaluation-group directory: per window, the mean jerk (third
difference) of the 22 SMPL-X body joints, root-relative, of the generated motion over that of the real motion of the
same window (evaluate_motion.py, root_relative dynamics); per mode, the median over windows, as in the paper.
Report it next to FD: FD rewards jitter.

usage: python e3d_online/jerk_ratio.py <gen_dir> <data_dir> <smplx_model_dir>
Prints one line per mode: JERK mode=<mode> jerk=<median ratio> n=<windows>
"""
import os, sys, re, csv, glob, logging
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import numpy as np

logging.disable(logging.WARNING)


def one(job):
    from evaluate_motion import evaluate
    npy, audio, start, smplx_dir = job
    subj_dir = os.path.dirname(os.path.dirname(audio))
    m = evaluate(os.path.dirname(subj_dir), os.path.basename(subj_dir), npy, smplx_dir, audio_path=None,
                 fps=30.0, max_seconds=10.0, gt_start_sec=start)
    return m["root_relative"]["dynamics"]["jerk_ratio_pred_over_gt"]


if __name__ == "__main__":
    ev, data, smplx_dir = sys.argv[1:4]
    va = list(csv.DictReader(open(f"{data}/val_windows.csv")))
    jobs, modes = [], []
    for p in sorted(glob.glob(f"{ev}/val*_*.npy")):
        mt = re.match(r"val(\d+)_(.+)_([A-Za-z0-9_.-]+?)\.npy$", os.path.basename(p))
        if mt and not p.endswith("_ids.npy"):
            r = va[int(mt.group(1))]
            jobs.append((p, r["audio_filename"], float(r["start_sec"]), smplx_dir)); modes.append(mt.group(3))
    with ProcessPoolExecutor(int(os.environ.get("WORKERS", 8))) as ex:
        vals = list(ex.map(one, jobs))
    by = defaultdict(list)
    for m, v in zip(modes, vals):
        by[m].append(v)
    for m in sorted(by):
        print(f"JERK mode={m} jerk={np.nanmedian(by[m]):.2f} n={len(by[m])}", flush=True)
