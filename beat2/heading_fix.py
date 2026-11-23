"""Heading-drift correction for BEAT2 outputs (applied to every reported BEAT2 result).
beat2/generate.py chains 10 s windows, each relative to the previous window's heading, so small turns add up over a
recording. This pulls the root yaw back toward the starting heading: drift d(t) = causal exponential average of
(yaw(t) - yaw(0)) with time constant <tau> s, and the root (and the translation, about the start position) is turned
by -d(t) about the vertical. It uses only the generated motion up to frame t, so it adds no look-ahead.
tau 0 removes all yaw change. --anchor <beat2 dir>: yaw(0) is the real first frame's heading (every draw is already
placed at that heading, so this adds no input). We use tau 2 with --anchor.

usage: python beat2/heading_fix.py <in_dir> <out_dir> <tau_sec> [--anchor <beat_english_v2.0.0 dir>]
"""
import os, sys, glob
import numpy as np
from scipy.spatial.transform import Rotation as R

src, out, tau = sys.argv[1], sys.argv[2], float(sys.argv[3])
anchor = sys.argv[sys.argv.index("--anchor") + 1] if "--anchor" in sys.argv else None
os.makedirs(out, exist_ok=True)
a = 0.0 if tau <= 0 else 1.0 - np.exp(-1.0 / (30 * tau))
for f in sorted(glob.glob(f"{src}/*_output.npz")):
    d = dict(np.load(f, allow_pickle=True))
    p = d["poses"].astype(np.float64).copy()
    fw = R.from_rotvec(p[:, :3]).apply([0, 0, 1.0])
    y0 = np.arctan2(fw[0, 0], fw[0, 2])
    if anchor:
        g0 = np.load(f"{anchor}/smplxflame_30/{os.path.basename(f)[:-len('_output.npz')]}.npz")["poses"][0, :3]
        fg = R.from_rotvec(g0).apply([0, 0, 1.0]); y0 = np.arctan2(fg[0], fg[2])
    y = np.unwrap(np.arctan2(fw[:, 0], fw[:, 2]))
    y = y - y0 - 2 * np.pi * np.round((y[0] - y0) / (2 * np.pi))
    if tau <= 0:
        dr = y
    else:
        dr = np.zeros_like(y)
        for t in range(1, len(y)):
            dr[t] = dr[t - 1] + a * (y[t] - dr[t - 1])
    fix = R.from_euler("y", -dr)
    p[:, :3] = (fix * R.from_rotvec(p[:, :3])).as_rotvec()
    d["poses"] = p.astype(d["poses"].dtype)
    if "trans" in d and len(d["trans"]) == len(p):
        tr = d["trans"].astype(np.float64)
        d["trans"] = (fix.apply(tr - tr[0]) + tr[0]).astype(d["trans"].dtype)
    np.savez(f"{out}/{os.path.basename(f)}", **d)
print(f"{out}: tau {tau}")
