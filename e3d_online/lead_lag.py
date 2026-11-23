"""Signed speech-motion timing (O2): does the motion lead or lag the speech? People start gestures before the
speech they go with (McNeill's phonological synchrony rule; corpus studies), so an online model that only reacts
to audio it has heard should lag. Per window: the person's own loudness envelope a(t) and motion speed v(t)
(head, upper body, both hands; motion_metrics.py), both 30 fps and high-passed (1 s moving average
removed); the correlation of a(t) with v(t + lag) for lags -1..+1 s, averaged over windows. Reports the lag of the
peak of the mean curve (negative = motion LEADS speech, positive = motion lags) with a bootstrap 95% interval over
windows, and the peak correlation. Real motion of the same windows is the reference.

usage: python e3d_online/lead_lag.py <eval_dir>[,<eval_dir2>...] [mode prefix=sample1.3p1f15g3.5] [data=data]
"""
import os, sys, re, glob
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import csv
import numpy as np
import motion_metrics as mdm

evs = sys.argv[1].split(",")
prefix = sys.argv[2] if len(sys.argv) > 2 else "sample1.3p1f15g3.5"
data = sys.argv[3] if len(sys.argv) > 3 else "data"
va = list(csv.DictReader(open(f"{data}/val_windows.csv")))
LAGS = np.arange(-30, 31)


def subpeak(m):
    """sub-frame peak lag in frames (parabola through the peak and its two neighbours)"""
    k = int(np.nanargmax(m))
    if 0 < k < len(m) - 1:
        d = m[k - 1] - 2 * m[k] + m[k + 1]
        if d < 0:
            return LAGS[k] + 0.5 * (m[k - 1] - m[k + 1]) / d
    return float(LAGS[k])


def curve(a, v):
    a, v = mdm.highpass(a), mdm.highpass(v)
    out = []
    for L in LAGS:
        x, y = (a[:-L], v[L:]) if L > 0 else (a[-L:], v[:L]) if L < 0 else (a, v)
        n = min(len(x), len(y)); x, y = x[:n], y[:n]
        out.append(np.corrcoef(x, y)[0, 1] if x.std() > 1e-8 and y.std() > 1e-8 else np.nan)
    return np.array(out)


def summary(curves, name):
    C = np.array(curves)
    m = np.nanmean(C, 0); k = int(np.nanargmax(m))
    rng = np.random.default_rng(0)
    boots = [LAGS[int(np.nanargmax(np.nanmean(C[rng.integers(0, len(C), len(C))], 0)))] for _ in range(2000)]
    lo, hi = np.percentile(boots, [2.5, 97.5]) * 1000 / 30
    print(f"LEADLAG {name} peak_lag_ms={LAGS[k] * 1000 / 30:+.0f} 95%CI=[{lo:+.0f},{hi:+.0f}] peak_r={m[k]:.3f} "
          f"r_at0={m[30]:.3f} n={len(C)}", flush=True)
    pr = [np.nanmax(np.nanmean(C[rng.integers(0, len(C), len(C))], 0)) for _ in range(2000)]   # coupling CI
    print(f"COUPLING {name} peak_r={m[k]:.3f} 95%CI=[{np.percentile(pr, 2.5):.3f},{np.percentile(pr, 97.5):.3f}] n={len(C)}", flush=True)
    sb = [subpeak(np.nanmean(C[rng.integers(0, len(C), len(C))], 0)) for _ in range(2000)]
    print(f"LEADLAGSUB {name} peak_lag_ms={subpeak(m) * 1000 / 30:+.1f} 95%CI=[{np.percentile(sb, 2.5) * 1000 / 30:+.1f},"
          f"{np.percentile(sb, 97.5) * 1000 / 30:+.1f}] n={len(C)}", flush=True)
    # per-window lag distribution (sub-frame peak of each window's own curve, |lag| <= 1 s)
    pw = np.array([subpeak(c) for c in C if np.isfinite(c).sum() > 3 and np.nanmax(c) > 0]) * 1000 / 30
    pw = pw[np.isfinite(pw)]
    q =np.percentile(pw, [25, 50, 75]); bm = [np.median(pw[rng.integers(0, len(pw), len(pw))]) for _ in range(2000)]
    print(f"LAGWIN {name} median_ms={q[1]:+.1f} 95%CI=[{np.percentile(bm, 2.5):+.1f},{np.percentile(bm, 97.5):+.1f}] "
          f"IQR=[{q[0]:+.1f},{q[2]:+.1f}] frac_lead={np.mean(pw < 0):.3f} n={len(pw)}", flush=True)


files = {}
for ev in evs:
    for p in glob.glob(f"{ev}/val*_{prefix}*.npy"):
        m = re.match(rf"val(\d+)_.*?_({re.escape(prefix)}(?:s\d+)?)\.npy$", os.path.basename(p))
        if m and not p.endswith("_ids.npy"):
            files.setdefault(int(m.group(1)), []).append(p)
idx = sorted(files)
if os.environ.get("SUBSET"):   # speak / listen windows (own speech fraction >= / < 0.4, as match_bootstrap.py)
    sp = np.load(f"{data}/val_speech.npy")
    idx = [i for i in idx if (sp[i] >= 0.4) == (os.environ["SUBSET"] == "speak")]
real, gen = [], []
for i in idx:
    a_path, s = va[i]["audio_filename"], float(va[i]["start_sec"])
    loud = mdm.loudness(a_path, s, mdm.WIN)
    g = mdm.gt_window(a_path, s)
    real.append(curve(loud, mdm.speeds(g).sum(1)[:len(loud) - 1]))
    for p in files[i]:
        gen.append(curve(loud, mdm.speeds(np.load(p)[:mdm.WIN]).sum(1)[:len(loud) - 1]))
summary(real, "real")
summary(gen, f"{os.path.basename(evs[0])}:{prefix} ({len(gen) // max(1, len(idx))} draws)")
