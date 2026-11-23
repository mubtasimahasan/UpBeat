"""Look-ahead audit (main paper Sec. 3.2, Eq. 3): how far into the future does a system's output depend on its audio?

For an audio window a and a cut time tau, a~ equals a up to tau and Gaussian noise (with the window's standard deviation)
after it. The system runs on a and on a~ with the same random seed; t* is the first output frame that changes, and the
look-ahead at this cut is tau - (t* + 1) / f for an output rate f. The audit reports the maximum over windows and cuts.
A positive value shows that the system is not online; a non-positive value is necessary but not sufficient.

The audit needs only the ability to run a system: wrap it as run(wav, sr, seed) -> array (T, ...) of output frames at
rate f. Recompute every audio representation inside run() exactly as the system would (do not cache features).

usage as a library:
    from lookahead_audit import audit
    res = audit(run, wavs, sr=16000, fps=15, cuts=(3.0, 5.0, 7.0), seed=0)
    print(res["lookahead_s"])          # max over windows and cuts; res["per_cut"] has every (window, tau, t*, value)
self-test:  python audit/lookahead_audit.py
"""
import numpy as np


def cut_audio(wav, sr, tau, rng):
    out = np.array(wav, dtype=np.float32, copy=True)
    k = int(round(tau * sr))
    out[k:] = rng.standard_normal(len(out) - k).astype(np.float32) * (wav.std() + 1e-8)
    return out


def first_change(x, y, tol=1e-3):
    """index of the first frame where outputs x and y differ by more than tol (None if they never do)"""
    x, y = np.asarray(x, np.float64), np.asarray(y, np.float64)
    n = min(len(x), len(y))
    d = np.abs(x[:n] - y[:n]).reshape(n, -1).max(1)
    idx = np.nonzero(d > tol)[0]
    return int(idx[0]) if len(idx) else None


def audit(run, wavs, sr, fps, cuts=(3.0, 5.0, 7.0), seed=0, tol=1e-3, noise_seed=0):
    rng = np.random.default_rng(noise_seed)
    per_cut, best = [], -np.inf
    for w, wav in enumerate(wavs):
        ref = run(wav, sr, seed)
        for tau in cuts:
            t = first_change(ref, run(cut_audio(wav, sr, tau, rng), sr, seed), tol)
            val = None if t is None else tau - (t + 1) / fps
            per_cut.append({"window": w, "tau": tau, "t_star": t, "lookahead_s": val})
            if val is not None:
                best = max(best, val)
    return {"lookahead_s": None if best == -np.inf else float(best), "per_cut": per_cut}


if __name__ == "__main__":      # toy systems with known look-ahead
    sr, fps = 16000, 15
    hop = sr // fps
    rng = np.random.default_rng(1)
    wavs = [rng.standard_normal(10 * sr).astype(np.float32) for _ in range(3)]

    def frames(wav):             # per-frame log energy, frame k covers [k / fps, (k + 1) / fps)
        n = len(wav) // hop
        return np.log((wav[:n * hop].reshape(n, hop) ** 2).mean(1) + 1e-8)

    def causal(wav, sr, seed):   # frame k uses audio up to the end of frame k only
        return np.cumsum(frames(wav))

    def centered(wav, sr, seed, k=15):   # two-sided smoothing over +-1 s: 1 s look-ahead
        e = frames(wav)
        return np.convolve(np.pad(e, k, mode="edge"), np.ones(2 * k + 1) / (2 * k + 1), "valid")

    def full_window(wav, sr, seed):      # normalised by whole-window statistics (like a bidirectional encoder)
        e = frames(wav)
        return (e - e.mean()) / e.std()

    for name, f, expect in [("causal", causal, "-0.067: one frame, nothing after the cut"), ("+-1 s smoothing", centered, "+0.933: 1 s minus one frame"), ("full-window", full_window, "+6.933: the latest cut minus one frame")]:
        r = audit(f, wavs, sr, fps)
        print(f"{name:16s} look-ahead {r['lookahead_s']:+.3f} s (expected {expect})")
