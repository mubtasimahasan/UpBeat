"""Builds the evaluation data directory the metrics read, from splits/eval_windows.csv:
  <data>/val_windows.csv   audio_filename,start_sec (one row per evaluation window, val_index order)
  <data>/val_hubert.npy    (531, 525, 1024) fp16: HuBERT-large layer 12 at 50 fps over the 10 s window plus 0.53 s
                           (the speech-match model's audio input; a metric, so it may use the whole window)
Then run speech_activity.py <data> for <data>/val_speech.npy (speaking / listening split; also given in the csv).
Recording paths are relative to the Embody 3D root: run from the directory that contains full_dataset/.

usage: python e3d_online/build_audio_features.py <data_dir>
"""
import os, sys, csv
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
HUBERT, LAYER = "facebook/hubert-large-ll60k", 12
T_M, FPS_M, LOOKAHEAD, A_FPS = 150, 15, 8, 50
DUR = (T_M + LOOKAHEAD) / FPS_M
NF = int(DUR * A_FPS) - 1                                    # 525


def read_window(path, start_sec, dur_sec, sr_out=16000):
    import soundfile as sf, librosa
    sr = sf.info(path).samplerate
    wav, _ = sf.read(path, start=int(start_sec * sr), frames=int(dur_sec * sr), dtype="float32", always_2d=True)
    wav = wav.mean(1)
    if sr != sr_out:
        wav = librosa.resample(wav, orig_sr=sr, target_sr=sr_out)
    n = int(dur_sec * sr_out)
    return np.pad(wav, (0, max(0, n - len(wav))))[:n]


if __name__ == "__main__":
    out = sys.argv[1]; os.makedirs(out, exist_ok=True)
    rows = [(r["recording"], float(r["start_sec"])) for r in csv.DictReader(open(f"{HERE}/splits/eval_windows.csv"))]
    with open(f"{out}/val_windows.csv", "w", newline="") as f:
        csv.writer(f).writerows([("audio_filename", "start_sec")] + rows)
    from transformers import HubertModel
    model = HubertModel.from_pretrained(HUBERT).cuda().eval().half()
    o = np.lib.format.open_memmap(f"{out}/val_hubert.npy", "w+", np.float16, (len(rows), NF, 1024))
    with ThreadPoolExecutor(8) as ex:
        for i in range(0, len(rows), 16):
            wavs = list(ex.map(lambda w: read_window(w[0], w[1], DUR), rows[i:i + 16]))
            x = torch.tensor(np.stack(wavs), device="cuda")
            x = (x - x.mean(1, keepdim=True)) / (x.std(1, keepdim=True) + 1e-5)
            with torch.no_grad():
                h = model(x.half(), output_hidden_states=True).hidden_states[LAYER].float().cpu().numpy()
            o[i:i + len(wavs)] = h[:, :NF].astype(np.float16)
    o.flush(); print(f"wrote {out}/val_hubert.npy {o.shape}")
