"""Speech representations: audio reading, HuBERT-large layer-12 features, and streamed (causal) features.

HubertFeaturizer.__call__ runs one pass over a whole window (the offline teacher's input). HubertFeaturizer.stream
computes, for every motion slot, a HuBERT pass over the audio up to the end of that slot only: the online model's
input, which carries no future audio.
"""
import os
import numpy as np
import torch

T_M, FPS_M = 150, 15                 # motion frames per 10 s window, motion fps (tokenizer 2x downsample of 30)
HUBERT, HUBERT_LAYER, HUBERT_FPS = "facebook/hubert-large-ll60k", 12, 50
DEFAULT_LOOKAHEAD = 8                # motion frames (0.53 s)


def read_window(path, start_sec, dur_sec, sr_out=16000):
    import soundfile as sf, librosa
    sr = sf.info(path).samplerate
    wav, _ = sf.read(path, start=int(start_sec * sr), frames=int(dur_sec * sr), dtype="float32", always_2d=True)
    wav = wav.mean(1)
    if sr != sr_out:
        wav = librosa.resample(wav, orig_sr=sr, target_sr=sr_out)
    n = int(dur_sec * sr_out)
    return np.pad(wav, (0, max(0, n - len(wav))))[:n]      # zero-pad past the end of the file


class HubertFeaturizer:
    def __init__(self, device="cuda"):
        from transformers import HubertModel
        self.model = HubertModel.from_pretrained(HUBERT).to(device).eval().half()
        self.device = device

    @torch.no_grad()
    def __call__(self, wavs: np.ndarray) -> np.ndarray:
        """(B, samples) 16 kHz -> (B, frames, 1024) fp16, frames = samples // 320 - 1."""
        x = torch.tensor(wavs, device=self.device)
        x = (x - x.mean(1, keepdim=True)) / (x.std(1, keepdim=True) + 1e-5)
        h = self.model(x.half(), output_hidden_states=True).hidden_states[HUBERT_LAYER]
        return h.float().cpu().numpy().astype(np.float16)

    @torch.no_grad()
    def stream(self, wav: np.ndarray, nf: int, slots: int, bs: int = int(os.environ.get("STREAM_BS", 8))) -> np.ndarray:
        """Causal 25 fps features (nf, 1024) for one window, as an online system would have them: HuBERT is
        bidirectional, so __call__'s frame t depends on audio after t. Here the 25 fps frames pooled into
        motion slot j (SmallS2M.encode_audio: adaptive pool nf -> slots) come from a HuBERT pass over the
        audio up to the end of slot j ((j + 1) / 15 s), the rest replaced by silence; each frame is kept
        from the first slot that uses it.
        The slots are processed in batches of bs, each zero-padded to the longest cut in the batch; HuBERT is
        bidirectional, so the padding (silence, never future audio) changes the values slightly with bs. All UpBeat
        training and evaluation features were made with bs = 8 (the default; env STREAM_BS)."""
        out = np.zeros((nf, 1024), np.float32)
        done = 0
        jobs = []                                                   # (cut in samples, first frame, end frame)
        for j in range(slots):
            e = min(nf, -(-(j + 1) * nf // slots))
            if e > done:
                jobs.append((min(len(wav), round((j + 1) * 16000 / FPS_M)), done, e)); done = e
        for b in range(0, len(jobs), bs):
            n = max(jobs[min(b + bs, len(jobs)) - 1][0], 400 + 320 * jobs[min(b + bs, len(jobs)) - 1][2] * 2)
            x = np.zeros((len(jobs[b:b + bs]), min(len(wav), n)), np.float32)   # silence only up to the batch's need
            for k, (cut, _, _) in enumerate(jobs[b:b + bs]):
                w = wav[:cut]; x[k, :cut] = (w - w.mean()) / (w.std() + 1e-5)
            x = torch.tensor(x, device=self.device).half()
            h = self.model(x, output_hidden_states=True).hidden_states[HUBERT_LAYER].float()
            h = h[:, :min(2 * nf, h.shape[1] // 2 * 2)]
            h = ((h[:, 0::2] + h[:, 1::2]) / 2).cpu().numpy()
            for k, (_, s, e) in enumerate(jobs[b:b + bs]):
                out[s:e] = h[k, s:e]
        return out.astype(np.float16)


def n_hubert_frames(lookahead):
    return int((T_M + lookahead) / FPS_M * HUBERT_FPS) - 1
