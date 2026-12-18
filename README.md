# UpBeat: Learning to Move Without Looking Ahead for Streaming Co-Speech Motion Generation

Md Mubtasim Ahasan, Pranjal Kumar Nandi, Aman Chadha, Amin Ahsan Ali, Md Mofijul Islam, A K M Mahbubur Rahman

[Paper (arXiv:2612.12298)](https://arxiv.org/abs/2612.12298) | [Project page](https://mubtasimahasan.github.io/UpBeat/) | [Weights](https://huggingface.co/mubtasim/UpBeat) | [E3D-Online dataset](https://huggingface.co/datasets/mubtasim/E3D-Online)

Code for **UpBeat**, an online speech-to-motion model whose every output frame depends only on speech heard so far,
together with the **E3D-Online** benchmark and the **look-ahead audit** introduced in the paper.

- **UpBeat** generates full-body SMPL-X motion from live speech with zero audio look-ahead. A causal transformer reads
  streamed HuBERT representations and predicts residual-VQ motion codes slot by slot, and a causal decoder streams the
  poses. Training uses on-policy privileged distillation from an offline teacher that hears the future, plus
  predict-ahead training. Decoding uses uncertainty-adaptive guidance.
- **E3D-Online** is a conversational benchmark on Embody 3D. It provides fixed splits, 420 evaluation windows with
  speaking and listening labels, a speech-match model, and metrics for speech match, FD, jerk ratio and signed lead/lag.
- **The look-ahead audit** measures, by perturbation, how far into the future any system's output depends. It needs
  only the ability to run the system.

## Repository layout

| Folder | Contents |
|---|---|
| `upbeat/` | The library: generator (`model.py`), motion tokenizer and causal decoder (`tokenizer.py`), audio reading, HuBERT features and streamed features (`features.py`) |
| `prepare/` | Data preparation: training and validation windows, motion tokens, full-window and streamed speech representations |
| `train/` | Tokenizer, causal decoder, generator (teacher and online model), on-policy privileged distillation, weight averaging |
| `generate/` | Generation for the evaluation windows (`generate.py`) and minutes-long continuous streaming (`stream.py`) |
| `e3d_online/` | E3D-Online: splits, evaluation windows, metrics, and the trained speech-match model (`weights/`) |
| `audit/` | The look-ahead audit as a standalone tool (`lookahead_audit.py`), and its probes for our audio path and decoder |
| `beat2/` | BEAT2 conversion, generation, heading-drift fix and scoring with EMAGE's evaluation tools |
| `recipes/` | The full chains used in the paper, stage by stage: `embody.sh` (Embody 3D) and `beat2.sh` (BEAT2 speaker 2) |
| `docs/` | Project page with videos (served by GitHub Pages) |

## Installation

Python 3.10 and a CUDA GPU. Then:
```bash
pip install -r requirements.txt
```
HuBERT-large (`facebook/hubert-large-ll60k`) is downloaded by `transformers` on first use. Jerk and joint metrics
need the SMPL-X model files (obtain them from the SMPL-X website).

## Data

E3D-Online uses the audio and SMPL-X packs of four Embody 3D parts: DAYLIFE, DYADIC, MULTIPERSON and SCENARIOS
(about 230 GB zipped). Request access on the [Embody 3D page](https://www.meta.com/emerging-tech/codec-avatars/embody-3d),
download those eight zip files, and unzip them into one folder:
```bash
cd /path/to/embody3d
for f in embody_3d__*_audio.zip embody_3d__*_smplx.zip; do unzip -q -n "$f"; done
cd /path/to/UpBeat && ln -s /path/to/embody3d full_dataset    # all split paths start with full_dataset/
```
The [dataset card](https://huggingface.co/datasets/mubtasim/E3D-Online) lists the files and has a script that checks
the data are complete. The splits are in
`e3d_online/splits/` (also on Hugging Face as
[mubtasim/E3D-Online](https://huggingface.co/datasets/mubtasim/E3D-Online), loadable with `datasets.load_dataset`):
- `train_recordings.txt` (9,414 tracks) and `val_recordings.txt` (531 tracks). Validation conversations are disjoint
  from training.
- `eval_windows.csv`: one 10 s window per validation track, with its evaluation group and speaking / listening label.
  Group 0 (60 windows) was used for development. **Report groups 1 to 7 (420 windows).**

## E3D-Online: evaluate a system

Write one file per window and draw, `val<val_index>_<any>_<mode>.npy`: an array `(300, >=156)` of SMPL-X axis-angle
parameters at 30 fps covering the 10 s window. The order is global orientation (3), body (63), left hand (45) and
right hand (45), optionally followed by translation. Further draws are named `<mode>s1`, `<mode>s2`, and so on.
Use one directory per evaluation group.
```bash
python e3d_online/build_audio_features.py work/bench          # speech-match inputs of the 531 windows
python e3d_online/speech_activity.py work/bench               # speaking / listening labels
python e3d_online/speech_match.py score e3d_online/weights/matcher.pt work/bench gen/grp1    # MATCH: clip_top5 = speech match
python e3d_online/motion_metrics.py gen/grp1 work/bench                                       # DIST: FD (DISTSUB per subset)
python e3d_online/jerk_ratio.py gen/grp1 work/bench <smplx_model_dir>                         # JERK: jerk ratio
python e3d_online/lead_lag.py gen/grp1,...,gen/grp7 <mode> work/bench                         # LEADLAGSUB / LAGWIN: signed lag
python e3d_online/paired_bootstrap.py gen/grp1,...,gen/grp7 base/grp1,...,base/grp7 work/bench <modeA> <modeB>   # paired 95% CI
```
- **Speech match:** for each 3 s motion crop, the speech-match model ranks the window's own audio among the same crop
  of all 60 windows of the group; we report top-5 accuracy, averaged over the 7 groups and over draws. `mode=gt` (real
  motion) and `mode=other_gt` (real motion of another window) are printed as references.
- **FD:** Fréchet distance on pose PCA (16 components) plus head, upper-body and hand speeds, with the reference
  statistics in `e3d_online/weights/motion_reference.npz`. FD rewards jitter, so always report the jerk ratio next to it.
- **Jerk ratio:** the mean jerk of the 22 body joints (root-relative, SMPL-X forward kinematics) of the generated
  motion over that of the real motion of the same window. We report the median over windows.
- **Lead/lag:** the lag that maximises the cross-correlation between the speaker's loudness and the motion speed.
  Negative values mean the motion leads the speech.

## Look-ahead audit

```python
from audit.lookahead_audit import audit
res = audit(run, wavs, sr=16000, fps=15, cuts=(3.0, 5.0, 7.0), seed=0)   # run(wav, sr, seed) -> output frames
```
The audit runs the system twice with the same seed: once on the real audio, and once with the audio after a cut
replaced by noise. The first output frame that changes gives the look-ahead. A non-positive value is necessary for an
online system. `python audit/lookahead_audit.py` runs three toy systems: a causal one (-0.067 s), one with
two-sided smoothing over ±1 s (+0.933 s), and one with full-window normalisation (+6.933 s).
`audit/audio_probe.py` and `audit/decoder_probe.py` apply the audit to our audio path and to the motion decoder with
render smoothing.

## Training UpBeat

`recipes/embody.sh` runs the paper's chain one stage at a time:

| Stage | What it does |
|---|---|
| `windows`, `tokenizer`, `data`, `decoder` | Window lists; the RVQ motion tokenizer (8 levels x 1024 codes, 15 fps); motion tokens and full-window HuBERT; the causal decoder |
| `stream` | Streamed (zero-look-ahead) HuBERT representations, recomputed for every motion slot from the audio heard so far |
| `teacher` | Offline teacher on full-window representations (it hears the future; used only in training) |
| `online` | Online base model: causal over audio slots, fine-tuned on streamed representations |
| `distill <seed>` | On-policy privileged distillation with predict-ahead training (seeds 0 to 9 in the paper) |
| `soup` | UpBeat: the weight average of the 10 distillation runs |
| `eval` | Generation on groups 1 to 7 (6 unseeded draws, temperature 1.3, adaptive guidance in [2, 5]) and the metrics |
| `audit` | Look-ahead audit of the audio path and the decoder |

Notes:
- The deployed decoding mode is `sample1.3p1a2-5` (see `generate/generate.py` for the mode syntax). Online results
  use the causal decoder and one-sided render smoothing (`--sigma -2.5`).
- Our tokenizer was initialised from an earlier tokenizer trained on one window per recording. Training from scratch
  needs more epochs.
- `prepare/build_windows.py` reproduces our training and validation tokens exactly, given our tokenizer. HuBERT
  features match up to fp16 batching noise (correlation 0.9999995).
- Streamed features depend slightly on the batch size inside `HubertFeaturizer.stream`, because padding with silence
  passes through the bidirectional HuBERT. The padding never contains future audio. All paper features used 8, which
  is the default.
- Some options in the code (for example `--grpo_w`, `--anti_w`, `--onset`, `--partner`, the forecaster) belong to
  ablations reported in the supplementary material. UpBeat does not use them.

## BEAT2

`recipes/beat2.sh` runs the BEAT2 chain (speaker 2, standard split) one stage at a time, after the Embody 3D
`teacher` and `online` stages:

| Stage | What it does |
|---|---|
| `convert` | BEAT2 to the layout our loaders read, with split files for `prepare/build_windows.py` |
| `windows`, `tokenizer`, `data`, `decoder`, `stream` | 5,572 training windows (2 s stride); a BEAT2 motion tokenizer (hand weight 1.0); tokens and full-window HuBERT; the causal decoder; streamed HuBERT |
| `teacher`, `online` | The Embody 3D teacher and online base, fine-tuned on speaker 2 |
| `distill <seed>`, `soup` | Distillation (forward KL, 1500 steps), seeds 0 to 9, and their weight average |
| `eval` | Whole test recordings at zero look-ahead, T 1.0 with adaptive guidance in [1, 2], 6 unseeded draws, heading-drift fix, then FGD, BC and L1div with EMAGE's own tools |

`beat2/generate.py` chains 10 s windows with a 1 s overlap. `beat2/heading_fix.py` removes the heading drift that
chaining adds (causal, from the generated motion only). `beat2/score.py` and `beat2/jerk.py` score with EMAGE's
tools: set `EMAGE_CODE` and `EMAGE_TOOLS` to the PantoMatrix code and its evaluation tools, and `EMAGE_PY` to the
Python of the EMAGE environment. The 67 / 133 ms rows of the BEAT2 table use decoders trained with `--future 1` / `2`.
Our BEAT2 online base started from an earlier Embody 3D online base fine-tuned on 12k + 12k streamed windows (24k +
24k in `recipes/embody.sh`). The BEAT2 windows, tokens and HuBERT features from this code are identical to ours.

## Release status

The benchmark, the audit tool, the splits and the speech-match weights are complete. On our generated motion, the
benchmark reproduces the numbers of our internal evaluation exactly. The UpBeat code is the code used for the paper,
and both recipes rebuild our training data (tokens exactly; see the notes above for HuBERT). Trained checkpoints
(tokenizer, causal decoder, teacher, online base and UpBeat, for Embody 3D and BEAT2) are on Hugging Face at
[mubtasim/UpBeat](https://huggingface.co/mubtasim/UpBeat), in the `checkpoints/` layout the recipes use.

## Citation

```bibtex
@article{ahasan2026upbeat,
  title   = {UpBeat: Learning to Move Without Looking Ahead for Streaming Co-Speech Motion Generation},
  author  = {Ahasan, Md Mubtasim and Nandi, Pranjal Kumar and Chadha, Aman and Ali, Amin Ahsan and Islam, Md Mofijul and Rahman, A K M Mahbubur},
  journal = {arXiv preprint arXiv:2612.12298},
  year    = {2026}
}
```

## License

CC BY-NC 4.0 (see `LICENSE`), the same as Embody 3D. Embody 3D, BEAT2 and SMPL-X are subject to their own licenses.
