#!/bin/bash
# UpBeat on BEAT2 speaker 2: the chain used for the paper, stage by stage. Run from the repository root after
# recipes/embody.sh has trained the Embody 3D teacher and online base (BEAT2 models are fine-tuned from them).
# usage: bash recipes/beat2.sh <stage>     stages, in order:
#   convert  windows  tokenizer  data  decoder  stream  teacher  online  distill <seed> (seeds 0-9)  soup  eval
# Set BEAT2_DIR to the BEAT2 root (beat_english_v2.0.0) and, for eval, EMAGE_CODE / EMAGE_TOOLS / EMAGE_PY (see beat2/score.py).
set -e
B=work/beat2; C=checkpoints
export STREAM_BS=8
ft="--epochs 60 --lr 1e-4 --warmup 200 --patience 5 --hist_drop 0.2 --local_audio --audio_drop 0.3 --cond_drop 0.1"
win="--splits $B/split --gate none --stride 2"

case $1 in
convert)    # BEAT2 -> our layout, standard split of speaker 2 (107 train, 8 val, 15 test recordings)
    python beat2/convert.py ${BEAT2_DIR:?set BEAT2_DIR} $B ;;
windows)    # every 10 s window with a 2 s stride (5,572 training windows) and the 52 val windows
    python prepare/build_windows.py $B/dense $win --windows_only ;;
tokenizer)  # BEAT2 motion tokenizer (hand weight 1.0: the hands dominate BEAT2's FGD)
    python train/train_tokenizer.py $B/dense $C/b2_tokenizer_sym --epochs 150 --hand_weight 1.0 ;;
data)       # motion tokens and full-window HuBERT features
    python prepare/build_windows.py $B/dense $win --tok_dir $C/b2_tokenizer_sym ;;
decoder)    # zero-look-ahead causal decoder (--future 1 / 2 give the 67 / 133 ms decoders of the BEAT2 table)
    python train/train_causal_decoder.py $C/b2_tokenizer_sym $C/b2_tokenizer --data $B/dense --hand_weight 1.0 --epochs 40 ;;
stream)     # streamed (zero-look-ahead) HuBERT features of all training and val windows
    python prepare/stream_train_features.py $B/dense $B/stream --n_train 100000 ;;
teacher)    # offline teacher: the Embody 3D teacher fine-tuned on speaker 2
    python train/train_model.py --data_dir $B/dense --out_dir $C/b2_teacher $ft --init $C/teacher/best ;;
online)     # online base: the Embody 3D online base fine-tuned on speaker 2's streamed features
    python train/train_model.py --data_dir $B/stream --out_dir $C/b2_online_base $ft --causal_audio --init $C/online_base/best ;;
distill)    # on-policy privileged distillation (forward KL, 1500 steps); one run per seed (paper: seeds 0-9)
    s=${2:?seed}
    python train/distill.py --student $C/b2_online_base/best --teacher $C/b2_teacher/best --s_data $B/stream \
        --t_data $B/dense --out_dir $C/b2_student_s$s --steps 1500 --batch 24 --kl_w 0 --fwd_w 1 \
        --keep_eval60 --val_rows 52 --seed $s ;;
soup)       # UpBeat (BEAT2) = the weight average of the 10 distillation runs (best by val KL of each)
    python train/soup.py $C/b2_upbeat $(for s in 0 1 2 3 4 5 6 7 8 9; do echo $C/b2_student_s$s/best; done) ;;
eval)       # whole test recordings, zero look-ahead (streamed audio, causal decoder, one-sided smoothing),
            # T 1.0 with adaptive guidance in [1, 2], 6 unseeded draws, heading fix, then EMAGE's FGD / BC / L1div
    for d in 0 1 2 3 4 5; do
        o=gen/b2_upbeat/d$d
        python beat2/generate.py $C/b2_upbeat $C/b2_tokenizer $B $o --stream --temperature 1.0 --adapt 1 2 \
            --sigma -2.5 --seed_frames 0 --draw $d
        python beat2/heading_fix.py $o ${o}_hf 2 --anchor $BEAT2_DIR
        ${EMAGE_PY:-python} beat2/score.py $BEAT2_DIR $B/split/recordings.csv ${o}_hf --jaw gt
        ${EMAGE_PY:-python} beat2/jerk.py $BEAT2_DIR $B/split/recordings.csv ${o}_hf
    done ;;
*)  sed -n 2,6p "$0"; exit 1 ;;
esac
