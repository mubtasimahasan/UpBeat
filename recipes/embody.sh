#!/bin/bash
# UpBeat on Embody 3D (E3D-Online): the full chain used for the paper, stage by stage.
# Run from the repository root, in a directory layout where ./full_dataset is the Embody 3D root (a symlink is fine).
# usage: bash recipes/embody.sh <stage>     stages, in order:
#   windows  tokenizer  data  decoder  stream  teacher  online  distill <seed> (seeds 0-9)  soup  eval  [audit]
# Every stage writes under work/ (data) and checkpoints/ (models). GPU memory: one 48 GB GPU per training job.
set -e
W=work; C=checkpoints
export STREAM_BS=8            # batch size inside HubertFeaturizer.stream; all paper features used 8

base_args="--hist_drop 0.2 --local_audio --audio_drop 0.3 --extra_data $W/dense_lower --speech_rep 2"
pretrain() {   # <name> [extra args]: 18 epochs from scratch, then a 3-epoch fine-tune with condition dropout (guidance)
    n=$1; shift
    python train/train_model.py --data_dir $W/dense_upper --out_dir $C/$n-pre --epochs 18 \
        --patience 0 --warmup 2000 $base_args "$@"
    python train/train_model.py --data_dir $W/dense_upper --out_dir $C/$n --epochs 3 --lr 1e-4 \
        --warmup 200 --patience 0 --cond_drop 0.1 --init $C/$n-pre/best $base_args "$@"
}

case $1 in
windows)    # training window lists (every 10 s window, stride 10 s, above / below each recording's median loudness)
    python prepare/build_windows.py $W/dense_upper --gate upper --windows_only ;;
tokenizer)  # RVQ motion tokenizer: 8 levels x 1024 codes, 15 fps, facing relative to the window start.
            # Ours was initialised from an earlier tokenizer (--init); from scratch, train for more epochs.
    python train/train_tokenizer.py $W/dense_upper $C/tokenizer_sym --epochs 40 ;;
data)       # motion tokens, full-window HuBERT features (the teacher's input) and speech share, for both window sets and val
    python prepare/build_windows.py $W/dense_upper --gate upper --tok_dir $C/tokenizer_sym
    python prepare/build_windows.py $W/dense_lower --gate lower --tok_dir $C/tokenizer_sym
    python e3d_online/speech_activity.py $W/dense_upper $W/dense_lower ;;   # speech share per window (--speech_rep)
decoder)    # causal decoder that replaces the tokenizer's symmetric one (zero output look-ahead; codes unchanged)
    python train/train_causal_decoder.py $C/tokenizer_sym $C/tokenizer --data $W/dense_upper,$W/dense_lower ;;
stream)     # streamed (zero-look-ahead) HuBERT features: 24k + 24k training windows and all 531 validation windows
    python prepare/stream_train_features.py $W/dense_upper $W/stream_upper --n_train 24000
    python prepare/stream_train_features.py $W/dense_lower $W/stream_lower --n_train 24000 --no_val
    python prepare/stream_val_features.py $W/dense_upper $W/stream_val ;;
teacher)    # offline teacher: full-window speech representations (sees the future; training only)
    pretrain teacher ;;
online)     # online base: causal over audio slots, then fine-tuned on streamed features
    pretrain online_full --causal_audio
    python train/train_model.py --data_dir $W/stream_upper --extra_data $W/stream_lower \
        --out_dir $C/online_base --epochs 12 --lr 1e-4 --warmup 200 --patience 3 --hist_drop 0.2 --local_audio \
        --audio_drop 0.3 --cond_drop 0.1 --causal_audio --speech_rep 2 --speech_thr 0.4 --init $C/online_full/best ;;
distill)    # on-policy privileged distillation with predict-ahead (student hears its speech 3 frames = 120 ms late
            # during training only), guided rollouts and guided teacher target; one run per seed (paper: seeds 0-9)
    s=${2:?seed}
    STUDENT_AUDIO_DELAY=3 python train/distill.py --student $C/online_base/best --teacher $C/teacher/best \
        --s_data $W/stream_upper,$W/stream_lower --t_data $W/dense_upper,$W/dense_lower \
        --out_dir $C/student_s$s --steps 3000 --batch 24 --kl_w 0 --fwd_w 1 \
        --roll_temp 1.3 --roll_guid 3.5 --t_guid 3.5 --seed $s ;;
soup)       # UpBeat = the weight average of the 10 distillation runs (step 3000 of each)
    python train/soup.py $C/upbeat $(for s in 0 1 2 3 4 5 6 7 8 9; do echo $C/student_s$s/step3000; done) ;;
eval)       # E3D-Online, groups 1-7, 6 unseeded draws with the deployed decoding (T 1.3, adaptive guidance [2, 5]),
            # causal decoder and one-sided render smoothing; then the benchmark metrics
    M=sample1.3p1a2-5; MODES=$M,${M}s1,${M}s2,${M}s3,${M}s4,${M}s5
    python e3d_online/build_audio_features.py $W/bench
    python e3d_online/speech_activity.py $W/bench
    for g in 1 2 3 4 5 6 7; do
        python generate/generate.py $C/upbeat $W/stream_val $C/tokenizer gen/upbeat/grp$g --group $g --modes $MODES --sigma -2.5
        python e3d_online/speech_match.py score e3d_online/weights/matcher.pt $W/bench gen/upbeat/grp$g | grep MATCH
        python e3d_online/motion_metrics.py gen/upbeat/grp$g $W/bench | grep "^DIST "
    done
    python e3d_online/lead_lag.py $(echo gen/upbeat/grp{1..7} | tr ' ' ,) $M $W/bench ;;
audit)      # look-ahead audit of our own audio path and decoder (main paper Sec. 3)
    python audit/audio_probe.py $C/upbeat stream
    python audit/decoder_probe.py $C/tokenizer $W/dense_upper -2.5 ;;
*)  sed -n 2,6p "$0"; exit 1 ;;
esac
