#!/bin/bash -l
# Fine-tune Cosmos3 Edge (pretrained world action model, `cosmos3_edge` of src/lerobot) on one NHR alex A40,
# on the UniVTAC LeRobot datasets (built by the UniVTAC SmolVLA pipeline).
#   sbatch scripts/train_cluster.sbatch put_bottle_in_shelf [trainer args]
# Needs scripts/install_cluster.sbatch first. Everything lives on the anvme workspace.
#
# Generation stream: [video latents | actions | tactile tokens], denoised jointly.
#   Video: the cameras of the UniVTAC benchmark task (head | wrist canvas for insert_tube and lift_can, the head
#     camera alone otherwise), VIDEO_LATENT_FRAMES future latent frames of 4 frames each,
#     VIDEO_STRIDE dataset frames apart ("-" = the clip ends with the action chunk).
#   Actions: CHUNK_SIZE actions, one per dataset frame (30 fps).
#   Tactile (TACTILE=none|frozen|trainable): one UniVTAC ResNet18 token per stream and frame, the current
#     frame and TACTILE_HISTORY_STEPS past frames TACTILE_HISTORY_STRIDE apart clean, TACTILE_STEPS future frames TACTILE_STRIDE dataset frames apart denoised (2 streams x
#     (1 + history steps + steps) tokens). trainable (default): the encoder trains, the targets come from its EMA.
#
# SMOKE=1 trains SMOKE_STEPS steps for every SMOKE_RUNS entry
# "<batch>:<chunk>:<full|lora>:<video stride>:<video latent frames>:<tactile>" and logs gpu_mem_gb, updt_s.
#
# Measured (put_bottle_in_shelf, A40, bf16 autocast, gradient checkpointing, batch 16, full fine-tuning,
# no tactile): 39 GB; 3.3 s/step with 5 latent frames, 2.3 s/step with 3. Batch 32 exceeds the 60 GB
# host RAM of the job.
#SBATCH --job-name=cosmos3-train
#SBATCH --partition=a40
#SBATCH --gres=gpu:a40:1
#SBATCH --time=24:00:00
#SBATCH --output=cosmos3-train-%x-%j.out
#SBATCH --export=NONE
unset SLURM_EXPORT_ENV
set -euo pipefail

module load python/3.12-base cuda/12.8.1 cmake/3.31.9
export http_proxy=http://proxy.nhr.fau.de:80
export https_proxy=http://proxy.nhr.fau.de:80

if [ $# -gt 0 ] && [[ $1 != --* ]]; then TASK_NAME=$1; shift; fi
TASK_NAME=${TASK_NAME:?usage: sbatch train_cluster.sbatch <task> [trainer args]}
TASK_CONFIG=${TASK_CONFIG:-clean}
EXPERT_DATA_NUM=${EXPERT_DATA_NUM:-100}
NUM_WORKERS=${NUM_WORKERS:-8}
REPO=${REPO:-$HOME/Projects/cosmos3-wam}
# The venv installs the package editable from ~/Projects/cosmos3-wam; REPO=<a worktree of another branch> trains that
# branch's code instead (its src comes first on the path).
export PYTHONPATH=$REPO/src${PYTHONPATH:+:$PYTHONPATH}
WS=${WS:-$(ws_find univtac)}
ROOT=${COSMOS3_ROOT:-$WS/cosmos3}
VENV=${VENV:-$ROOT/venv-wam}  # built by scripts/install_cluster.sbatch
# Checkpoints and caches on NVMe ($WORK is NFS and can stall at a few MB/s).
CKPT=${CKPT:-$ROOT/ckpt/Cosmos3-Edge-hub}  # hf download lerobot/Cosmos3-Edge --local-dir ...
TACTILE_CKPT=${TACTILE_CKPT:-$ROOT/ckpt/univtac_resnet18_20251128-125750.pth}
export HF_HOME=${HF_HOME:-$WS/hf}
export HF_DATASETS_CACHE=${HF_DATASETS_CACHE:-$WS/smolvla/hf_datasets}
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

BATCH_SIZE=${BATCH_SIZE:-16}
CHUNK_SIZE=${CHUNK_SIZE:-50}
MODE=${MODE:-full}
VIDEO_STRIDE=${VIDEO_STRIDE:-5}
VIDEO_LATENT_FRAMES=${VIDEO_LATENT_FRAMES:-2}
TACTILE=${TACTILE:-trainable}
# Cameras of the video canvas, fixed by the UniVTAC benchmark per task (the camera_names of the released ACT
# checkpoints: train_config_all for insert_tube and lift_can, train_config otherwise): head_wrist (side by
# side) or head (the head camera alone). Not part of the run name, since the task determines it.
case $TASK_NAME in
    insert_tube|lift_can) VIEWS=head_wrist ;;
    *) VIEWS=head ;;
esac
TACTILE_STRIDE=${TACTILE_STRIDE:-5}
TACTILE_STEPS=${TACTILE_STEPS:-6}
# Past tactile frames given as clean conditions next to the current one, every TACTILE_HISTORY_STRIDE dataset frames:
# stride 5 x 2 steps gives the frames -10, -5, 0 (run name -h<stride>x<steps> after the tactile setting). Default: none.
TACTILE_HISTORY_STRIDE=${TACTILE_HISTORY_STRIDE:-5}
TACTILE_HISTORY_STEPS=${TACTILE_HISTORY_STEPS:-0}
# Closed-loop tactile window (docs/closed_loop_tactile_plan.md), with a dense history (e.g. TACTILE_HISTORY_STRIDE=2
# TACTILE_HISTORY_STEPS=5: -10, -8, ..., 0). TACTILE_INNOVATION=1: the history frames the plan TACTILE_PRED_FROM frames
# earlier predicted also get o - p. TACTILE_PRED_SELF_P: the share of steps with the model's own p, reached linearly
# over TACTILE_PRED_SELF_RAMP (<start>:<end> steps), TACTILE_PRED_SELF_STEPS sampling steps; otherwise o noised up to
# TACTILE_PRED_NOISE_MAX. TACTILE_WINDOW_DROP_P > 0 (switch): that share of the samples has past history frames
# switched off. Run name -inn<from>[-self<p>][-wdrop<p>]. Default: off.
TACTILE_INNOVATION=${TACTILE_INNOVATION:-0}
TACTILE_PRED_FROM=${TACTILE_PRED_FROM:-10}
TACTILE_PRED_SELF_P=${TACTILE_PRED_SELF_P:-0}
TACTILE_PRED_SELF_STEPS=${TACTILE_PRED_SELF_STEPS:-4}
TACTILE_PRED_SELF_RAMP=${TACTILE_PRED_SELF_RAMP:-1000:5000}
TACTILE_PRED_NOISE_MAX=${TACTILE_PRED_NOISE_MAX:-0.5}
TACTILE_WINDOW_DROP_P=${TACTILE_WINDOW_DROP_P:-0}
# VIDEO_ATTENDS_TACTILE=1: the video tokens also attend to the tactile tokens (the attention of the first trainings,
# run name _vidtac). Default: they do not, so the touch does not alter the video stream directly.
VIDEO_ATTENDS_TACTILE=${VIDEO_ATTENDS_TACTILE:-0}
# TACTILE_RESIDUAL=1: the future tactile frames are predicted as their change from the current frame, normalized per
# frame offset and channel (run name -res after the tactile setting). Default: absolute latents.
TACTILE_RESIDUAL=${TACTILE_RESIDUAL:-0}
# TACTILE_LOSS_WEIGHT: weight of the tactile loss (empty: the config default, 10; run name -tw<weight>). The residual
# targets are normalized to unit RMS, so their loss is far larger than that of the absolute latents.
TACTILE_LOSS_WEIGHT=${TACTILE_LOSS_WEIGHT:-}
# Joint state as input (UniVTAC): the 9 joint values of the [ee(7), joint(9)] state as a clean state action in front of
# the actions. USE_STATE=0 trains without it (run name _nostate).
USE_STATE=${USE_STATE:-1}
# Action representation and normalization, a preset of src/lerobot/policies/cosmos3/action_presets.py: absolute
# (absolute joint targets, quantiles) or ftp1 (arm joints relative to the joint state, fingers absolute, z-score).
ACTION_PRESET=${ACTION_PRESET:-absolute}
# Flow matching sampling at inference, recorded in the checkpoint config (deploy can override): SAMPLER unipc|euler,
# NUM_INFERENCE_STEPS (empty: the config defaults, unipc and 30).
SAMPLER=${SAMPLER:-}
NUM_INFERENCE_STEPS=${NUM_INFERENCE_STEPS:-}
STEPS=${STEPS:-30000}
# Step at which the linear decay reaches zero (default: STEPS). The native recipes put it far beyond the
# training length (decay end 16000 iterations for 2000-5000 iterations), so the learning rate stays high.
DECAY_STEPS=${DECAY_STEPS:-$STEPS}
SAVE_FREQ=${SAVE_FREQ:-5000}  # checkpoint (raw and EMA weights, optimizer state) every SAVE_FREQ steps
# KEEP_CKPTS=n keeps only the newest n step checkpoints: the older ones are deleted once a new one is written and
# `last` points at it (about 50 GB each). Unset or 0 keeps all.
export COSMOS3_KEEP_CKPTS=${KEEP_CKPTS:-0}
SMOKE=${SMOKE:-0}
SMOKE_STEPS=${SMOKE_STEPS:-30}
SMOKE_RUNS=${SMOKE_RUNS:-"16:50:full:5:2:none 16:50:full:5:2:frozen 16:50:full:5:2:trainable"}
TRACKIO_PROJECT=${TRACKIO_PROJECT:-cosmos3_univtac}  # Trackio database under $HF_HOME/trackio
# The trainer logs to Trackio only; a background scripts/sync_wandb.py mirrors the run to wandb every
# WANDB_SYNC_S seconds (WANDB_SYNC=0 disables it; needs ~/.netrc from `wandb login`). Runs started without
# it are backfilled by running sync_wandb.py once on the login node.
WANDB_SYNC=${WANDB_SYNC:-1}
WANDB_SYNC_S=${WANDB_SYNC_S:-300}
export WANDB_ENTITY=${WANDB_ENTITY:-cong_fu}
export WANDB_PROJECT=${WANDB_PROJECT:-cosmos3_univtac}

SETTINGS=${TASK_NAME}-${TASK_CONFIG}-${EXPERT_DATA_NUM}
REPO_ID=local/${SETTINGS}_vitac
DATASET_ROOT=${DATASET_ROOT:-$WS/smolvla/data/$REPO_ID}
[ -f "$DATASET_ROOT/meta/info.json" ] || {
    echo "missing $DATASET_ROOT: build it with policy/smolvla/scripts/train_cluster.sbatch $TASK_NAME"; exit 1; }

cd "$ROOT"
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv
echo "[cosmos3] action_preset=$ACTION_PRESET use_state=$USE_STATE sampler=${SAMPLER:-default} steps=${NUM_INFERENCE_STEPS:-default}"
echo "[cosmos3] task=$TASK_NAME dataset=$DATASET_ROOT repo=$(git -C "$REPO" rev-parse --short HEAD 2>/dev/null || echo uncommitted)"

# Writes the trainer config of one run to $1: chunk size $2, video stride $3, video latent frames $4,
# tactile mode $5 (none|frozen|trainable).
write_config() {
    local out=$1 chunk=$2 stride=$3 latent=$4 tactile=$5
    {
        echo "policy:"
        echo "  type: cosmos3_edge"
        echo "  pretrained_path: $CKPT"
        echo "  tokenizer_name: $CKPT/tokenizer"
        echo "  load_action_modules: false"
        echo "  gradient_checkpointing: true"
        echo "  push_to_hub: false"
        echo "  chunk_size: $chunk"
        echo "  n_action_steps: $chunk"
        echo "  video_stride: $stride"
        if [ "$USE_STATE" = 1 ] || [ "$ACTION_PRESET" != absolute ]; then
            # The 9 joint values of the [ee(7), joint(9)] state: the state action and the anchor of relative actions.
            echo "  state_indices: [7, 8, 9, 10, 11, 12, 13, 14, 15]"
        fi
        [ "$USE_STATE" != 1 ] || echo "  use_state: true"
        [ "$ACTION_PRESET" = absolute ] || echo "  action_preset: $ACTION_PRESET"
        [ -z "$SAMPLER" ] || echo "  sampler: $SAMPLER"
        [ -z "$NUM_INFERENCE_STEPS" ] || echo "  num_inference_steps: $NUM_INFERENCE_STEPS"
        [ "$latent" = - ] || echo "  video_latent_frames: $latent"
        if [ "$VIEWS" = head ]; then
            echo "  view_description: \"The video shows the third-person head camera.\""
        else
            echo "  view_description: \"The left half shows the third-person head camera; the right half shows the wrist-mounted camera.\""
        fi
        echo "  input_features:"
        if [ "$USE_STATE" = 1 ] || [ "$ACTION_PRESET" != absolute ]; then
            echo "    observation.state: {type: STATE, shape: [16]}"
        fi
        echo "    observation.images.head: {type: VISUAL, shape: [3, 256, 256]}"
        [ "$VIEWS" = head ] || echo "    observation.images.wrist: {type: VISUAL, shape: [3, 256, 256]}"
        if [ "$tactile" != none ]; then
            echo "  tactile_keys: [observation.images.tactile_ll_marker, observation.images.tactile_lr_marker]"
            if [ "$TACTILE_HISTORY_STEPS" -gt 0 ]; then
                local history=0 i
                for ((i = 1; i <= TACTILE_HISTORY_STEPS; i++)); do history="-$((i * TACTILE_HISTORY_STRIDE)), $history"; done
                echo "  tactile_history_offsets: [$history]"
            fi
            if [ "$TACTILE_INNOVATION" = 1 ]; then
                echo "  tactile_innovation: true"
                echo "  tactile_pred_from: $TACTILE_PRED_FROM"
                echo "  tactile_pred_self_p: $TACTILE_PRED_SELF_P"
                echo "  tactile_pred_self_steps: $TACTILE_PRED_SELF_STEPS"
                echo "  tactile_pred_self_ramp: [${TACTILE_PRED_SELF_RAMP/:/, }]"
                echo "  tactile_pred_noise_max: $TACTILE_PRED_NOISE_MAX"
            fi
            [ "$TACTILE_WINDOW_DROP_P" = 0 ] || echo "  tactile_window_drop_p: $TACTILE_WINDOW_DROP_P"
            echo "  tactile_future_stride: $TACTILE_STRIDE"
            echo "  tactile_future_steps: $TACTILE_STEPS"
            echo "  tactile_encoder_path: $TACTILE_CKPT"
            echo "  tactile_encoder_trainable: $([ "$tactile" = trainable ] && echo true || echo false)"
            [ "$VIDEO_ATTENDS_TACTILE" = 1 ] || echo "  video_attends_tactile: false"
            [ "$TACTILE_RESIDUAL" != 1 ] || echo "  tactile_residual: true"
            [ -z "$TACTILE_LOSS_WEIGHT" ] || echo "  tactile_loss_weight: $TACTILE_LOSS_WEIGHT"
        fi
    } > "$out"
}

# Runs lerobot-train: $1 batch size, $2 chunk size, $3 full|lora, $4 video stride, $5 video latent frames,
# $6 tactile mode, rest trainer args.
train() {
    local bs=$1 chunk=$2 mode=$3 stride=$4 latent=$5 tactile=$6; shift 6
    local cfg=${TMPDIR:-/tmp}/cosmos3_c${chunk}_s${stride}_k${latent}_${tactile}.yml
    write_config "$cfg" "$chunk" "$stride" "$latent" "$tactile"
    local peft_args=()
    if [ "$mode" = lora ]; then
        peft_args=(--peft.method_type=LORA --peft.r=64)
    fi
    "$VENV"/bin/lerobot-train \
        --config_path="$cfg" \
        --dataset.repo_id="$REPO_ID" --dataset.root="$DATASET_ROOT" \
        --accelerator.mixed_precision=bf16 --tf32=false \
        --batch_size="$bs" --num_workers="$NUM_WORKERS" \
        ${peft_args[@]+"${peft_args[@]}"} "$@"
}

if [ "$SMOKE" = 1 ]; then
    failed=0
    for run in $SMOKE_RUNS; do
        IFS=: read -r bs c m s k t <<< "$run"
        echo "===== [smoke] batch=$bs chunk=$c mode=$m video_stride=$s video_latent_frames=$k tactile=$t"
        out=${TMPDIR:-/tmp}/cosmos3-smoke-b${bs}-c${c}-$m-s$s-k$k-$t
        rm -rf "$out"
        train "$bs" "$c" "$m" "$s" "$k" "$t" --output_dir="$out" --job_name=smoke \
            --steps="$SMOKE_STEPS" --log_freq=5 --save_checkpoint=false "$@" \
            && echo "===== [smoke] OK $run" || { echo "===== [smoke] FAILED $run"; failed=1; }
    done
    exit $failed  # non-zero when a run failed, for sbatch --dependency=afterok
fi

# Run name (also the Slurm job name to use): <task>_tac-<none|frozen|trainable>. A setting that differs from
# its default is appended (-h<tactile history stride>x<steps>, -s<tactile stride>x<steps>, -inn<from>, -self<p>, -wdrop<p>, -res, -tw<tactile loss weight>, _<task config>-<demos>, _c<chunk>, _s<video stride>_k<video
# latent frames>, _lora, _<action preset>, _nostate, _vidtac, _<steps>k, _d<decay end>k); the full config is in the train_config.json of every checkpoint.
if [ -z "${RUN_TAG:-}" ]; then
    RUN_TAG=${TASK_NAME}_tac-$TACTILE
    if [ "$TACTILE" != none ] && [ "$TACTILE_HISTORY_STEPS" -gt 0 ]; then
        RUN_TAG+=-h${TACTILE_HISTORY_STRIDE}x${TACTILE_HISTORY_STEPS}
    fi
    if [ "$TACTILE" != none ] && [ "$TACTILE_STRIDE-$TACTILE_STEPS" != 5-6 ]; then
        RUN_TAG+=-s${TACTILE_STRIDE}x${TACTILE_STEPS}
    fi
    if [ "$TACTILE" != none ] && [ "$TACTILE_INNOVATION" = 1 ]; then
        RUN_TAG+=-inn$TACTILE_PRED_FROM
        [ "$TACTILE_PRED_SELF_P" = 0 ] || RUN_TAG+=-self$TACTILE_PRED_SELF_P
    fi
    if [ "$TACTILE" != none ] && [ "$TACTILE_WINDOW_DROP_P" != 0 ]; then RUN_TAG+=-wdrop$TACTILE_WINDOW_DROP_P; fi
    if [ "$TACTILE" != none ] && [ "$TACTILE_RESIDUAL" = 1 ]; then RUN_TAG+=-res; fi
    if [ "$TACTILE" != none ] && [ -n "$TACTILE_LOSS_WEIGHT" ]; then RUN_TAG+=-tw$TACTILE_LOSS_WEIGHT; fi
    if [ "$TASK_CONFIG-$EXPERT_DATA_NUM" != clean-100 ]; then RUN_TAG+=_$TASK_CONFIG-$EXPERT_DATA_NUM; fi
    if [ "$CHUNK_SIZE" != 50 ]; then RUN_TAG+=_c$CHUNK_SIZE; fi
    if [ "$VIDEO_STRIDE-$VIDEO_LATENT_FRAMES" != 5-2 ]; then RUN_TAG+=_s${VIDEO_STRIDE}_k$VIDEO_LATENT_FRAMES; fi
    if [ "$MODE" != full ]; then RUN_TAG+=_$MODE; fi
    if [ "$ACTION_PRESET" != absolute ]; then RUN_TAG+=_$ACTION_PRESET; fi
    if [ "$USE_STATE" != 1 ]; then RUN_TAG+=_nostate; fi
    if [ "$TACTILE" != none ] && [ "$VIDEO_ATTENDS_TACTILE" = 1 ]; then RUN_TAG+=_vidtac; fi
    if [ "$STEPS" != 30000 ]; then RUN_TAG+=_$((STEPS / 1000))k; fi
    if [ "$DECAY_STEPS" != "$STEPS" ]; then RUN_TAG+=_d$((DECAY_STEPS / 1000))k; fi
fi
OUTPUT_DIR=${OUTPUT_DIR:-$ROOT/outputs/cosmos3_${RUN_TAG}}

# Mirrors the Trackio run "cosmos3_$RUN_TAG-<id>" to wandb in the background, with a final sync on exit.
if [ "$WANDB_SYNC" = 1 ]; then
    SYNC=("${UV:-$HOME/.local/bin/uv}" run --no-project --with wandb python "$REPO/scripts/sync_wandb.py"
        --project "$TRACKIO_PROJECT" --run-filter "cosmos3_${RUN_TAG}-")
    "${SYNC[@]}" --loop "$WANDB_SYNC_S" &
    SYNC_PID=$!
    trap 'kill $SYNC_PID 2>/dev/null; "${SYNC[@]}" || true' EXIT
fi

# RESUME=1 continues the run in OUTPUT_DIR (same env as the first job) from its last checkpoint, e.g. after
# the 24 h limit: sbatch --dependency=afterany:<job> --export=NONE,RESUME=1,... train_cluster.sbatch <task>.
# A run that already reached its steps returns right away.
if [ "${RESUME:-0}" = 1 ]; then
    LAST=$OUTPUT_DIR/checkpoints/last/pretrained_model/train_config.json
    [ -f "$LAST" ] || { echo "[resume] no checkpoint in $OUTPUT_DIR"; exit 1; }
    STEP=$(cat "$OUTPUT_DIR/checkpoints/last/training_state/training_step.json" 2>/dev/null || echo "?")
    echo "[resume] $OUTPUT_DIR from $STEP"
    "$VENV"/bin/lerobot-train --config_path="$LAST" --resume=true "$@"
    exit
fi
train "$BATCH_SIZE" "$CHUNK_SIZE" "$MODE" "$VIDEO_STRIDE" "$VIDEO_LATENT_FRAMES" "$TACTILE" \
    --output_dir="$OUTPUT_DIR" --job_name="cosmos3_${RUN_TAG}" \
    --steps="$STEPS" --policy.scheduler_decay_steps="$DECAY_STEPS" \
    --ema.type=power --ema.sigma_rel=0.1 --save_freq="$SAVE_FREQ" \
    --trackio.enable=true --trackio.project="$TRACKIO_PROJECT" "$@"
