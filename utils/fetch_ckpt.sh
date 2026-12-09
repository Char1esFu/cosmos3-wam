#!/bin/bash
# Fetch a training checkpoint from the cluster as bfloat16, where `eval_policy.py` of UniVTAC loads it.
#   bash utils/fetch_ckpt.sh <task> <train config> [<step>[-ema]]
#   bash utils/fetch_ckpt.sh insert_tube tac-trainable_ftp1            # 30000, raw -> $CKPT_ROOT/<run>
#   bash utils/fetch_ckpt.sh insert_tube tac-trainable_ftp1 15000      # raw weights -> $CKPT_ROOT/<run>/015000
#   bash utils/fetch_ckpt.sh insert_tube tac-trainable_ftp1 30000-ema  # EMA weights -> $CKPT_ROOT/<run>/030000-ema
# The conversion runs on the cluster (needs this repo there); the converted copy there is removed afterwards.
# A checkpoint that is already complete here is not fetched again.
set -uo pipefail

CLUSTER=${CLUSTER:-alex}
CLUSTER_ROOT=${CLUSTER_ROOT:-}  # default: <workspace of `ws_find univtac` on the cluster>/cosmos3, as train_cluster.sbatch
CLUSTER_REPO=${CLUSTER_REPO:-Projects/cosmos3-wam}  # relative to the home directory
CKPT_ROOT=${CKPT_ROOT:-$HOME/proj/cosmos3-wam/ckpt}

[ $# -ge 2 ] || { sed -n 2,6p "$0"; exit 2; }
run=${1}_$2 ckpt=${3:-}
[[ ${ckpt:-30000} =~ ^([0-9]+)(-ema)?$ ]] || { echo "[fetch] '$ckpt' is not <step> or <step>-ema"; exit 2; }
step=$(printf %06d "$((10#${BASH_REMATCH[1]}))") ema=${BASH_REMATCH[2]}
name=$step$ema
dst=$CKPT_ROOT/$run${ckpt:+/$name}

[ -f "$dst/.complete" ] && exit 0
[ -z "$ckpt" ] && [ -f "$dst/model.safetensors" ] && exit 0  # copied before this script existed

retry() { local i; for i in $(seq 10); do "$@" && return 0; sleep 30; done; return 1; }  # the connection is flaky
if [ -z "$CLUSTER_ROOT" ]; then
    ws=$(ssh -o ConnectTimeout=20 "$CLUSTER" 'bash -lc "ws_find univtac"') && [ -n "$ws" ] \
        || { echo "[fetch] no univtac workspace on $CLUSTER (set CLUSTER_ROOT)"; exit 1; }
    CLUSTER_ROOT=$ws/cosmos3
fi
src=$CLUSTER_ROOT/outputs/cosmos3_$run/checkpoints/$step/pretrained_model${ema/-/_}
tmp=$CLUSTER_ROOT/deploy/${run}-${name}_bf16
echo "[fetch] $(date '+%F %T') $run $name: converting on $CLUSTER"
ssh -o ConnectTimeout=20 "$CLUSTER" "[ -f $src/model.safetensors ]" || { echo "[fetch] no $src on $CLUSTER"; exit 1; }
retry ssh -o ConnectTimeout=20 "$CLUSTER" "set -e; [ -f $tmp/.ok ] || { rm -rf $tmp; \
    $CLUSTER_ROOT/venv-wam/bin/python $CLUSTER_REPO/utils/to_bf16.py $src $tmp; touch $tmp/.ok; }" || exit 1
mkdir -p "$dst"
retry rsync -a --exclude .ok -e "ssh -o ConnectTimeout=20" "$CLUSTER:$tmp/" "$dst/" || exit 1
touch "$dst/.complete"
ssh -o ConnectTimeout=20 "$CLUSTER" "rm -rf $tmp"
echo "[fetch] $(date '+%F %T') $run $name: $dst"
