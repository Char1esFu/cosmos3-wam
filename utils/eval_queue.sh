#!/bin/bash
# Evaluate Cosmos3 checkpoints in UniVTAC one after the other (100 episodes each), fetching missing ones first.
#   setsid nohup bash utils/eval_queue.sh <task>:<train config>[:<step>[-ema]] ... > queue.out 2>&1 < /dev/null &
#   bash utils/eval_queue.sh insert_tube:tac-trainable_ftp1:30000-ema pull_out_key:tac-trainable_ftp1:15000
# Shared GPU: an evaluation starts only when the GPU has been free for 2 minutes, and is stopped when another
# user's compute process appears; it then restarts from its first episode once the GPU is free again.
# Other environment variables of the deploy (COSMOS3_EXECUTION, COSMOS3_TACTILE_MASK...) apply to all items.
# Simulator and policy output: $LOG_DIR/<task>_<train config>[_<ckpt>].log; results: $UNIVTAC/eval_result/cosmos3.
set -uo pipefail

UTILS=$(cd "$(dirname "$0")" && pwd)
UNIVTAC=${UNIVTAC:-$HOME/proj/UniVTAC}
CONDA_ENV=${CONDA_ENV:-UniVTAC}
LOG_DIR=${LOG_DIR:-$UNIVTAC/eval_result/cosmos3/_queue_logs}
[ $# -ge 1 ] || { sed -n 2,5p "$0"; exit 2; }

mkdir -p "$LOG_DIR"
cd "$UNIVTAC" || exit 1
set +u; source ~/miniforge3/etc/profile.d/conda.sh; conda activate "$CONDA_ENV"; set -u
export PYTHONPATH=$UNIVTAC:${PYTHONPATH:-}
log() { echo "[queue] $(date '+%F %T') $*"; }

other_gpu_user() {  # prints another user with a compute process on the GPU
    local pid u
    for pid in $(nvidia-smi --query-compute-apps=pid --format=csv,noheader 2>/dev/null); do
        u=$(ps -o user= -p "$pid" 2>/dev/null | tr -d ' ')
        [ -n "$u" ] && [ "$u" != "$USER" ] && { echo "$u"; return 0; }
    done
    return 1
}
gpu_free() { ! other_gpu_user > /dev/null && [ "$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -1)" -lt 2000 ]; }
wait_gpu() {
    local n=0 said=0
    until [ $n -ge 8 ]; do
        if gpu_free; then n=$((n+1)); else n=0; [ $said = 0 ] && log "GPU busy, waiting"; said=1; fi
        sleep "${POLL:-15}"
    done
}

evaluate() {  # $1 task $2 train config $3 checkpoint (may be empty)
    local lg=$LOG_DIR/$1_$2${3:+_$3}.log args=() ep srv killed rc u p res total
    [ -z "$3" ] || args=(--ckpt "$3")
    while true; do
        wait_gpu
        log "$1 $2 ${3:-} eval start"
        touch "$lg.start"
        TRAIN_CONFIG=$2 EP_NUM=100 python scripts/eval_policy.py "$1" clean cosmos3/deploy --headless ${args[@]+"${args[@]}"} > "$lg" 2>&1 &
        ep=$! killed=0 srv=""
        while kill -0 $ep 2>/dev/null; do
            srv="$srv $(pgrep -P $ep 2>/dev/null | tr '\n' ' ')"  # the policy server outlives a killed eval
            if u=$(other_gpu_user); then
                log "$1 $2 ${3:-}: GPU process of $u, stopping my eval"
                pkill -P $ep; kill $ep 2>/dev/null; sleep 5; kill -9 $ep 2>/dev/null; killed=1; break
            fi
            sleep "${POLL:-20}"
        done
        wait $ep 2>/dev/null; rc=$?
        for p in $(tr ' ' '\n' <<< "$srv" | sort -u); do kill "$p" 2>/dev/null; done
        sleep "${POLL:-10}"
        if [ $killed = 0 ]; then
            # From log.log of the result dir: the last line can be missing from stdout (Isaac Sim shuts down).
            res=$(find "$UNIVTAC/eval_result/cosmos3/$1" -name log.log -newer "$lg.start" 2>/dev/null | head -1)
            total=$([ -z "$res" ] || grep -a 'Total [0-9]*/' "$res" | tail -1)
            rm -f "$lg.start"
            log "$1 $2 ${3:-} eval exit $rc: $total"
            grep -q "/100(" <<< "$total" || log "$1 $2 ${3:-} did NOT reach 100 episodes, see $lg"
            return 0
        fi
        log "$1 $2 ${3:-} interrupted, will restart"
    done
}

for item in "$@"; do
    IFS=: read -r t c k <<< "$item"
    bash "$UTILS/fetch_ckpt.sh" "$t" "$c" ${k:+"$k"} || { log "$item FETCH FAILED, skipping"; continue; }
    evaluate "$t" "$c" "$k"
done
log "all done"
