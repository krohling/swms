#!/bin/bash
# v3c split run, step 2 on a LARG box (Kevin 2026-11-29): label_v3c.py on ONE
# GPU, pinned by UUID, niced, in tmux session `v3clab`. Survey the box first
# (load1 < cores/2); `start` itself refuses a card with >= 1 GB or >= 5 % in use.
#   start <GPU-UUID> [label_v3c.py args]   default: watch v3c_split/sim -> v3c_split/lab
#   KEEP_CARD=1 start ...   hand over a card a process of ours already holds
#   V3C_PYDEPS=<dir> start ...   puts <dir> ahead of the venv (e.g. the
#   transformers 4.57.1 overlay $ROOT/swm-followup/pydeps_tf457)
#   status | stop| stop (touches LABEL_STOP: the labeller ends once nothing is left)
# Shards arrive in v3c_split/sim (copied from m5 under a temporary name, then
# renamed), labels files appear in v3c_split/lab.
set -u
ROOT=/scratch/cluster/krohling
C=$ROOT/swms-hindsight
cd $C || exit 1
case "${1:-status}" in
start)
  UUID=$2; shift 2
  ARGS=${*:-"--watch v3c_split/sim --out-dir v3c_split/lab --device cuda --batch 96"}
  tmux has-session -t v3clab 2>/dev/null && { echo "v3clab already running"; exit 1; }
  # the card must be free at this moment (under 1 GB and under 5 %): refuse otherwise
  read -r MEM UTIL <<< "$(nvidia-smi -i $UUID --query-gpu=memory.used,utilization.gpu --format=csv,noheader,nounits | tr -d ',')"
  # KEEP_CARD=1: hand over a card we already hold (Kevin 2026-11-26: first on a
  # card stays); allowed only while a compute process of ours is on it
  OURS=$(nvidia-smi -i $UUID --query-compute-apps=pid --format=csv,noheader | while read -r p; do [ "$(ps -o user= -p $p 2>/dev/null)" = "$USER" ] && echo $p; done | wc -l)
  if [ "${KEEP_CARD:-0}" = 1 ]; then
    [ "$OURS" -ge 1 ] || { echo "REFUSED: KEEP_CARD but no process of ours on $UUID"; exit 1; }
    echo "KEEP_CARD: taking over $UUID from $OURS process(es) of ours (${MEM} MiB / ${UTIL} % in use now)"
  else
    { [ "${MEM:-99999}" -lt 1000 ] && [ "${UTIL:-100}" -lt 5 ]; } || { echo "REFUSED: card $UUID has ${MEM} MiB / ${UTIL} % in use"; exit 1; }
  fi
  rm -f v3c_split/sim/LABEL_STOP
  tmux new-session -d -s v3clab "cd $C && export CUDA_DEVICE_ORDER=PCI_BUS_ID HF_HUB_CACHE=$ROOT/hf_cache HF_HUB_OFFLINE=1 PYTHONUNBUFFERED=1 OMP_NUM_THREADS=4 PYTORCH_KERNEL_CACHE_PATH=$ROOT/swm-followup/torch_kernel_cache PYTHONPATH=${V3C_PYDEPS:+$V3C_PYDEPS:}$C:$C/swm-next:$C/swm-next/verifier && CUDA_VISIBLE_DEVICES=$UUID nice -n 10 $ROOT/swm-followup/.venv/bin/python swm-next/verifier/label_v3c.py $ARGS >> v3c_split/label.log 2>&1; echo \"LABEL_EXIT rc=\$? \$(date '+%m-%d %H:%M')\" >> v3c_split/label.log"
  echo "started head=$(git rev-parse --short HEAD) gpu=$UUID args: $ARGS"
  ;;
status)
  tmux has-session -t v3clab 2>/dev/null && echo "labeller: running" || echo "labeller: not running"
  echo "shards waiting: $(ls v3c_split/sim 2>/dev/null | grep -c '^sim_.*\.h5$')  labels files: $(ls v3c_split/lab 2>/dev/null | grep -c '^lab_.*\.h5$')"
  grep -E "JUDGE_READY|LABELLED|LABEL_DONE|LABEL_EXIT|Error|Traceback" v3c_split/label.log 2>/dev/null | tail -n 4
  ;;
stop)
  touch v3c_split/sim/LABEL_STOP; echo "LABEL_STOP set"
  ;;
esac
