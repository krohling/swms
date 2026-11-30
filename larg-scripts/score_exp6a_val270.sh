#!/bin/bash
# exp6a's checkpoints scored on the 270 validation episodes of v3c (no-rewind
# labels) and of v3b (their own set), eval_val_full.py, one GPU, niced.
# Run on a LARG host from the hindsight checkout, after a survey of the card:
#   bash larg-scripts/score_exp6a_val270.sh <gpu uuid> <step> [<step> ...]
# Needs datasets_swm/val270/ (verifier/subset_val_episodes.py). Results in
# experiments/score_exp6a_{v3c,v3b}/val_full_step<N>.json (+ .npz).
set -eu
UUID=${1:?gpu uuid}; shift
W=/scratch/cluster/krohling/swms-hindsight
SRC=/scratch/cluster/krohling/swms-exp6
cd $W
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=$UUID
export HF_HUB_CACHE=/scratch/cluster/krohling/hf_cache HF_HUB_OFFLINE=1
export PYTHONPATH=$W:$W/swm-next PYTHONUNBUFFERED=1 OMP_NUM_THREADS=8
export PYTORCH_KERNEL_CACHE_PATH=/scratch/cluster/krohling/swm-followup/torch_kernel_cache
used=$(nvidia-smi --query-gpu=uuid,memory.used --format=csv,noheader,nounits | awk -F', ' -v u=$UUID '$1==u {print $2}')
[ -n "$used" ] && [ "$used" -lt 1000 ] || { echo "SCORE_REFUSED card $UUID has ${used:-?} MiB in use"; exit 1; }
mkdir -p ckpts
[ -e ckpts/ogbench_base_diffusion ] || ln -s $SRC/ckpts/ogbench_base_diffusion ckpts/ogbench_base_diffusion
for set in v3c v3b; do
  run=outputs_swm_lora/score_exp6a_$set; mkdir -p $run
  for s in "$@"; do
    [ -d $SRC/outputs_swm_lora/exp6a_full/ckpt_step$s ] || { echo "INIT_MISSING ckpt_step$s"; exit 1; }
    [ -e $run/ckpt_step$s ] || ln -s $SRC/outputs_swm_lora/exp6a_full/ckpt_step$s $run/ckpt_step$s
  done
  split=exp7a_split.json; [ $set = v3b ] && split=exp4b_split.json
  /scratch/cluster/krohling/swm-followup/.venv/bin/python - $split $run <<'PY'
import json, sys
d = json.load(open("swm-next/swm_lora/splits/" + sys.argv[1]))
d["h5_paths"] = ["datasets_swm/val270/" + p.split("/")[-1] for p in d["h5_paths"]]
json.dump(dict(h5_paths=d["h5_paths"], train=[], val=d["val"]), open(sys.argv[2] + "/split.json", "w"))
PY
  echo "START $(date '+%m-%d %H:%M') score exp6a on $set steps $* head=$(git rev-parse --short HEAD)"
  nice -n 10 /scratch/cluster/krohling/swm-followup/.venv/bin/python swm-next/swm_lora/eval_val_full.py \
      --config swm-next/swm_lora/score_exp6a_$set.yaml --root $W --steps "$@" \
      --out-dir experiments/score_exp6a_$set
done
echo "SCORE_DONE $(date '+%m-%d %H:%M')"
