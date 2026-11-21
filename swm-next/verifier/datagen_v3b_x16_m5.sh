#!/bin/bash
# v3b 16x expansion worker on m5 (Kevin 2026-11-20): 64,800 more episodes of
# the unchanged v3b recipe (datagen_v3b.yaml: k=8 eval ladder, one proposal
# picked uniformly, executed and judge-labeled), added to the 4x set (the
# original 5,400 on seeds 60000-65399 plus 16,200 on 100000-116199).
# Two workers (the judge saturates at 2 processes on MPS), twelve batches of
# 2,700 episodes each; batch j covers seeds 120000 + 2700*j:
#   worker 0: j = 0, 2, ..., 22     worker 1: j = 1, 3, ..., 23
# -> 120000-184799, clear of eval 6000-6549, every earlier dataset and the
# smoke seeds (90000-90299). The sets are complete files as batch pairs land:
#   8x  = the 4x set + batches 0-7   (seeds 120000-141599)
#   16x = the 4x set + batches 0-23  (seeds 120000-184799)
# Resumable: datagen_v3.py skips episodes already in the output file. A batch
# waits while datasets_swm/DGV3B_X16_PAUSE exists (frees the GPU for evals
# between batches without killing anything).
# usage: bash swm-next/verifier/datagen_v3b_x16_m5.sh <0|1>
set -u
cd /Users/kevin/projects/research/semantic-world-modeling/workspace/swms
I=$1
export PYTHONPATH=$PWD:$PWD/swm-next PYTHONUNBUFFERED=1
N=2700
for b in 0 1 2 3 4 5 6 7 8 9 10 11; do
  j=$((2 * b + I))
  SS=$((120000 + N * j))
  out=datasets_swm/bg_v3b_k8uni_s${SS}.h5
  log=dgv3b_m5_s${SS}.log
  while [ -f datasets_swm/DGV3B_X16_PAUSE ]; do sleep 60; done
  if grep -q "^DATAGEN_DONE" "$log" 2>/dev/null; then
    echo "SKIP batch $j seeds $SS (done)"
    continue
  fi
  # the recipe must stay the one the earlier files were made with: log what
  # this batch runs from
  echo "START batch $j seeds $SS-$((SS + N - 1)) $(date '+%m-%d %H:%M') head=$(git rev-parse --short HEAD) gen=$(git hash-object swm-next/verifier/datagen_v3.py | cut -c1-10) cfg=$(git hash-object swm-next/configs/datagen_v3b.yaml | cut -c1-10)"
  nice -n 10 .venv/bin/python swm-next/verifier/datagen_v3.py \
    --config swm-next/configs/datagen_v3b.yaml --episodes $N \
    --seed-start $SS --out "$out" >> "$log" 2>&1
  rc=$?
  echo "END batch $j seeds $SS rc=$rc $(date '+%m-%d %H:%M') $(grep -E '^DATAGEN_DONE|Error|Traceback' "$log" | tail -1)"
  [ $rc -eq 0 ] || { echo "WORKER_${I}_FAILED batch $j"; exit 1; }
done
echo "WORKER_${I}_DONE $(date '+%m-%d %H:%M')"
