#!/bin/bash
# v3c (hindsight-label) generation worker on m5 (Kevin 2026-11-28): the v3b 4x
# set's 21,600 episodes again, same seeds, labelled without rollout or rewind
# (datagen_v3c.py, datagen_v3c.yaml). Eight batches of 2,700 episodes on the
# seed starts of the 4x set's files (its first file held 5,400: two batches):
#   worker 0: 60000 100000 105400 110800
#   worker 1: 62700 102700 108100 113500
# -> datasets_swm/bg_v3c_k8uni_hs_s<seed>.h5, log dgv3c_m5_s<seed>.log here.
# Resumable: datagen_v3c.py skips episodes already in the output file. A batch
# waits while datasets_swm/DGV3C_PAUSE exists.
# usage: bash swm-next/verifier/datagen_v3c_m5.sh <0|1>
set -u
cd /Users/kevin/projects/research/semantic-world-modeling/workspace/swms-hindsight
I=$1
export PYTHONPATH=$PWD:$PWD/swm-next PYTHONUNBUFFERED=1
N=2700
if [ "$I" = 0 ]; then STARTS="60000 100000 105400 110800"; else STARTS="62700 102700 108100 113500"; fi
for SS in $STARTS; do
  out=datasets_swm/bg_v3c_k8uni_hs_s${SS}.h5
  log=dgv3c_m5_s${SS}.log
  while [ -f datasets_swm/DGV3C_PAUSE ]; do sleep 60; done
  if grep -q "^DATAGEN_DONE" "$log" 2>/dev/null; then
    echo "SKIP seeds $SS (done)"
    continue
  fi
  echo "START seeds $SS-$((SS + N - 1)) $(date '+%m-%d %H:%M') head=$(git rev-parse --short HEAD) gen=$(git hash-object swm-next/verifier/datagen_v3c.py | cut -c1-10) cfg=$(git hash-object swm-next/configs/datagen_v3c.yaml | cut -c1-10)"
  nice -n 10 ../swms/.venv/bin/python swm-next/verifier/datagen_v3c.py \
    --config swm-next/configs/datagen_v3c.yaml --episodes $N \
    --seed-start $SS --out "$out" >> "$log" 2>&1
  rc=$?
  echo "END seeds $SS rc=$rc $(date '+%m-%d %H:%M') $(grep -E '^DATAGEN_DONE|Error|Traceback' "$log" | tail -1)"
  [ $rc -eq 0 ] || { echo "WORKER_${I}_FAILED seeds $SS"; exit 1; }
done
echo "WORKER_${I}_DONE $(date '+%m-%d %H:%M')"
