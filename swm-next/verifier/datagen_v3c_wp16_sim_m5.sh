#!/bin/bash
# Whole-proposal pilot, step 1 on m5 (Kevin 2026-12-06): datagen_v3c_sim_m5.sh
# with the pilot's config (re-plan every 16 actions, datagen_v3c_wp16.yaml) and
# its own output folder, so none of its shards can be taken for a v3c shard.
#   batch: 100000 (2,700 episodes, the scenes of the s100000 files)
#   -> datasets_swm/pilot_wp16/sim/s<batch>/sim_<first seed>.h5
# Process j takes shards j, j+NPROC, ... of the list.
# Resumable: a finished shard is skipped, a partial one resumed.
# usage: bash swm-next/verifier/datagen_v3c_wp16_sim_m5.sh <j> <NPROC> [batches...]
set -u
cd /Users/kevin/projects/research/semantic-world-modeling/workspace/swms-hindsight
J=$1; NPROC=$2; shift 2
BATCHES=${*:-"100000"}
export PYTHONPATH=$PWD:$PWD/swm-next PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
CFG=swm-next/configs/datagen_v3c_wp16.yaml
OUT=datasets_swm/pilot_wp16/sim
N=2700; SH=100; i=0
echo "START wp16 sim worker $J of $NPROC $(date '+%m-%d %H:%M') head=$(git rev-parse --short HEAD) gen=$(git hash-object swm-next/verifier/datagen_v3c_sim.py | cut -c1-10) cfg=$CFG:$(git hash-object $CFG | cut -c1-10)"
for B in $BATCHES; do
  s=$B
  while [ $s -lt $((B + N)) ]; do
    if [ $((i % NPROC)) -eq "$J" ]; then
      nice -n 10 ../swms/.venv/bin/python swm-next/verifier/datagen_v3c_sim.py \
        --config $CFG --episodes $SH \
        --seed-start $s --out $OUT/s$B/sim_$s.h5 2>&1 \
        | grep --line-buffered -E "^\[|^SIM_DONE|Error|Traceback|assert"
      [ -f $OUT/s$B/sim_$s.h5 ] || { echo "SIM_WORKER_${J}_FAILED shard $s"; exit 1; }
    fi
    i=$((i + 1)); s=$((s + SH))
  done
done
echo "SIM_WORKER_${J}_DONE $(date '+%m-%d %H:%M')"
