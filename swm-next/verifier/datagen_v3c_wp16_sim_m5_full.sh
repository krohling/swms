#!/bin/bash
# Whole-proposal 6M set, simulation on m5 (Kevin 2026-12-06: "generate 6M using
# these full proposal rollouts"). The pilot's driver (datagen_v3c_wp16_sim_m5.sh)
# with the same config (datagen_v3c_wp16.yaml: re-plan every 16 actions), pointed
# at the set's own folder and given its batches on the command line.
#   batch B = seeds B .. B+2699 (shards of 100 episodes)
#   -> datasets_swm/v3c_wp16_sim/s<B>/sim_<first seed>.h5
# The pilot batch (100000) is complete under datasets_swm/pilot_wp16 and is not
# simulated again. Process j takes shards j, j+NPROC, ... of the list.
# Resumable: a finished shard is skipped, a partial one resumed.
# `touch datasets_swm/v3c_wp16_sim/SIM_STOP` ends every worker before its next
# shard (used when another site takes over the batches m5 has not reached).
# usage: bash swm-next/verifier/datagen_v3c_wp16_sim_m5_full.sh <j> <NPROC> <batches...>
set -u
cd /Users/kevin/projects/research/semantic-world-modeling/workspace/swms-hindsight
J=$1; NPROC=$2; shift 2
[ $# -ge 1 ] || { echo "usage: $0 <j> <NPROC> <batches...>"; exit 1; }
export PYTHONPATH=$PWD:$PWD/swm-next PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
CFG=swm-next/configs/datagen_v3c_wp16.yaml
OUT=datasets_swm/v3c_wp16_sim
N=2700; SH=100; i=0
echo "START wp16 full sim worker $J of $NPROC $(date '+%m-%d %H:%M') head=$(git rev-parse --short HEAD) gen=$(git hash-object swm-next/verifier/datagen_v3c_sim.py | cut -c1-10) cfg=$CFG:$(git hash-object $CFG | cut -c1-10)"
for B in "$@"; do
  s=$B
  while [ $s -lt $((B + N)) ]; do
    if [ $((i % NPROC)) -eq "$J" ]; then
      [ -e $OUT/SIM_STOP ] && { echo "SIM_WORKER_${J}_STOPPED before shard $s $(date '+%m-%d %H:%M')"; exit 0; }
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
