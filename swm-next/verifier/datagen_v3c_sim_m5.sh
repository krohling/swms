#!/bin/bash
# v3c split run, step 1 on m5 (Kevin 2026-11-29): judge-free simulation of the
# batches the coupled workers (datagen_v3c_m5.sh) have not started, in shards
# of 100 episodes, NPROC processes. Policy device = the config's (default
# datagen_v3c.yaml, mps: the episodes are then bit-identical to the coupled
# generator's; V3C_SIM_CFG=swm-next/configs/datagen_v3c_cpu.yaml puts it on CPU,
# which gives different episodes and was slower on m5: 12 processes = 250 eps/h).
#   batches: 105400 108100 110800 113500 (2,700 episodes each)
#   -> datasets_swm/v3c_sim/s<batch>/sim_<first seed>.h5, log dgv3c_sim_w<j>.log
# Process j takes shards j, j+NPROC, ... of the list (earlier batches first).
# Resumable: a finished shard is skipped, a partial one resumed.
# usage: bash swm-next/verifier/datagen_v3c_sim_m5.sh <j> <NPROC> [batches...]
set -u
cd /Users/kevin/projects/research/semantic-world-modeling/workspace/swms-hindsight
J=$1; NPROC=$2; shift 2
BATCHES=${*:-"105400 108100 110800 113500"}
export PYTHONPATH=$PWD:$PWD/swm-next PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
CFG=${V3C_SIM_CFG:-swm-next/configs/datagen_v3c.yaml}
N=2700; SH=100; i=0
echo "START sim worker $J of $NPROC $(date '+%m-%d %H:%M') head=$(git rev-parse --short HEAD) gen=$(git hash-object swm-next/verifier/datagen_v3c_sim.py | cut -c1-10) cfg=$CFG:$(git hash-object $CFG | cut -c1-10)"
for B in $BATCHES; do
  s=$B
  while [ $s -lt $((B + N)) ]; do
    if [ $((i % NPROC)) -eq "$J" ]; then
      nice -n 10 ../swms/.venv/bin/python swm-next/verifier/datagen_v3c_sim.py \
        --config $CFG --episodes $SH \
        --seed-start $s --out datasets_swm/v3c_sim/s$B/sim_$s.h5 2>&1 \
        | grep --line-buffered -E "^\[|^SIM_DONE|Error|Traceback|assert"
      [ -f datasets_swm/v3c_sim/s$B/sim_$s.h5 ] || { echo "SIM_WORKER_${J}_FAILED shard $s"; exit 1; }
    fi
    i=$((i + 1)); s=$((s + SH))
  done
done
echo "SIM_WORKER_${J}_DONE $(date '+%m-%d %H:%M')"
