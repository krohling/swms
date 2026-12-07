#!/bin/bash
# Whole-proposal pilot, step 2 on m5 (Kevin 2026-12-06): label_v3c.py on MPS
# over the pilot's sim shards (datagen_v3c_wp16_sim_m5.sh).
#   -> datasets_swm/pilot_wp16/lab/s<batch>/lab_<first seed>.h5
# Process j takes shards j, j+NPROC, ... (the m5 judge saturates at two
# processes). A shard whose labels file exists is skipped. Start it once the
# simulation is over: the judge and CPU-heavy simulation do not share m5 well.
# usage: bash swm-next/verifier/label_v3c_wp16_m5.sh <j> <NPROC> [batch]
set -u
cd /Users/kevin/projects/research/semantic-world-modeling/workspace/swms-hindsight
J=$1; NPROC=$2; B=${3:-100000}
export PYTHONPATH=$PWD:$PWD/swm-next PYTHONUNBUFFERED=1
SIM=datasets_swm/pilot_wp16/sim/s$B
LAB=datasets_swm/pilot_wp16/lab/s$B
i=0; SHARDS=""
for f in $(ls $SIM/sim_*.h5 | sort); do
  [ $((i % NPROC)) -eq "$J" ] && SHARDS="$SHARDS $f"
  i=$((i + 1))
done
echo "START wp16 label worker $J of $NPROC $(date '+%m-%d %H:%M') head=$(git rev-parse --short HEAD) shards=$(echo $SHARDS | wc -w | tr -d ' ')"
nice -n 10 ../swms/.venv/bin/python swm-next/verifier/label_v3c.py \
  --device mps --batch 48 --out-dir $LAB $SHARDS 2>&1 \
  | grep --line-buffered -E "^JUDGE_READY|^LABELLED|^LABEL_DONE|Error|Traceback|assert"
echo "LABEL_WORKER_${J}_END $(date '+%m-%d %H:%M')"
