#!/bin/bash
#SBATCH -J swm-v3clab
#SBATCH -p gh
#SBATCH -N 1
#SBATCH -n 1
#SBATCH -t 14:00:00
#SBATCH -o %x-%j.out
# v3c split run, step 2 (Kevin 2026-11-29: simulate on m5, label in batches on
# a GPU). label_v3c.py over the sim shards m5 sends to v3c_split/sim; labels
# files appear in v3c_split/lab and are fetched back to m5 for merge_v3c.py.
# Same stack as the v3b 4x labels (this venv, cuda). Needs no simulator.
# First labels the 20-episode test shard (v3c_split/test_sim), whose labels
# are compared on m5 with the coupled generator's.
# Ends by itself once v3c_split/sim/LABEL_STOP exists and nothing is left.
# Usage: sbatch vista-sbatch/label_v3c.sbatch     (from $WORK/swm-followup/swms-hindsight)
# FAILS LOUDLY (exit 1) unless LABEL_DONE is printed.
set -u
W=$WORK/swm-followup/swms-hindsight
V=$WORK/swm-followup/swms-lt/.venv
cd $W
export HF_HOME=$WORK/hf_cache HF_HUB_CACHE=$WORK/hf_cache HF_HUB_OFFLINE=1
export PYTHONPATH=$W:$W/swm-next PYTHONUNBUFFERED=1
[ -d $WORK/hf_cache/models--Qwen--Qwen3-VL-8B-Instruct ] || { echo INIT_MISSING_JUDGE_WEIGHTS; exit 1; }
echo "START $(date '+%m-%d %H:%M') head=$(git rev-parse --short HEAD) lab=$(git hash-object swm-next/verifier/label_v3c.py | cut -c1-10)"
if ls v3c_split/test_sim/sim_*.h5 > /dev/null 2>&1; then
  $V/bin/python swm-next/verifier/label_v3c.py --device cuda --batch 96 \
      --out-dir v3c_split/test_lab v3c_split/test_sim/sim_*.h5 || { echo LABEL_TEST_FAILED; exit 1; }
fi
$V/bin/python swm-next/verifier/label_v3c.py --device cuda --batch 96 \
    --watch v3c_split/sim --out-dir v3c_split/lab | tee v3c_split/label.log
grep -q "^LABEL_DONE" v3c_split/label.log || { echo LABEL_JOB_FAILED; exit 1; }
echo "LABEL_JOB_DONE $(date '+%m-%d %H:%M')"
