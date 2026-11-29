#!/bin/bash
#SBATCH -J swm-lthslab
#SBATCH -p gh
#SBATCH -N 1
#SBATCH -n 1
#SBATCH -t 08:00:00
#SBATCH -o %x-%j.out
# LangTable hindsight (no-rewind) set, step 2 (Kevin 2026-11-29: simulate on
# m5, label in batches on a GPU). label_lt_hs.py over the sim shards m5 has
# sent to lt_hs/<set>/sim; the labels files appear in lt_hs/<set>/lab and are
# fetched back to m5 for merge_lt_hs.py. Needs no simulator.
# Labels every shard that is there without a labels file, then ends: it does
# not wait for more (the simulation takes far longer than the labelling).
# Usage: sbatch vista-sbatch/label_lt_hs.sbatch <set>   (from $WORK/swm-followup/swms-lthind)
# FAILS LOUDLY (exit 1) unless LABEL_DONE is printed.
set -u
SET=${1:?set}
W=$WORK/swm-followup/swms-lthind
V=$WORK/swm-followup/swms-lt/.venv
D=$WORK/swm-followup/lt_hs/$SET
cd $W
export HF_HOME=$WORK/hf_cache HF_HUB_CACHE=$WORK/hf_cache HF_HUB_OFFLINE=1
export PYTHONPATH=$W:$W/swm-next:$W/swm-next/verifier PYTHONUNBUFFERED=1
[ -d $WORK/hf_cache/models--Qwen--Qwen3-VL-8B-Instruct ] || { echo INIT_MISSING_JUDGE_WEIGHTS; exit 1; }
ls $D/sim/*.sim.h5 > /dev/null 2>&1 || { echo "INIT_MISSING no sim shards in $D/sim"; exit 1; }
mkdir -p $D/lab
echo "START $(date '+%m-%d %H:%M') set=$SET head=$(git rev-parse --short HEAD) shards=$(ls $D/sim/*.sim.h5 | wc -l) labelled=$(ls $D/lab 2>/dev/null | grep -c 'lab\.h5$')"
$V/bin/python swm-next/verifier/label_lt_hs.py --device cuda --batch 32 \
    --out-dir $D/lab $D/sim/*.sim.h5 | tee $D/label-$SLURM_JOB_ID.log
grep -q "^LABEL_DONE" $D/label-$SLURM_JOB_ID.log || { echo LABEL_JOB_FAILED; exit 1; }
echo "LABEL_JOB_DONE $(date '+%m-%d %H:%M') labelled=$(ls $D/lab | grep -c 'lab\.h5$')"
