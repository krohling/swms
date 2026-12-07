#!/bin/bash
#SBATCH -J swm-wp16lab
#SBATCH -p gh
#SBATCH -N 1
#SBATCH -n 1
#SBATCH -t 05:00:00
#SBATCH -o %x-%j.out
# Whole-proposal 6M set, labels on a Vista GPU node (Kevin 2026-12-06: label jobs
# on Vista GPU nodes, the intermediate files on scratch). label_v3c.py follows
# the shard directories of this job's batches ($SCRATCH/swm-wp16/sim/s<B>/:
# written by sim_wp16_gg.sbatch, or relayed from m5) and ends when every one of
# them has its LABEL_STOP file and nothing is left to label.
#   -> $SCRATCH/swm-wp16/lab/lab_<first seed of the shard>.h5
#      (one flat directory: a seed belongs to one shard of one batch)
# label_v3c.py does not claim a shard, so a batch must belong to ONE label job.
# The job writes its id to $SCRATCH/swm-wp16/lab_claims/s<B>/job and refuses a
# batch whose claiming job is still in the queue; the claim of a job that has
# ended is taken over (the same line submitted again after a time-out).
# Usage (from $WORK/swm-followup/swms-wp16):
#   sbatch [-p gh-dev -t 00:45:00] vista-sbatch/label_wp16.sbatch <batch> [<batch> ...]
# Batches relayed from m5 hold 27 shards of 100 episodes, not 108 of 25:
#   sbatch -t 01:00:00 --export=ALL,WP16_SH=100 vista-sbatch/label_wp16.sbatch <batch> [<batch> ...]
# Resumable: a shard whose labels file exists is skipped.
# FAILS LOUDLY (exit 1) unless LABEL_DONE is printed and every batch has all its labels files.
set -u
W=$WORK/swm-followup/swms-wp16
V=$WORK/swm-followup/swms-lt/.venv
R=$SCRATCH/swm-wp16
N=2700; SH=${WP16_SH:-25}
[ $# -ge 1 ] || { echo "usage: label_wp16.sbatch <batch> [<batch> ...]"; exit 1; }
cd $W
export PYTHONPATH=$W:$W/swm-next PYTHONUNBUFFERED=1 HDF5_USE_FILE_LOCKING=FALSE
export HF_HOME=$WORK/hf_cache HF_HUB_CACHE=$WORK/hf_cache HF_HUB_OFFLINE=1
[ -d $WORK/hf_cache/models--Qwen--Qwen3-VL-8B-Instruct ] || { echo INIT_MISSING_JUDGE_WEIGHTS; exit 1; }
mkdir -p $R/lab $R/lab_claims $R/lab_logs
WATCH=""
for B in "$@"; do
  c=$R/lab_claims/s$B
  if ! mkdir $c 2> /dev/null; then
    # another job made the claim: give it a moment to write its id, then see whether it is still queued
    [ -s $c/job ] || sleep 5
    o=$(cat $c/job 2> /dev/null)
    if [ -n "$o" ] && [ "$o" != "$SLURM_JOB_ID" ] && [ -n "$(squeue -h -j $o -o %i 2> /dev/null)" ]; then
      echo "LABEL_BATCH_CLAIMED $B by job $o"; exit 1
    fi
  fi
  echo $SLURM_JOB_ID > $c/job
  WATCH="$WATCH --watch $R/sim/s$B"
done
LOG=$R/lab_logs/label_$SLURM_JOB_ID.log
echo "START $(date '+%m-%d %H:%M') node=$(hostname -s) gpu=$(nvidia-smi --query-gpu=name --format=csv,noheader | head -n 1) batches=$* head=$(git rev-parse --short HEAD) lab=$(git hash-object swm-next/verifier/label_v3c.py | cut -c1-10)"

$V/bin/python swm-next/verifier/label_v3c.py --device cuda --batch 96 \
    $WATCH --out-dir $R/lab 2>&1 | tee $LOG | grep --line-buffered -v -E "Warning|warnings.warn"

echo "END $(date '+%m-%d %H:%M') shards labelled by this job: $(grep -c '^LABELLED' $LOG)"
grep -q "^LABEL_DONE" $LOG || { echo LABEL_NOT_DONE; exit 1; }
rc=0
for B in "$@"; do
  n=0; s=$B
  while [ $s -lt $((B + N)) ]; do
    [ -f $R/lab/lab_$s.h5 ] && n=$((n + 1))
    s=$((s + SH))
  done
  if [ $n -eq $((N / SH)) ]; then
    echo "LABEL_BATCH_DONE $B $(date '+%m-%d %H:%M')"
  else
    echo "LABEL_BATCH_INCOMPLETE $B labels $n of $((N / SH))"; rc=1
  fi
done
exit $rc
