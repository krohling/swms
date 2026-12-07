#!/bin/bash
#SBATCH -J swm-ltwplab
#SBATCH -p gh
#SBATCH -N 1
#SBATCH -n 1
#SBATCH -t 08:00:00
#SBATCH -o %x-%j.out
# LangTable whole-proposal set, labels on a Vista GPU node. label_lt_hs.py follows
# the unit directories of this job's batches ($LTWP_ROOT/sim/s<b>/, written by
# sim_lt_wp_gg.sbatch) and ends when every one of them has its LABEL_STOP file
# and nothing is left to label. Needs the judge and nothing else: no simulator.
#   -> $LTWP_ROOT/lab/<unit>.lab.h5      ($LTWP_ROOT: $SCRATCH/swm-ltwp)
#      (one flat directory: a unit name belongs to one batch)
# label_lt_hs.py does not claim a unit, so a batch must belong to ONE label job.
# The job writes its id to $LTWP_ROOT/lab_claims/s<b>/job and refuses a batch
# whose claiming job is still in the queue; the claim of a job that has ended is
# taken over (the same line submitted again after a time-out).
# Usage (from $WORK/swm-followup/swms-ltwp):
#   sbatch [-p gh-dev -t 00:45:00] vista-sbatch/label_lt_wp.sbatch <batch> [<batch> ...]
# Resumable: a unit whose labels file exists is skipped.
# FAILS LOUDLY (exit 1) unless LABEL_DONE is printed and every batch has all its labels files.
set -u
W=$WORK/swm-followup/swms-ltwp
V=$WORK/swm-followup/swms-lt/.venv
R=${LTWP_ROOT:-$SCRATCH/swm-ltwp}
[ $# -ge 1 ] || { echo "usage: label_lt_wp.sbatch <batch> [<batch> ...]"; exit 1; }
cd $W
. vista-sbatch/lt_wp_units.sh
export PYTHONPATH=$W:$W/swm-next:$W/swm-next/verifier PYTHONUNBUFFERED=1 HDF5_USE_FILE_LOCKING=FALSE
export HF_HOME=$WORK/hf_cache HF_HUB_CACHE=$WORK/hf_cache HF_HUB_OFFLINE=1
[ -d $WORK/hf_cache/models--Qwen--Qwen3-VL-8B-Instruct ] || { echo INIT_MISSING_JUDGE_WEIGHTS; exit 1; }
for B in "$@"; do
  ltwp_units $B > /dev/null || { echo "INIT_MISSING_BATCH $B"; exit 1; }
done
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
  mkdir -p $R/sim/s$B
  WATCH="$WATCH --watch $R/sim/s$B"
done
LOG=$R/lab_logs/label_$SLURM_JOB_ID.log
echo "START $(date '+%m-%d %H:%M') node=$(hostname -s) gpu=$(nvidia-smi --query-gpu=name --format=csv,noheader | head -n 1) batches=$* episodes_a_unit=$LTWP_EP open_files=$(ulimit -n) root=$R head=$(git rev-parse --short HEAD) lab=$(git hash-object swm-next/verifier/label_lt_hs.py | cut -c1-10)"

$V/bin/python swm-next/verifier/label_lt_hs.py --device cuda --batch 32 \
    $WATCH --out-dir $R/lab 2>&1 | tee $LOG | grep --line-buffered -v -E "Warning|warnings.warn"

echo "END $(date '+%m-%d %H:%M') units labelled by this job: $(grep -c '^LABELLED' $LOG)"
grep -q "^LABEL_DONE" $LOG || { echo LABEL_NOT_DONE; exit 1; }
rc=0
for B in "$@"; do
  want=$(ltwp_n_units $B); n=0
  while read -r u t s e; do
    [ -f $R/lab/$u.lab.h5 ] && n=$((n + 1))
  done < <(ltwp_units $B)
  if [ $n -eq $want ]; then
    echo "LABEL_BATCH_DONE $B $(date '+%m-%d %H:%M')"
  else
    echo "LABEL_BATCH_INCOMPLETE $B labels $n of $want"; rc=1
  fi
done
exit $rc
