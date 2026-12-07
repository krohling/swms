#!/bin/bash
#SBATCH -J swm-wp16mv
#SBATCH -p gg
#SBATCH -N 1
#SBATCH -n 1
#SBATCH -t 01:30:00
#SBATCH -o %x-%j.out
# Whole-proposal 6M set: merge + verify the batches that were simulated on Vista
# CPU nodes (sim_wp16_gg.sbatch) and labelled on a Vista GPU node (label_wp16.sbatch).
#   $SCRATCH/swm-wp16/sim/s<B>/sim_*.h5  +  $SCRATCH/swm-wp16/lab/lab_*.h5
#   -> $WORK/swm-followup/swms-wp16/datasets_swm/bg_v3c_wp16_k8uni_hs_s<B>.h5
#      (permanent storage; logs in datasets_swm/wp16_logs/)
# verify_v3c.py --replay runs 3 episodes of each batch again from their seeds and
# wants the same states and byte-identical frames. That only holds on the kind of
# machine that simulated the batch, so this job runs on a gg node and starts the
# verifier through gl_first.py, as the simulation job does. Batches simulated on
# m5 are merged and verified on m5, not here.
# Usage (from $WORK/swm-followup/swms-wp16):
#   sbatch [-t HH:MM:SS] [--export=ALL,MV_PAR=12] vista-sbatch/mv_wp16_gg.sbatch <batch> [<batch> ...]
# Resumable: a batch whose merged file has a passing verify log is skipped; a
# merged file without one is verified again; nothing is overwritten or deleted.
# FAILS LOUDLY (exit 1) unless every batch ends with MV_BATCH_OK.
set -u
W=$WORK/swm-followup/swms-wp16
V=$WORK/swm-followup/swms-lt/.venv
R=$SCRATCH/swm-wp16
N=2700; SH=25
PAR=${MV_PAR:-12}
[ $# -ge 1 ] || { echo "usage: mv_wp16_gg.sbatch <batch> [<batch> ...]"; exit 1; }
cd $W
export PYTHONPATH=$W:$W/swm-next PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl HDF5_USE_FILE_LOCKING=FALSE
D=$W/datasets_swm; L=$D/wp16_logs
mkdir -p $L
echo "START $(date '+%m-%d %H:%M') node=$(hostname -s) batches=$* par=$PAR head=$(git rev-parse --short HEAD)"

one() {
  B=$1; O=$D/bg_v3c_wp16_k8uni_hs_s$B.h5
  if [ -f $O ] && grep -q "^VERIFY_OK 0" $L/verify_s$B.log 2> /dev/null; then
    echo "MV_BATCH_OK $B (already verified)"; return 0
  fi
  if [ ! -f $O ]; then
    ns=$(ls $R/sim/s$B 2> /dev/null | grep -c "^sim_[0-9]*\.h5$")
    nl=0; s=$B
    while [ $s -lt $((B + N)) ]; do
      [ -f $R/lab/lab_$s.h5 ] && nl=$((nl + 1))
      s=$((s + SH))
    done
    if [ $ns -ne $((N / SH)) ] || [ $nl -ne $((N / SH)) ] || [ ! -f $R/sim/s$B/LABEL_STOP ]; then
      echo "MV_BATCH_NOT_READY $B shards $ns labels $nl of $((N / SH))"; return 1
    fi
    $V/bin/python swm-next/verifier/merge_v3c.py --sim-dir $R/sim/s$B --lab-dir $R/lab \
        --seed-start $B --episodes $N --out $O > $L/merge_s$B.log 2>&1 \
      || { echo "MV_MERGE_FAILED $B: $(tail -n 2 $L/merge_s$B.log | tr '\n' ' ')"; return 1; }
  fi
  $V/bin/python -X faulthandler swm-next/verifier/gl_first.py swm-next/verifier/verify_v3c.py \
      $O --expect $N --replay 3 > $L/verify_s$B.log 2>&1
  if grep -q "^VERIFY_OK 0" $L/verify_s$B.log; then
    echo "MV_BATCH_OK $B $(date '+%H:%M') $(grep -m 1 'episodes (seeds' $L/verify_s$B.log | sed 's/^[^:]*: //')"
  else
    echo "MV_VERIFY_FAILED $B: $(grep -E '^(BAD|VERIFY_FAILED)' $L/verify_s$B.log | head -n 3 | tr '\n' ' ') $(tail -n 1 $L/verify_s$B.log)"
    return 1
  fi
}

FAIL=$L/failed_$SLURM_JOB_ID.txt
: > $FAIL
for B in "$@"; do
  while [ $(jobs -r | wc -l) -ge $PAR ]; do sleep 2; done
  { one $B || echo $B >> $FAIL; } &
done
wait
nf=$(wc -l < $FAIL)
echo "END $(date '+%m-%d %H:%M') batches $# failed $nf"
if [ $nf -eq 0 ]; then rm -f $FAIL; echo MV_ALL_OK; exit 0; fi
echo "MV_FAILED_BATCHES $(tr '\n' ' ' < $FAIL)"
exit 1
