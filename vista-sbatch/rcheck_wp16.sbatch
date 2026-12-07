#!/bin/bash
#SBATCH -J swm-wp16rc
#SBATCH -p gh
#SBATCH -N 1
#SBATCH -n 1
#SBATCH -t 00:25:00
#SBATCH -o %x-%j.out
# Renderer check for the whole-proposal 6M set (2026-12-06). Most of the set is
# drawn by Mesa's llvmpipe on Vista's CPU nodes, the rest by m5's GPU, and the
# judge is image-sensitive. This job judges, on ONE GPU, a few shards of batch
# <batch> as the CPU node drew them and the copies of the same episodes that
# rerender_v3c_shard.py drew on m5 (in $SCRATCH/swm-wp16/rcheck/m5/), then
# prints how far the answers are apart (compare_v3c_labels.py).
# The originals are judged twice: the second pass shows what the judge's own
# run-to-run difference is on identical files.
#   -> $SCRATCH/swm-wp16/rcheck/{lab_vista,lab_vista_again,lab_m5}/lab_<seed>.h5
#      $SCRATCH/swm-wp16/rcheck/compare_<job>.json  (+ repeat_<job>.json)
# Usage (from $WORK/swm-followup/swms-wp16): sbatch vista-sbatch/rcheck_wp16.sbatch <batch>
set -u
W=$WORK/swm-followup/swms-wp16
V=$WORK/swm-followup/swms-lt/.venv
R=$SCRATCH/swm-wp16; C=$R/rcheck
[ $# -eq 1 ] || { echo "usage: rcheck_wp16.sbatch <batch>"; exit 1; }
B=$1
cd $W
export PYTHONPATH=$W:$W/swm-next PYTHONUNBUFFERED=1 HDF5_USE_FILE_LOCKING=FALSE
export HF_HOME=$WORK/hf_cache HF_HUB_CACHE=$WORK/hf_cache HF_HUB_OFFLINE=1
[ -d $WORK/hf_cache/models--Qwen--Qwen3-VL-8B-Instruct ] || { echo INIT_MISSING_JUDGE_WEIGHTS; exit 1; }
ORIG=""; COPY=""; n=0
for f in $C/m5/sim_*.h5; do
  [ -f $f ] || continue
  o=$R/sim/s$B/$(basename $f)
  [ -f $o ] || { echo "RCHECK_MISSING_ORIGINAL $o"; exit 1; }
  ORIG="$ORIG $o"; COPY="$COPY $f"; n=$((n + 1))
done
[ $n -ge 1 ] || { echo "RCHECK_NO_COPIES in $C/m5"; exit 1; }
echo "START $(date '+%m-%d %H:%M') node=$(hostname -s) gpu=$(nvidia-smi --query-gpu=name --format=csv,noheader | head -n 1) batch=$B shards=$n head=$(git rev-parse --short HEAD)"

label() {  # <out dir> <shards...>
  d=$1; shift
  $V/bin/python swm-next/verifier/label_v3c.py --device cuda --batch 96 "$@" --out-dir $d 2>&1 \
    | grep --line-buffered -v -E "Warning|warnings.warn"
  [ $(ls $d 2> /dev/null | grep -c "^lab_.*\.h5$") -eq $n ] || { echo "RCHECK_LABELS_INCOMPLETE $d"; exit 1; }
}
label $C/lab_vista $ORIG
label $C/lab_m5 $COPY
label $C/lab_vista_again $ORIG

echo "== same files judged twice (run-to-run difference of the judge) =="
$V/bin/python swm-next/verifier/compare_v3c_labels.py --a $C/lab_vista --b $C/lab_vista_again \
    --json $C/repeat_$SLURM_JOB_ID.json || exit 1
echo "== CPU-node drawing (a) vs m5 drawing (b) of the same episodes =="
$V/bin/python swm-next/verifier/compare_v3c_labels.py --a $C/lab_vista --b $C/lab_m5 --rr $C/m5 \
    --json $C/compare_$SLURM_JOB_ID.json || exit 1
echo "RCHECK_DONE $(date '+%m-%d %H:%M')"
