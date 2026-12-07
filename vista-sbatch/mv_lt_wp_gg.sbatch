#!/bin/bash
#SBATCH -J swm-ltwpmv
#SBATCH -p gg
#SBATCH -N 1
#SBATCH -n 1
#SBATCH -t 04:00:00
#SBATCH -o %x-%j.out
# LangTable whole-proposal set: merge + verify the units that were simulated on
# Vista CPU nodes (sim_lt_wp_gg.sbatch) and labelled on a Vista GPU node
# (label_lt_wp.sbatch).
#   $LTWP_ROOT/sim/s<b>/<unit>.sim.h5  +  $LTWP_ROOT/lab/<unit>.lab.h5
#   -> $LTWP_ROOT/units/<unit>.h5  +  <unit>.verify.txt   ($LTWP_ROOT: $SCRATCH/swm-ltwp)
# verify_lt_hs.py --replay runs the first 2 episodes of each unit again from the
# stored actions and wants the same positions and frames. That only holds on the
# kind of machine that simulated the unit (units simulated on LARG drifted 2 cm
# in the replay on m5), so this job runs on a gg node, as the simulation does.
# Usage (from $WORK/swm-followup/swms-ltwp):
#   sbatch [-t HH:MM:SS] [--export=ALL,MV_PAR=60] vista-sbatch/mv_lt_wp_gg.sbatch <batch> [<batch> ...]
# Resumable: a unit that is there is skipped; a merged unit without a passing
# verify (<unit>.part.h5) is verified again; nothing is overwritten or deleted.
# FAILS LOUDLY (exit 1) unless every batch ends with MV_BATCH_OK.
set -u
W=$WORK/swm-followup/swms-ltwp
V=$WORK/swm-followup/swms-lt/.venv
LTSIM=$WORK/swm-followup/language-table
R=${LTWP_ROOT:-$SCRATCH/swm-ltwp}
PAR=${MV_PAR:-60}
[ $# -ge 1 ] || { echo "usage: mv_lt_wp_gg.sbatch <batch> [<batch> ...]"; exit 1; }
cd $W
. vista-sbatch/lt_wp_units.sh
export PYTHONPATH=$LTSIM:$W:$W/swm-next:$W/swm-next/verifier PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
export TF_USE_LEGACY_KERAS=1 HF_HUB_OFFLINE=1 HDF5_USE_FILE_LOCKING=FALSE
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export TF_NUM_INTRAOP_THREADS=1 TF_NUM_INTEROP_THREADS=1
# the venv's pybullet was built with gcc 14 (it needs GLIBCXX_3.4.32 and CXXABI_1.3.15); the system libstdc++ is older
GCCLIB=/opt/apps/gcc/14.2.0/lib64
[ -f $GCCLIB/libstdc++.so.6 ] || { echo "INIT_MISSING_GCCLIB $GCCLIB"; exit 1; }
export LD_LIBRARY_PATH=$GCCLIB:${LD_LIBRARY_PATH:-}
[ -d $LTSIM/language_table ] || { echo INIT_MISSING_SIMULATOR; exit 1; }
U=$R/units; L=$R/mv_logs/$SLURM_JOB_ID
mkdir -p $U $L
PLAN=$L/units.txt
: > $PLAN
for B in "$@"; do
  ltwp_units $B > /dev/null || { echo "INIT_MISSING_BATCH $B"; exit 1; }
  ltwp_units $B | sed "s/^/$B /" >> $PLAN
done
[ -s $PLAN ] || { echo INIT_MISSING_UNITS; exit 1; }
PY=$V/bin/python
# memory: 2 GB a process (the replay holds the simulator) in three quarters of what is available now
M=$(( $(awk '/MemAvailable/ {print int($2 / 1024)}' /proc/meminfo) * 3 / 4 / 2000 ))
[ $M -lt $PAR ] && { echo "MEMORY_BOUND $M < $PAR: running $M at a time"; PAR=$M; }
[ $PAR -ge 1 ] || { echo INIT_MISSING_MEMORY; exit 1; }
echo "START $(date '+%m-%d %H:%M') node=$(hostname -s) batches=$* units=$(wc -l < $PLAN) episodes_a_unit=$LTWP_EP par=$PAR head=$(git rev-parse --short HEAD) merge=$(git hash-object swm-next/verifier/merge_lt_hs.py | cut -c1-10) verify=$(git hash-object swm-next/verifier/verify_lt_hs.py | cut -c1-10) out=$U"

one() {   # <batch> <unit> <task> <first seed> <episodes>
  local B=$1 n=$2 t=$3 s=$4 e=$5 O P
  O=$U/$n.h5; P=$U/$n.part.h5
  [ -f $O ] && return 0
  if [ ! -f $P ]; then
    if [ ! -f $R/sim/s$B/$n.sim.h5 ] || [ ! -f $R/lab/$n.lab.h5 ]; then
      echo "MV_UNIT_NOT_READY $n"; return 1
    fi
    $PY swm-next/verifier/merge_lt_hs.py --sim $R/sim/s$B/$n.sim.h5 --lab $R/lab/$n.lab.h5 \
        --out $P > $L/$n.log 2>&1 < /dev/null \
      || { echo "MV_MERGE_FAILED $n: $(tail -n 2 $L/$n.log | tr '\n' ' ')"; return 1; }
  fi
  $PY swm-next/verifier/verify_lt_hs.py $P --task $t --seed-start $s --episodes $e --replay 2 \
      > $U/$n.verify.txt 2>> $L/$n.log < /dev/null
  if [ $? -eq 0 ] && grep -q "^VERIFY_PASS" $U/$n.verify.txt; then
    mv $P $O
  else
    echo "MV_VERIFY_FAILED $n: $(grep -E '^(FAIL|VERIFY_FAIL)' $U/$n.verify.txt | head -n 3 | tr '\n' ' ') $(tail -n 1 $L/$n.log)"
    return 1
  fi
}

FAIL=$L/failed.txt
: > $FAIL
while read -r B n t s e <&3; do
  while [ $(jobs -r | wc -l) -ge $PAR ]; do sleep 2; done
  { one $B $n $t $s $e || echo $n >> $FAIL; } &
done 3< $PLAN
wait

rc=0
for B in "$@"; do
  want=$(ltwp_n_units $B); n=0
  while read -r u t s e; do
    [ -f $U/$u.h5 ] && n=$((n + 1))
  done < <(ltwp_units $B)
  if [ $n -eq $want ]; then
    echo "MV_BATCH_OK $B units $n $(date '+%m-%d %H:%M')"
  else
    echo "MV_BATCH_INCOMPLETE $B units $n of $want"; rc=1
  fi
done
# what the batches hold, from the verifier's STATS lines (an example = one labelled probe of a cycle)
while read -r B n t s e; do
  [ -f $U/$n.h5 ] && grep -h -m 1 "^STATS " $U/$n.verify.txt
done < $PLAN | $PY -c '
import json, sys
ep = cyc = ex = 0
for line in sys.stdin:
    s = json.loads(line[6:])
    ep += s["episodes"]; cyc += s["cycles"]; ex += s["examples"]
print(f"SET_STATS episodes {ep} cycles {cyc} examples {ex} cycles_per_episode {cyc / max(ep, 1):.2f}")'
nf=$(wc -l < $FAIL)
echo "END $(date '+%m-%d %H:%M') units $(wc -l < $PLAN) failed $nf size=$(du -sh $U | cut -f1)"
[ $nf -eq 0 ] || echo "MV_FAILED_UNITS $(head -n 20 $FAIL | tr '\n' ' ')"
[ $rc -eq 0 ] && [ $nf -eq 0 ] && { echo MV_ALL_OK; exit 0; }
exit 1
