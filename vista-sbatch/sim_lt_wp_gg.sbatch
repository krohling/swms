#!/bin/bash
#SBATCH -J swm-ltwpsim
#SBATCH -p gg
#SBATCH -N 1
#SBATCH -n 1
#SBATCH -t 08:00:00
#SBATCH -o %x-%j.out
# LangTable whole-proposal set, simulation on a Vista CPU node (Kevin 2026-12-07:
# a 6M whole-proposal LangTable set with the OGB acceleration strategy).
# datagen_lt_hs_sim.py as on m5 (policy on the CPU, one thread per process), with
# whole proposals: actions_per_cycle 16, lookahead 16, MAXC cycles an episode.
# NPROC processes share the node; each takes the next unclaimed unit of the job's
# batches and simulates it in a process of its own (LangTable's reset depends on
# the episode before it, so a unit is one process from its first episode on; that
# is also what the verifier replays).
#   batch b = 50 units of 54 episodes (vista-sbatch/lt_wp_units.sh)
#   -> $LTWP_ROOT/sim/s<b>/<unit>.sim.h5      ($LTWP_ROOT: $SCRATCH/swm-ltwp)
#      (an intermediate that the seeds regenerate; labels + merge turn the
#       units into the set's files)
# Usage (from $WORK/swm-followup/swms-ltwp):
#   sbatch [-t HH:MM:SS] --export=ALL,MAXC=<cycles>[,NPROC=120] vista-sbatch/sim_lt_wp_gg.sbatch <batch> [<batch> ...]
# MAXC has no default: the episode length is a decision, not a setting.
# The node test (job 1200558, 2026-12-07): 120 processes are what the memory of
# a node allows (1.45 GB a process, 53 of 237 GB left), 32.9 s an episode.
# Resumable: a finished unit is skipped and a unit that was cut off starts again
# (its partial file is set aside as <unit>.sim.h5.part.cut<time>, not deleted),
# so the same line can be submitted again after a time-out. Two jobs must not be
# given the same batch.
# FAILS LOUDLY (exit 1) unless every unit of every batch is there at the end.
set -u
W=$WORK/swm-followup/swms-ltwp
V=$WORK/swm-followup/swms-lt/.venv
LTSIM=$WORK/swm-followup/language-table
LTPOL=$WORK/swm-followup/swms/ckpts/lt_base_diffusion
R=${LTWP_ROOT:-$SCRATCH/swm-ltwp}
MAXC=${MAXC:?set MAXC (cycles of 16 actions an episode) with --export=ALL,MAXC=<n>}
NPROC=${NPROC:-120}; LIM=${LIM:-150m}
[ $# -ge 1 ] || { echo "usage: sim_lt_wp_gg.sbatch <batch> [<batch> ...]"; exit 1; }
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
for T in "${LTWP_TASKS[@]}"; do
  [ -f $LTPOL/$T.pt ] || { echo "INIT_MISSING_POLICY $T"; exit 1; }
  [ -f swm-next/configs/verifier_mpc_lt_$T.yaml ] || { echo "INIT_MISSING_CONFIG $T"; exit 1; }
done
[ -d $LTSIM/language_table ] || { echo INIT_MISSING_SIMULATOR; exit 1; }
LOGS=$R/sim_logs/$SLURM_JOB_ID; LOCK=$R/sim_claims/$SLURM_JOB_ID
mkdir -p $LOGS $LOCK
PLAN=$LOGS/units.txt
: > $PLAN
for B in "$@"; do
  ltwp_units $B > /dev/null || { echo "INIT_MISSING_BATCH $B"; exit 1; }
  ltwp_units $B | sed "s/^/$B /" >> $PLAN
  mkdir -p $R/sim/s$B
done
[ -s $PLAN ] || { echo INIT_MISSING_UNITS; exit 1; }
PY=$V/bin/python
CODE="$(git rev-parse HEAD) $(git status --porcelain | tr '\n' ';') lt=$(git -C $LTSIM rev-parse HEAD)"
SIM="$PY swm-next/verifier/datagen_lt_hs_sim.py --set device=cpu --set actions_per_cycle=16 --set max_cycles=$MAXC --lookahead 16"
ERR="Error|ERROR|Traceback|assert|Fatal|Segmentation|Aborted|Killed|Terminated"
EPL='^\[[0-9]*/[0-9]*\] seed '   # the simulator's line for a finished episode
# the simulator itself, one episode outside every batch, before the node is filled
T1=${LTWP_TASKS[0]}
timeout 20m $SIM --config swm-next/configs/verifier_mpc_lt_$T1.yaml --set diffusion_path=$LTPOL/$T1.pt \
    --episodes 1 --seed-start 990000 --code-state "$CODE" --out $LOGS/preflight.sim.h5 > $LOGS/preflight.log 2>&1
grep -q "^SIM_DONE" $LOGS/preflight.log || { grep -v -E "Warning|warnings.warn" $LOGS/preflight.log | tail -n 15; echo INIT_MISSING_SIM; exit 1; }
# nproc reads OMP_NUM_THREADS (=1 above) as the core count unless it is taken out of its environment
C=$(env -u OMP_NUM_THREADS -u OMP_THREAD_LIMIT nproc)
[ $C -lt $NPROC ] && { echo "CORES_BOUND $C < $NPROC: running $C processes"; NPROC=$C; }
# memory: 1.5 GB a process in three quarters of what is available now
M=$(( $(awk '/MemAvailable/ {print int($2 / 1024)}' /proc/meminfo) * 3 / 4 / 1500 ))
[ $M -lt $NPROC ] && { echo "MEMORY_BOUND $M < $NPROC: running $M processes"; NPROC=$M; }
[ $NPROC -ge 1 ] || { echo INIT_MISSING_MEMORY; exit 1; }
echo "START $(date '+%m-%d %H:%M') node=$(hostname -s) cores=$C mem_gb=$(awk '/MemTotal/ {print int($2 / 1048576)}' /proc/meminfo) batches=$* units=$(wc -l < $PLAN) episodes_a_unit=$LTWP_EP nproc=$NPROC max_cycles=$MAXC open_files=$(ulimit -n) head=$(git rev-parse --short HEAD) sim=$(git hash-object swm-next/verifier/datagen_lt_hs_sim.py | cut -c1-10) simulator=$(git -C $LTSIM rev-parse --short HEAD) out=$R/sim"

worker() {
  local B n t s e o rc
  while read -r B n t s e; do
    o=$R/sim/s$B/$n.sim.h5
    [ -e $o ] && continue
    mkdir $LOCK/$n 2> /dev/null || continue
    # a unit that an earlier job did not finish starts again: the simulator
    # would resume it, but then its later episodes come from a second process
    [ -e $o.part ] && mv $o.part $o.part.cut$(date +%s)
    echo "UNIT_START $n $(date '+%H:%M:%S')"
    timeout $LIM $SIM --config swm-next/configs/verifier_mpc_lt_$t.yaml \
        --set diffusion_path=$LTPOL/$t.pt --episodes $e --seed-start $s \
        --code-state "$CODE" --out $o > $LOGS/$n.log 2>&1 < /dev/null
    rc=$?
    [ -f $o ] && echo "UNIT_DONE $n $(date '+%H:%M:%S')" || echo "SIM_UNIT_FAILED $n rc=$rc"
  done < $PLAN
}

pids=""
for j in $(seq 0 $((NPROC - 1))); do
  worker > $LOGS/w$j.log 2>&1 &
  pids="$pids $!"
done
# pace and memory, every 3 minutes (episodes = episode lines in this job's unit logs)
( while sleep 180; do
    echo "PROGRESS $(date '+%m-%d %H:%M') units $(cat $LOGS/w*.log 2> /dev/null | grep -c '^UNIT_DONE') of $(wc -l < $PLAN) episodes $(cat $LOGS/b*.log 2> /dev/null | grep -c "$EPL") rss_max_mb $(ps -u $USER -o rss=,comm= | awk '$2 ~ /python/ {if ($1 > m) m = $1} END {print int(m / 1024)}') mem_avail_gb $(awk '/MemAvailable/ {print int($2 / 1048576)}' /proc/meminfo) load $(cut -d' ' -f1 /proc/loadavg) errors $(cat $LOGS/b*.log $LOGS/w*.log 2> /dev/null | grep -c -E "$ERR|SIM_UNIT_FAILED")"
  done ) &
MON=$!
wait $pids
kill $MON 2> /dev/null

rc=0
for B in "$@"; do
  want=$(ltwp_n_units $B); n=0
  while read -r u t s e; do
    [ -f $R/sim/s$B/$u.sim.h5 ] && n=$((n + 1))
  done < <(ltwp_units $B)
  if [ $n -eq $want ]; then
    # tells the label job watching this batch (label_lt_hs.py --watch) that no more units will come
    touch $R/sim/s$B/LABEL_STOP
    echo "SIM_BATCH_DONE $B units $n $(date '+%m-%d %H:%M')"
  else
    echo "SIM_BATCH_INCOMPLETE $B units $n of $want $(date '+%m-%d %H:%M')"; rc=1
  fi
done
grep -h "$EPL" $LOGS/b*.log 2> /dev/null | sed -E 's/.* ([0-9]+)s \[policy ([0-9]+) sim ([0-9]+)\].*/\1 \2 \3/' \
    | awk -v np=$NPROC '{w += $1; p += $2; s += $3; n++} END {if (n && w) printf "PACE episodes %d wall_s_per_ep %.1f policy_s %.1f sim_s %.1f node_episodes_per_hour %d\n", n, w / n, p / n, s / n, np * 3600 * n / w; else print "PACE no episode lines"}'
echo "END $(date '+%m-%d %H:%M') episodes $(cat $LOGS/b*.log 2> /dev/null | grep -c "$EPL") errors $(cat $LOGS/b*.log $LOGS/w*.log 2> /dev/null | grep -c -E "$ERR|SIM_UNIT_FAILED") size=$(du -sh $R/sim | cut -f1)"
exit $rc
