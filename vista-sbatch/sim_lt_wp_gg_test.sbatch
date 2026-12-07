#!/bin/bash
#SBATCH -J swm-ltwptest
#SBATCH -p gg
#SBATCH -N 1
#SBATCH -n 1
#SBATCH -t 01:15:00
#SBATCH -o %x-%j.out
# LangTable whole-proposal set: can the simulation fan out on a Vista CPU node
# (Kevin 2026-12-07: the OGB acceleration strategy for LangTable)? This is a
# TEST: its seeds (990000+) are outside every data range, its output is not data.
# datagen_lt_hs_sim.py as on m5 (policy on the CPU), with whole proposals:
# actions_per_cycle 16, lookahead 16, MAXC cycles (8 = 128 steps; the episode
# length is not settled). One thread per process.
#   stage 1  one process alone, EP episodes of one task: seconds per episode
#            (policy, simulator) and the memory of a single process
#   stage 2  NP2 processes at once (fewer if memory binds), EP episodes each,
#            the five tasks in turn: pace and memory with the node half full
#   stage 3  as many processes as memory allows, at most NP3
#   In stages 2 and 3 process 0 simulates stage 1's unit again and the files
#   are compared: is the simulation repeatable on this site, alone and under
#   load. (The verifier's replay of stored actions needs labelled, merged
#   units and is not part of this test.)
# Usage (from $WORK/swm-followup/swms-ltwp): sbatch vista-sbatch/sim_lt_wp_gg_test.sbatch
# FAILS LOUDLY (exit 1) unless "LTWP_TEST_DONE ... rc=0" is printed.
set -u
W=$WORK/swm-followup/swms-ltwp
V=$WORK/swm-followup/swms-lt/.venv
LTSIM=$WORK/swm-followup/language-table
LTPOL=$WORK/swm-followup/swms/ckpts/lt_base_diffusion
OUT=$SCRATCH/swm-ltwp/test/$SLURM_JOB_ID
MAXC=${MAXC:-8}; EP=${EP:-6}; NP2=${NP2:-70}; NP3=${NP3:-140}; LIM=${LIM:-20m}
TA=(green_cube_blue_moon red_moon_green_star red_pentagon_blue_moon yellow_pentagon_red_moon yellow_star_blue_cube)
T1=${TA[0]}; S1=990000
cd $W
export PYTHONPATH=$LTSIM:$W:$W/swm-next:$W/swm-next/verifier PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
export TF_USE_LEGACY_KERAS=1 HF_HUB_OFFLINE=1 HDF5_USE_FILE_LOCKING=FALSE
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export TF_NUM_INTRAOP_THREADS=1 TF_NUM_INTEROP_THREADS=1
# the venv's pybullet was built with gcc 14 (it needs GLIBCXX_3.4.32 and CXXABI_1.3.15); the system libstdc++ is older
GCCLIB=/opt/apps/gcc/14.2.0/lib64
[ -f $GCCLIB/libstdc++.so.6 ] || { echo "INIT_MISSING_GCCLIB $GCCLIB"; exit 1; }
export LD_LIBRARY_PATH=$GCCLIB:${LD_LIBRARY_PATH:-}
for T in "${TA[@]}"; do
  [ -f $LTPOL/$T.pt ] || { echo "INIT_MISSING_POLICY $T"; exit 1; }
  [ -f swm-next/configs/verifier_mpc_lt_$T.yaml ] || { echo "INIT_MISSING_CONFIG $T"; exit 1; }
done
[ -d $LTSIM/language_table ] || { echo INIT_MISSING_SIMULATOR; exit 1; }
mkdir -p $OUT/s1
PY=$V/bin/python
$PY - > $OUT/imports.log 2>&1 <<'EOF' || { tail -n 15 $OUT/imports.log; echo INIT_MISSING_IMPORTS; exit 1; }
import h5py, numpy, pybullet, tensorflow, tf_agents, torch
import language_table
print("VERSIONS tf", tensorflow.__version__, "torch", torch.__version__,
      "numpy", numpy.__version__, "pybullet", pybullet.getAPIVersion(),
      "torch_threads", torch.get_num_threads(),
      "language_table", language_table.__file__, flush=True)
EOF
grep "^VERSIONS" $OUT/imports.log
CODE="$(git rev-parse HEAD) $(git status --porcelain | tr '\n' ';') lt=$(git -C $LTSIM rev-parse HEAD)"
SIM="$PY swm-next/verifier/datagen_lt_hs_sim.py --set device=cpu --set actions_per_cycle=16 --set max_cycles=$MAXC --lookahead 16"
ERR="Error|ERROR|Traceback|assert|Fatal|Segmentation|Aborted|Killed|Terminated"
EPL='^\[[0-9]*/[0-9]*\] seed '   # the simulator's line for a finished episode
# nproc reads OMP_NUM_THREADS (=1 above) as the core count unless it is taken out of its environment
C=$(env -u OMP_NUM_THREADS -u OMP_THREAD_LIMIT nproc)
echo "START $(date '+%m-%d %H:%M') node=$(hostname -s) cores=$C mem_gb=$(awk '/MemTotal/ {print int($2 / 1048576)}' /proc/meminfo) head=$(git rev-parse --short HEAD) sim=$(git hash-object swm-next/verifier/datagen_lt_hs_sim.py | cut -c1-10) simulator=$(git -C $LTSIM rev-parse --short HEAD) max_cycles=$MAXC episodes_per_unit=$EP"
RC=0

run_unit() {   # <task> <first seed> <out> <log>
  timeout $LIM $SIM --config swm-next/configs/verifier_mpc_lt_$1.yaml \
      --set diffusion_path=$LTPOL/$1.pt --episodes $EP --seed-start $2 \
      --code-state "$CODE" --out $3 > $4 2>&1
}

pace() {   # <processes> <log> [<log> ...]: the episode lines' wall, policy and simulator seconds
  local np=$1; shift
  grep -h "$EPL" "$@" | sed -E 's/.* ([0-9]+)s \[policy ([0-9]+) sim ([0-9]+)\].*/\1 \2 \3/' \
      | awk -v np=$np '{w += $1; p += $2; s += $3; n++} END {if (n && w) printf "PACE episodes %d wall_s_per_ep %.1f policy_s %.1f sim_s %.1f node_episodes_per_hour %d\n", n, w / n, p / n, s / n, np * 3600 * n / w; else print "PACE no episode lines"}'
}

monitor() {   # <stage dir>: a line every 30 s; the stage reads its peaks from them
  local line
  while sleep 30; do
    line="PROGRESS $(date '+%H:%M:%S') episodes $(cat $1/w*.log 2> /dev/null | grep -c "$EPL") $(ps -u $USER -o rss=,comm= | awk '$2 ~ /python/ {n++; t += $1; if ($1 > m) m = $1} END {printf "procs %d rss_sum_gb %.1f rss_max_mb %d", n, t / 1048576, m / 1024}') mem_avail_mb $(awk '/MemAvailable/ {print int($2 / 1024)}' /proc/meminfo) load $(cut -d' ' -f1 /proc/loadavg)"
    echo "$line"; echo "$line" >> $1/progress.log
  done
}

peak() {   # <stage dir> <field> <min|max>
  awk -v f=$2 '{for (i = 1; i < NF; i++) if ($i == f) print $(i + 1)}' $1/progress.log 2> /dev/null \
      | sort -n | { [ $3 = min ] && head -n 1 || tail -n 1; }
}

stage() {   # <name> <processes> <first seed of process 1>
  local D=$OUT/$1 np=$2 base=$3 pids j t0 t1 n avail0 minav
  mkdir -p $D
  avail0=$(awk '/MemAvailable/ {print int($2 / 1024)}' /proc/meminfo)
  t0=$(date +%s)
  run_unit $T1 $S1 $D/u0.sim.h5 $D/w0.log &
  pids=$!
  for j in $(seq 1 $((np - 1))); do
    run_unit ${TA[$((j % 5))]} $((base + j * 10)) $D/u$j.sim.h5 $D/w$j.log &
    pids="$pids $!"
  done
  monitor $D &
  MON=$!
  wait $pids
  kill $MON 2> /dev/null
  t1=$(date +%s)
  n=$(ls $D/u*.sim.h5 2> /dev/null | wc -l)
  minav=$(peak $D mem_avail_mb min)
  COST=$(( (avail0 - ${minav:-$avail0}) / np ))
  echo "STAGE $1 processes $np units_done $n wall_s $((t1 - t0)) mem_avail_before_mb $avail0 mem_avail_min_mb ${minav:-NA} mb_per_process $COST rss_max_mb $(peak $D rss_max_mb max) load_max $(peak $D load max)"
  pace $np $D/w*.log
  $PY swm-next/verifier/compare_lt_sim.py summary $D/u*.sim.h5 2>&1 | tail -n 1
  echo "error lines $(cat $D/w*.log | grep -c -E "$ERR")"
  cat $D/w*.log | grep -E "$ERR" | cut -c1-200 | sort | uniq -c | sort -rn | head -n 3
  if [ -f $D/u0.sim.h5 ]; then
    echo "repeat of stage 1's unit in $1: $($PY swm-next/verifier/compare_lt_sim.py compare $OUT/s1/u0.sim.h5 $D/u0.sim.h5 2>&1 | tail -n 4 | tr '\n' '|')"
  else
    echo "COMPARE_MISSING $1"
  fi
  [ $n -eq $np ] || { echo "STAGE_INCOMPLETE $1 units $n of $np"; RC=1; }
}

# stage 1: one process alone (this is also the check that the simulator runs here at all)
t0=$(date +%s)
/usr/bin/time -v -o $OUT/s1/time.txt timeout $LIM $SIM --config swm-next/configs/verifier_mpc_lt_$T1.yaml \
    --set diffusion_path=$LTPOL/$T1.pt --episodes $EP --seed-start $S1 \
    --code-state "$CODE" --out $OUT/s1/u0.sim.h5 > $OUT/s1/w0.log 2>&1
t1=$(date +%s)
grep -q "^SIM_DONE" $OUT/s1/w0.log || { grep -v -E "Warning|warnings.warn" $OUT/s1/w0.log | tail -n 20; echo INIT_MISSING_SIM; exit 1; }
RSS1=$(( $(awk '/Maximum resident set size/ {print $NF}' $OUT/s1/time.txt) / 1024 ))
echo "STAGE s1 processes 1 wall_s $((t1 - t0)) rss_max_mb $RSS1 shard_mb $(( $(stat -c %s $OUT/s1/u0.sim.h5) / 1048576 ))"
grep "$EPL" $OUT/s1/w0.log | cut -c1-160
pace 1 $OUT/s1/w0.log
$PY swm-next/verifier/compare_lt_sim.py summary $OUT/s1/u0.sim.h5 2>&1 | tail -n 1

# stage 2: half the node, fewer if a single process' memory says so
[ $RSS1 -lt 300 ] && RSS1=300
A=$(awk '/MemAvailable/ {print int($2 / 1024)}' /proc/meminfo)
n2=$(( A * 3 / 4 / RSS1 ))
[ $n2 -gt $NP2 ] && n2=$NP2
[ $n2 -lt 2 ] && n2=2
stage s2 $n2 991000

# stage 3: what stage 2 took from the node per process decides how many fit in three quarters of it
[ $COST -lt 300 ] && COST=300
A=$(awk '/MemAvailable/ {print int($2 / 1024)}' /proc/meminfo)
n3=$(( A * 3 / 4 / COST ))
[ $n3 -gt $NP3 ] && n3=$NP3
[ $n3 -gt $((C - 4)) ] && n3=$((C - 4))
if [ $n3 -ge $((n2 + 10)) ]; then
  stage s3 $n3 993000
else
  echo "STAGE3_SKIPPED memory allows $n3 processes, stage 2 ran $n2"
fi
echo "LTWP_TEST_DONE $(date '+%m-%d %H:%M') rc=$RC out=$OUT size=$(du -sh $OUT | cut -f1)"
exit $RC
