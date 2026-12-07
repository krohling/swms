#!/bin/bash
#SBATCH -J swm-wp16sim
#SBATCH -p gg
#SBATCH -N 1
#SBATCH -n 1
#SBATCH -t 08:00:00
#SBATCH -o %x-%j.out
# Whole-proposal 6M set, simulation on a Vista CPU node (Kevin 2026-12-06: can
# the simulation fan out on Vista's CPU machines). datagen_v3c_sim.py +
# datagen_v3c_wp16.yaml as on m5, with the base policy on the CPU (device: cpu,
# one thread per process) and MuJoCo rendering through EGL (a gg node has no
# GPU, so this is Mesa's software renderer: the job prints GL_RENDERER).
# The simulator is started through gl_first.py: started plainly it segfaults on
# these nodes when it builds its environment (see that file).
# NPROC processes share the node; each takes the next unclaimed shard of the
# job's batches, so every core stays busy until the last shard.
#   batch B = seeds B .. B+2699, shards of SH episodes
#   -> $SCRATCH/swm-wp16/sim/s<B>/sim_<first seed>.h5
#      (shards are an intermediate that the seeds regenerate; labels + merge
#       turn them into the set's files on /work)
# Usage (from $WORK/swm-followup/swms-wp16):
#   sbatch [-t HH:MM:SS] [--export=ALL,NPROC=64] vista-sbatch/sim_wp16_gg.sbatch <batch> [<batch> ...]
# Resumable: a finished shard is skipped, a partial one resumed, so the same
# line can be submitted again after a time-out. Two jobs must not be given the
# same batch.
# FAILS LOUDLY (exit 1) unless every shard of every batch is there at the end.
set -u
W=$WORK/swm-followup/swms-wp16
V=$WORK/swm-followup/swms-lt/.venv
OUT=$SCRATCH/swm-wp16/sim
# 100 processes: memory is the limit. The rate test (job 1198997, one batch, 108 processes) left 31-34 GB
# of 237 free at 1.9-2.7 GB a process; the load was ~390 on 144 cores, so 8 fewer should cost little pace.
N=2700; SH=${SH:-25}; NPROC=${NPROC:-100}
[ $# -ge 1 ] || { echo "usage: sim_wp16_gg.sbatch <batch> [<batch> ...]"; exit 1; }
cd $W
export PYTHONPATH=$W:$W/swm-next PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl HDF5_USE_FILE_LOCKING=FALSE
[ -f $W/ckpts/ogbench_base_diffusion/blue_cube_green_cube.pt ] || { echo INIT_MISSING_DIFFUSION_CKPT; exit 1; }
LOGS=$OUT/logs/$SLURM_JOB_ID; LOCK=$OUT/claims/$SLURM_JOB_ID
mkdir -p $LOGS $LOCK
CFG=$LOGS/datagen_v3c_wp16_cpu.yaml
sed "s/^device:.*/device: cpu/" swm-next/configs/datagen_v3c_wp16.yaml > $CFG
grep -q "^device: cpu" $CFG || { echo INIT_MISSING_CPU_CONFIG; exit 1; }
# the renderer this node gives: the frames, and so the judge's answers, depend on it
$V/bin/python - <<'EOF' || { echo INIT_MISSING_GL; exit 1; }
import mujoco
from OpenGL import GL
ctx = mujoco.GLContext(64, 64)
ctx.make_current()
print("GL_RENDERER", GL.glGetString(GL.GL_RENDERER).decode(), "|",
      GL.glGetString(GL.GL_VERSION).decode(), flush=True)
EOF
SIM="$V/bin/python -X faulthandler swm-next/verifier/gl_first.py swm-next/verifier/datagen_v3c_sim.py --config $CFG"
ERR="Error|ERROR|Traceback|assert|Fatal|Segmentation|Aborted|Killed"
# the simulator itself, one episode outside every batch, before the node is filled:
# the context check above passes in cases where the simulator still dies
$SIM --episodes 1 --seed-start 990000 --out $LOGS/preflight.h5 > $LOGS/preflight.log 2>&1
grep -q "^SIM_DONE" $LOGS/preflight.log || { grep -v -E "Warning|warnings.warn" $LOGS/preflight.log | tail -n 15; echo INIT_MISSING_SIM; exit 1; }
# nproc reads OMP_NUM_THREADS (=1 above) as the core count unless it is taken out of its environment
C=$(env -u OMP_NUM_THREADS -u OMP_THREAD_LIMIT nproc)
[ $C -lt $NPROC ] && { echo "CORES_BOUND $C < $NPROC: running $C processes"; NPROC=$C; }
echo "START $(date '+%m-%d %H:%M') node=$(hostname -s) cores=$C mem_gb=$(awk '/MemTotal/ {print int($2 / 1048576)}' /proc/meminfo) batches=$* nproc=$NPROC shard=$SH head=$(git rev-parse --short HEAD) gen=$(git hash-object swm-next/verifier/datagen_v3c_sim.py | cut -c1-10) cfg=$(git hash-object swm-next/configs/datagen_v3c_wp16.yaml | cut -c1-10)"

sim_shard() {
  $SIM --episodes $SH --seed-start $1 --out $2 2>&1 \
      | grep --line-buffered -E "^\[|^SIM_DONE|$ERR"
}

worker() {
  for B in "$@"; do
    s=$B
    while [ $s -lt $((B + N)) ]; do
      o=$OUT/s$B/sim_$s.h5
      if [ ! -e $o ] && mkdir $LOCK/$s 2>/dev/null; then
        sim_shard $s $o
        # a partial file an earlier job was killed in can be unreadable: set it aside, simulate the shard afresh
        if [ ! -f $o ] && [ -e $o.part ]; then
          mv $o.part $o.part.bad.$SLURM_JOB_ID && echo "SIM_SHARD_RETRY $s (partial file set aside)"
          sim_shard $s $o
        fi
        [ -f $o ] || echo "SIM_SHARD_FAILED $s"
      fi
      s=$((s + SH))
    done
  done
}

pids=""
for j in $(seq 0 $((NPROC - 1))); do
  worker "$@" > $LOGS/w$j.log 2>&1 &
  pids="$pids $!"
done
# pace and memory, every 3 minutes (episodes = episode lines in this job's logs)
( while sleep 180; do
    echo "PROGRESS $(date '+%m-%d %H:%M') episodes $(cat $LOGS/w*.log 2>/dev/null | grep -c '^\[') rss_max_mb $(ps -u $USER -o rss=,comm= | awk '$2 ~ /python/ {if ($1 > m) m = $1} END {print int(m / 1024)}') mem_avail_gb $(awk '/MemAvailable/ {print int($2 / 1048576)}' /proc/meminfo) load $(cut -d' ' -f1 /proc/loadavg) errors $(cat $LOGS/w*.log 2>/dev/null | grep -c -E "$ERR|SIM_SHARD_FAILED")"
  done ) &
MON=$!
wait $pids
kill $MON 2> /dev/null

rc=0
for B in "$@"; do
  n=$(ls $OUT/s$B/sim_*.h5 2> /dev/null | wc -l)
  if [ "$n" -eq $((N / SH)) ]; then
    # tells the label job watching this batch (label_v3c.py --watch) that no more shards will come
    touch $OUT/s$B/LABEL_STOP
    echo "SIM_BATCH_DONE $B $(date '+%m-%d %H:%M')"
  else
    echo "SIM_BATCH_INCOMPLETE $B shards $n of $((N / SH)) $(date '+%m-%d %H:%M')"; rc=1
  fi
done
echo "episodes $(cat $LOGS/w*.log 2>/dev/null | grep -c '^\[') errors $(cat $LOGS/w*.log 2>/dev/null | grep -c -E "$ERR|SIM_SHARD_FAILED")"
exit $rc
