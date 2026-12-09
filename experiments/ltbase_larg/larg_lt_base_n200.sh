#!/bin/bash
# LangTable base row at n=200 per task on LARG, on OUR harness (Kevin 2026-12-06: "Evals should be
# paired with seed blocks", evals on LARG). The base diffusion policy alone at k=1, temperature 1:
# the recipe of the OGBench base row (launch_sr_queue.sh kind "base": mpc.py --k 1 --temps 1.0),
# through the same mpc.py LangTable path, checkout and simulator as the teacher row
# (larg_lt_teacher_n200_L16.sh), so a seed is the same scene as in the teacher and student rows.
# No judge and no Qwen are loaded (k=1). A copy of larg_lt_teacher_n200_L16.sh without the judge.
# The m5 base row (19.0) ran on the authors' harness, where a seed is NOT the same episode.
# The policy runs on a GPU WE ALREADY HOLD (a few hundred MB per worker next to our eval worker):
# start refuses a card that carries anybody else's process.
# Usage: larg_lt_base_n200.sh start <gpu index> <N> | check <gpu index> | status | stop | worker <id>
set -u
ROOT=/scratch/cluster/krohling
C=$ROOT/swms-ltteacher
OUT=$C/experiments/ltbase_larg/n200_k1_tau1
PY=$ROOT/swm-followup/.venv/bin/python
LTPOL=$ROOT/swm-followup/swms/ckpts/lt_base_diffusion
LTSIM=$ROOT/swm-followup/language-table
RES=mpc_lt_verifier_templadder_L16_k1.json
export CUDA_DEVICE_ORDER=PCI_BUS_ID HF_HUB_CACHE=$ROOT/hf_cache HF_HUB_OFFLINE=1 PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=2
export PYTORCH_KERNEL_CACHE_PATH=$ROOT/swm-followup/torch_kernel_cache
export MPLCONFIGDIR=$ROOT/swm-followup/mpl_cache
export PYTHONPATH=$LTSIM:$C:$C/swm-next:$C/swm-next/verifier
mkdir -p $OUT
alive() { [ -f $1 ] && kill -0 "$(cat $1)" 2>/dev/null; }
survey() {      # $1 = gpu index: the card must be ours alone, the host under half its cores
  G=$1
  UUID=$(nvidia-smi --query-gpu=uuid --format=csv,noheader -i $G)
  mu=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i $G)
  l1=$(cut -d. -f1 /proc/loadavg)
  echo "survey $(hostname -s) $(date '+%m-%d %H:%M CT') gpu $G $UUID used ${mu}MiB load1 $l1 of $(nproc --all)"
  others=0
  for p in $(nvidia-smi --query-compute-apps=gpu_uuid,pid --format=csv,noheader | grep "$UUID" | cut -d, -f2); do
    u=$(ps -o user= -p $p 2>/dev/null | tr -d ' ')
    [ "$u" = krohling ] || { echo "  process $p on the card is not ours (user '${u:-unknown}')"; others=1; }
  done
  [ $others = 0 ] || { echo "ABORT gpu $G carries somebody else's process"; return 1; }
  [ "$mu" -lt 60000 ] || { echo "ABORT gpu $G has under 20 GB left"; return 1; }
  # nproc alone honors OMP_NUM_THREADS (set above) and would report 2
  [ "$l1" -lt $(( $(nproc --all) / 2 )) ] || { echo "ABORT load too high"; return 1; }
}
unit() {        # $1 task, $2 seed start, $3 episodes, $4 out dir
  CUDA_VISIBLE_DEVICES=$UUID nice -n 10 $PY swm-next/verifier/mpc.py \
    --config swm-next/configs/verifier_mpc_lt_$1.yaml --set device=cuda \
    --set render_skip=true --set diffusion_path=$LTPOL/$1.pt \
    --k 1 --temps 1.0 --scorer verifier --lookahead 16 --seeds $3 --seed-start $2 \
    --out $4 >> $4/run.log 2>&1
}
case $1 in
check)          # three episodes in the foreground into a separate folder
  survey $2 || exit 1
  U=$C/experiments/ltbase_larg/pathcheck_$(date +%m%d_%H%M)
  mkdir -p $U; cd $C || exit 1
  t0=$(date +%s)
  unit green_cube_blue_moon 6000 3 $U
  echo "RC=$? in $(( $(date +%s) - t0 )) s -> $U"
  tail -n 6 $U/run.log;;
start)
  N=$3
  for p in $OUT/worker*.pid; do alive $p && { echo "already running"; exit 1; }; done
  survey $2 || exit 1
  echo $UUID > $OUT/GPU_UUID; hostname -s > $OUT/HOST
  # nothing of ours is alive: any claim left is stale (set aside, not deleted)
  [ -d $OUT/claims ] && mv $OUT/claims $OUT/claims.stale.$(date +%s)
  { cd $C && git rev-parse HEAD && git status --porcelain -- swm swm-next | head -n 5
    git -C $LTSIM rev-parse HEAD; } > $OUT/CODE_STATE.txt
  cd $C
  for i in $(seq 1 $N); do
    nohup bash $0 worker $i >> $OUT/worker$i.log 2>&1 &
    echo $! > $OUT/worker$i.pid
    sleep 2
  done
  echo "started $N base workers (no judge)";;
worker)
  UUID=$(cat $OUT/GPU_UUID)
  cd $C || exit 1
  for S in 6000 6010 6020 6030 6040 6100 6110 6120 6130 6140 6150 6160 6170 6180 6190 6200 6210 6220 6230 6240; do
    for T in green_cube_blue_moon red_moon_green_star red_pentagon_blue_moon yellow_pentagon_red_moon yellow_star_blue_cube; do
      U=$OUT/$T/s$S
      [ -f $U/$RES ] && continue
      mkdir -p $OUT/claims
      mkdir $OUT/claims/${T}_s$S 2>/dev/null || continue
      mkdir -p $U
      date "+START %m-%d %H:%M:%S CT w$2 $T s$S"
      unit $T $S 10 $U
      echo "RC=$? w$2 $T s$S $(date '+%m-%d %H:%M:%S')"
    done
  done
  echo "WORKER_DONE w$2";;
status)
  n=0; for p in $OUT/worker*.pid; do alive $p && n=$((n+1)); done; echo "workers alive: $n"
  echo "episodes done: $(cat $OUT/*/s*/*.partial.jsonl 2>/dev/null | wc -l) of 1000; units done: $(ls $OUT/*/s*/$RES 2>/dev/null | wc -l) of 100"
  grep -h "^RC=" $OUT/worker*.log 2>/dev/null | grep -v "^RC=0" | tail -n 3
  grep -c WORKER_DONE $OUT/worker*.log 2>/dev/null | grep -c ":1" | sed "s/^/workers finished: /";;
stop)
  for p in $OUT/worker*.pid; do alive $p && { pkill -P "$(cat $p)"; kill "$(cat $p)"; }; done; echo stopped;;
esac
