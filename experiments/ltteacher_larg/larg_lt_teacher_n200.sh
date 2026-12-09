#!/bin/bash
# LangTable teacher row at n=200 on a LARG A100 (Kevin 2026-11-24): one Qwen judge
# server on the GPU, bound to 127.0.0.1, shared by N planner workers (the m5
# layout; the planner side is simulator-bound, the judge is the GPU work).
# Usage: larg_lt_teacher_n200.sh start <gpu index> <N> | status | stop | worker <id>
# Kevin's word for mckennie GPU 2: take it if machine load passes; the
# leave-one-GPU-free rule is waived for this placement only.
set -u
ROOT=/scratch/cluster/krohling
C=$ROOT/swms-ltteacher
OUT=$C/experiments/ltteacher_larg/n200_k8_L48
PY=$ROOT/swm-followup/.venv/bin/python
LTPOL=$ROOT/swm-followup/swms/ckpts/lt_base_diffusion
LTSIM=$ROOT/swm-followup/language-table
PORT=8901
TEMPS=0.0,0.2857,0.5714,0.8571,1.1429,1.4286,1.7143,2.0
export CUDA_DEVICE_ORDER=PCI_BUS_ID HF_HUB_CACHE=$ROOT/hf_cache HF_HUB_OFFLINE=1 PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=2
export PYTORCH_KERNEL_CACHE_PATH=$ROOT/swm-followup/torch_kernel_cache
export MPLCONFIGDIR=$ROOT/swm-followup/mpl_cache
export PYTHONPATH=$LTSIM:$C:$C/swm-next:$C/swm-next/verifier
mkdir -p $OUT
alive() { [ -f $1 ] && kill -0 "$(cat $1)" 2>/dev/null; }
case $1 in
start)
  G=$2; N=$3
  for p in $OUT/worker*.pid $OUT/judge.pid; do alive $p && { echo "already running"; exit 1; }; done
  # acquisition: the GPU free on a fresh survey, load under half the cores; ONE launch
  mu=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i $G)
  ut=$(nvidia-smi --query-gpu=utilization.gpu --format=csv,noheader,nounits -i $G)
  UUID=$(nvidia-smi --query-gpu=uuid --format=csv,noheader -i $G)
  l1=$(cut -d. -f1 /proc/loadavg)
  echo "survey $(hostname -s) $(date '+%m-%d %H:%M CT') gpu $G $UUID used ${mu}MiB util ${ut}% load1 $l1 of $(nproc)"
  [ "$mu" -lt 1024 ] && [ "$ut" -lt 5 ] || { echo "ABORT gpu $G is in use"; exit 1; }
  # nproc alone honors OMP_NUM_THREADS (set above) and would report 2
  [ "$l1" -lt $(( $(nproc --all) / 2 )) ] || { echo "ABORT load too high"; exit 1; }
  ss -ltn | grep -q ":$PORT " && { echo "ABORT port $PORT taken"; exit 1; }
  echo $UUID > $OUT/GPU_UUID; hostname -s > $OUT/HOST
  rm -rf $OUT/claims            # nothing of ours is alive: any claim left is stale
  { cd $C && git rev-parse HEAD && git status --porcelain -- swm swm-next | head -n 5
    git -C $LTSIM rev-parse HEAD; } > $OUT/CODE_STATE.txt
  cd $C
  CUDA_VISIBLE_DEVICES=$UUID nohup nice -n 10 $PY swm-next/verifier/judge_server.py \
    --model Qwen/Qwen3-VL-8B-Instruct --device cuda --host 127.0.0.1 --port $PORT \
    >> $OUT/judge_server.log 2>&1 &
  echo $! > $OUT/judge.pid
  for i in $(seq 1 150); do grep -q "serving on" $OUT/judge_server.log && break; sleep 2; done
  grep -q "serving on" $OUT/judge_server.log || { echo "judge did not come up"; tail -n 3 $OUT/judge_server.log; exit 1; }
  for i in $(seq 1 $N); do
    nohup bash $0 worker $i >> $OUT/worker$i.log 2>&1 &
    echo $! > $OUT/worker$i.pid
    sleep 3
  done
  echo "started judge + $N workers";;
worker)
  UUID=$(cat $OUT/GPU_UUID)
  cd $C || exit 1
  for S in 6000 6010 6020 6030 6040 6100 6110 6120 6130 6140 6150 6160 6170 6180 6190 6200 6210 6220 6230 6240; do
    for T in green_cube_blue_moon red_moon_green_star red_pentagon_blue_moon yellow_pentagon_red_moon yellow_star_blue_cube; do
      U=$OUT/$T/s$S
      [ -f $U/mpc_lt_verifier_templadder_L48_k8.json ] && continue
      mkdir -p $OUT/claims
      mkdir $OUT/claims/${T}_s$S 2>/dev/null || continue
      mkdir -p $U
      date "+START %m-%d %H:%M:%S CT w$2 $T s$S"
      CUDA_VISIBLE_DEVICES=$UUID nice -n 10 $PY swm-next/verifier/mpc.py \
        --config swm-next/configs/verifier_mpc_lt_$T.yaml --set device=cuda \
        --set judge_url=http://127.0.0.1:$PORT --set render_skip=true \
        --set diffusion_path=$LTPOL/$T.pt \
        --temps $TEMPS --scorer verifier --lookahead 48 --seeds 10 --seed-start $S \
        --out $U >> $U/run.log 2>&1
      echo "RC=$? w$2 $T s$S $(date '+%m-%d %H:%M:%S')"
    done
  done
  echo "WORKER_DONE w$2";;
status)
  alive $OUT/judge.pid && echo "judge alive" || echo "judge DEAD"
  n=0; for p in $OUT/worker*.pid; do alive $p && n=$((n+1)); done; echo "workers alive: $n"
  echo "episodes done: $(cat $OUT/*/s*/*.partial.jsonl 2>/dev/null | wc -l) of 1000; units done: $(ls $OUT/*/s*/mpc_lt_verifier_templadder_L48_k8.json 2>/dev/null | wc -l) of 100"
  grep -h "^RC=" $OUT/worker*.log 2>/dev/null | grep -v "^RC=0" | tail -n 3
  grep -c WORKER_DONE $OUT/worker*.log 2>/dev/null | grep -c ":1" | sed "s/^/workers finished: /";;
stop)
  for p in $OUT/worker*.pid; do alive $p && { pkill -P "$(cat $p)"; kill "$(cat $p)"; }; done
  alive $OUT/judge.pid && kill "$(cat $OUT/judge.pid)"; echo stopped;;
esac
