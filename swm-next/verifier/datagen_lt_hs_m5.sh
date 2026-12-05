#!/bin/bash
# LangTable hindsight (no-rewind) generation on m5: the simulation half, many
# processes and no judge, then merge + verify once the labels are back.
# Same unit names and seeds as the rewind sets (datagen_lt_larg.sh):
#   unit b<b>_<task>_c<c> = 54 episodes from 200000 + b*2700 + t*540 + c*54
#
#   datagen_lt_hs_m5.sh <set> plan batch <b> | plan unit <name> <task> <seed> <n>
#   datagen_lt_hs_m5.sh <set> start <N> | add <N>     N simulation workers
#   datagen_lt_hs_m5.sh <set> finish                  merge + verify labelled units
#   datagen_lt_hs_m5.sh <set> status | stopworkers
#
# Output: <harness>/../swms/datasets_swm/lt_v1/_hs/<set>/
#   sim/<unit>.sim.h5   (datagen_lt_hs_sim.py; sent to the labeller)
#   lab/<unit>.lab.h5   (label_lt_hs.py; brought back by the relay)
#   units/<unit>.h5 + <unit>.verify.txt   (merge_lt_hs.py + verify_lt_hs.py)
# Env: LT_PY (python of m5_lt_env_build.sh), LT_POLICY_DEVICE (cpu), SKIP_UNITS,
#      REWIND_UNITS (dir of the rewind units of the same names, for --rewind).
# On another host (LARG, 2026-12-05): LT_SIM, LT_POL and LT_HS_ROOT replace the
#      m5 simulator, policy and output paths; LT_MIN_FREE_GB makes a worker wait
#      before a new unit while the output filesystem has less free than that.
set -u
C=$(cd "$(dirname "$0")/../.." && pwd)
W=$(dirname "$C")
SELF=$C/swm-next/verifier/datagen_lt_hs_m5.sh
PY=${LT_PY:-$W/lt-venv-m5/venv/bin/python}
LTSIM=${LT_SIM:-$W/language-table}
LTPOL=${LT_POL:-$W/swms/ckpts/lt_base_diffusion}
DEV=${LT_POLICY_DEVICE:-cpu}
# parked in the rewind set (restore check); left out so the sets match
SKIP_UNITS=${SKIP_UNITS:-b2_yellow_star_blue_cube_c0}
TASKS=(green_cube_blue_moon red_moon_green_star red_pentagon_blue_moon
       yellow_pentagon_red_moon yellow_star_blue_cube)
export TF_USE_LEGACY_KERAS=1 PYTORCH_ENABLE_MPS_FALLBACK=0 PYTHONUNBUFFERED=1
export HF_HUB_OFFLINE=1 OMP_NUM_THREADS=${OMP_NUM_THREADS:-2} PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH=$LTSIM:$C:$C/swm-next:$C/swm-next/verifier
SET=${1:?set}; CMD=${2:?command}
OUT=${LT_HS_ROOT:-$W/swms/datasets_swm/lt_v1/_hs}/$SET
mkdir -p "$OUT/sim" "$OUT/lab" "$OUT/units" "$OUT/logs" "$OUT/pids"
alive() { [ -f "$1" ] && kill -0 "$(cat "$1")" 2>/dev/null; }
n_alive() { local n=0 p; for p in "$OUT"/pids/worker*.pid; do alive "$p" && n=$((n+1)); done; echo $n; }
start_workers() {
  local n=$1 i last
  last=$(ls "$OUT/pids" 2>/dev/null | sed -n 's/^worker\([0-9]*\)\.pid$/\1/p' | sort -n | tail -n 1)
  for i in $(seq $(( ${last:-0} + 1 )) $(( ${last:-0} + n ))); do
    nohup bash "$SELF" "$SET" worker "$i" >> "$OUT/logs/worker$i.log" 2>&1 < /dev/null &
    echo $! > "$OUT/pids/worker$i.pid"
    sleep 1
  done
}
case $CMD in
plan)
  touch "$OUT/units.txt"
  add() {
    case " $SKIP_UNITS " in *" $1 "*) echo "skipped (SKIP_UNITS): $1"; return;; esac
    grep -q "^$1 " "$OUT/units.txt" || echo "$1 $2 $3 $4" >> "$OUT/units.txt"
  }
  if [ "${3:-}" = batch ]; then
    b=${4:?batch number}
    for c in 0 1 2 3 4 5 6 7 8 9; do for t in 0 1 2 3 4; do
      add b${b}_${TASKS[$t]}_c$c ${TASKS[$t]} $((200000 + b*2700 + t*540 + c*54)) 54
    done; done
  elif [ "${3:-}" = unit ]; then
    add "${4:?name}" "${5:?task}" "${6:?seed}" "${7:?episodes}"
  else echo "plan batch <b> | plan unit <name> <task> <seed> <n>"; exit 1; fi
  echo "units planned: $(wc -l < "$OUT/units.txt" | tr -d ' ')";;
start)
  N=${3:?workers}
  [ -s "$OUT/units.txt" ] || { echo "no units planned"; exit 1; }
  [ "$(n_alive)" = 0 ] || { echo "already running"; exit 1; }
  [ -x "$PY" ] || { echo "ABORT no python at $PY"; exit 1; }
  rm -rf "$OUT/claims"          # nothing of ours is alive: any claim left is stale
  rm -f "$OUT"/pids/worker*.pid
  { cd "$C" && git rev-parse HEAD && git status --porcelain -- swm swm-next | head -n 5
    git -C "$LTSIM" rev-parse HEAD; } > "$OUT/CODE_STATE.txt"
  hostname -s > "$OUT/HOST"
  start_workers "$N"
  echo "started $N simulation workers on $(hostname -s) (policy on $DEV)";;
add)
  start_workers "${3:?workers}"
  echo "added $3 workers: $(n_alive) alive";;
worker)
  WID=${3:?id}
  CODE=$(tr '\n' ' ' < "$OUT/CODE_STATE.txt")
  cd "$C" || exit 1
  mkdir -p "$OUT/claims"
  while [ ! -f "$OUT/STOP" ]; do
    while [ -n "${LT_MIN_FREE_GB:-}" ] && [ ! -f "$OUT/STOP" ]; do
      free=$(df -BG --output=avail "$OUT" | tail -n 1 | tr -dc 0-9)
      [ "${free:-0}" -ge "$LT_MIN_FREE_GB" ] && break
      sleep 120
    done
    [ -f "$OUT/STOP" ] && break
    NAME=""
    while read -r n t s e; do
      [ -f "$OUT/sim/$n.sim.h5" ] || [ -f "$OUT/units/$n.h5" ] && continue
      mkdir "$OUT/claims/$n" 2>/dev/null || continue
      NAME=$n; T=$t; S=$s; E=$e; break
    done < "$OUT/units.txt"
    [ -n "$NAME" ] || break
    date "+START %m-%d %H:%M:%S PT w$WID $NAME"
    nice -n 10 "$PY" swm-next/verifier/datagen_lt_hs_sim.py \
      --config swm-next/configs/verifier_mpc_lt_$T.yaml --set device=$DEV \
      --set diffusion_path=$LTPOL/$T.pt --episodes $E --seed-start $S \
      --code-state "$CODE" --out "$OUT/sim/$NAME.sim.h5" \
      >> "$OUT/logs/$NAME.log" 2>&1 < /dev/null
    rc=$?
    echo "RC=$rc w$WID $NAME $(date '+%m-%d %H:%M:%S')"
    # a finished unit keeps its claim; so does a failed one, so that no
    # worker picks it up again by itself
  done
  echo "WORKER_DONE w$WID";;
finish)
  cd "$C" || exit 1
  n_ok=0; n_bad=0
  while read -r n t s e; do
    [ -f "$OUT/units/$n.h5" ] && continue
    [ -f "$OUT/sim/$n.sim.h5" ] && [ -f "$OUT/lab/$n.lab.h5" ] || continue
    P=$OUT/units/$n.part.h5
    rm -f "$P"
    RW=""; [ -n "${REWIND_UNITS:-}" ] && [ -f "$REWIND_UNITS/$n.h5" ] && RW="--rewind $REWIND_UNITS/$n.h5"
    nice -n 10 "$PY" swm-next/verifier/merge_lt_hs.py --sim "$OUT/sim/$n.sim.h5" \
        --lab "$OUT/lab/$n.lab.h5" --out "$P" >> "$OUT/logs/$n.log" 2>&1 < /dev/null \
      && nice -n 10 "$PY" swm-next/verifier/verify_lt_hs.py "$P" --task $t \
        --seed-start $s --episodes $e --replay 2 $RW \
        > "$OUT/units/$n.verify.txt" 2>> "$OUT/logs/$n.log" < /dev/null \
      && mv "$P" "$OUT/units/$n.h5" && n_ok=$((n_ok+1)) \
      || { n_bad=$((n_bad+1)); echo "FINISH_FAILED $n"; }
  done < "$OUT/units.txt"
  echo "finish: $n_ok units merged and verified, $n_bad failed";;
status)
  date "+%m-%d %H:%M:%S PT"
  tot=$(wc -l < "$OUT/units.txt" 2>/dev/null | tr -d ' '); tot=${tot:-0}
  echo "workers alive: $(n_alive)"
  echo "units: $tot planned, $(ls "$OUT/sim" | grep -c '\.sim\.h5$') simulated ($(ls "$OUT/sim" | grep -c '\.part$') in progress), $(ls "$OUT/lab" | grep -c '\.lab\.h5$') labelled, $(ls "$OUT/units" | grep -v part | grep -c '\.h5$') merged and verified"
  cat "$OUT"/logs/b[0-9]*.log "$OUT"/logs/smoke*.log 2>/dev/null | tr '\r' '\n' | grep -a -E '^\[[0-9]+/[0-9]+\] seed' \
    | awk '{n++; if ($0 ~ /: success/) w++; split($0, a, " @ "); split(a[2], b, " "); c += b[1]}
           END {printf "episodes simulated: %d, success %.1f%%, cycles %d (%.1f per episode)\n", n, n ? 100*w/n : 0, c, n ? c/n : 0}'
  grep -a -h "^RC=" "$OUT"/logs/worker*.log 2>/dev/null | grep -v "^RC=0" | tail -n 3
  grep -a -l -E "Traceback" "$OUT"/logs/*.log 2>/dev/null | head -n 3 | sed 's/^/error in: /'
  echo "verify pass: $(cat "$OUT"/units/*.verify.txt 2>/dev/null | grep -a -c '^VERIFY_PASS'), fail: $(cat "$OUT"/units/*.verify.txt 2>/dev/null | grep -a -c '^VERIFY_FAIL')"
  echo "workers finished: $(cat "$OUT"/logs/worker*.log 2>/dev/null | grep -a -c WORKER_DONE)"
  du -sh "$OUT/sim" | awk '{print "sim shards on disk: " $1}'
  uptime | sed 's/.*load/load/';;
stopworkers)
  touch "$OUT/STOP"
  for p in "$OUT"/pids/worker*.pid; do alive "$p" && { pkill -P "$(cat "$p")"; kill "$(cat "$p")"; }; done
  sleep 2
  [ "$(n_alive)" = 0 ] && rm -rf "$OUT/claims"
  rm -f "$OUT/STOP"; echo "workers stopped ($(n_alive) alive)";;
*) echo "unknown command $CMD"; exit 1;;
esac
