#!/bin/bash
# Whole-proposal pilot, step 3 on m5 (Kevin 2026-12-06): merge + verify one
# batch of the pilot (sim shards + labels -> one file, checked by verify_v3c.py
# with a replay of its first 3 episodes).
#   -> datasets_swm/pilot_wp16/bg_v3c_wp16_k8uni_hs_s<batch>.h5
# usage: bash swm-next/verifier/merge_v3c_wp16_m5.sh [batch]
cd /Users/kevin/projects/research/semantic-world-modeling/workspace/swms-hindsight || exit 1
PY=../swms/.venv/bin/python
export PYTHONPATH=$PWD:$PWD/swm-next PYTHONUNBUFFERED=1
B=${1:-100000}
D=datasets_swm/pilot_wp16
O=$D/bg_v3c_wp16_k8uni_hs_s$B.h5
[ -e $O ] && { echo "SKIP_EXISTS s$B"; exit 0; }
nice -n 10 $PY swm-next/verifier/merge_v3c.py --sim-dir $D/sim/s$B --lab-dir $D/lab/s$B --seed-start $B --episodes 2700 --out $O > merge_wp16_s$B.log 2>&1 || { echo "MERGE_FAIL s$B"; tail -n 5 merge_wp16_s$B.log; exit 1; }
tail -n 1 merge_wp16_s$B.log
nice -n 10 $PY swm-next/verifier/verify_v3c.py $O --expect 2700 --replay 3 > verify_wp16_s$B.log 2>&1 && echo "VERIFY_PASS s$B $(tail -n 1 verify_wp16_s$B.log)" || { echo "VERIFY_FAIL s$B"; tail -n 5 verify_wp16_s$B.log; }
