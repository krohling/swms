#!/bin/bash
#SBATCH -J swm-exp8a
#SBATCH -p gh
#SBATCH -N 1
#SBATCH -n 1
#SBATCH -t 48:00:00
#SBATCH -o %x-%j.out
# Experiment 8a: exp6d's recipe on the whole-proposal no-rewind set
# (train_exp8a.yaml), 160,734 steps. About 110 h at exp6d's pace, so submit
# three times: leg 1, leg 2 with --dependency=afterany:<leg1>, leg 3 with
# --dependency=afterany:<leg2> (--resume auto; the DONE guard makes a later leg
# a no-op if an earlier one finishes). Never hold a leg.
# The job trains only on a verified set: datasets_swm/WP16_SET_VERIFIED is
# written by hand once all 118 files are on /work and each has passed
# verify_v3c.py. Submitted early on Kevin's word (Dec 7), so the legs queue
# while the last batches finish: a leg that reaches its node before the marker
# exists waits for it, polling once a minute for up to WAIT_MIN minutes
# (default 240); after that it prints WAITING_SET_NOT_VERIFIED and ends without
# training (submit again).
# wandb is offline (as for exp6d) and the key file is not read: each leg writes
# wandb/offline-run-*-exp8a-v3cwp16-6m-b96, uploaded with `wandb sync` after the leg.
# Runs from $WORK/swm-followup/swms-wp16.
set -x
W=$WORK/swm-followup/swms-wp16
V=$WORK/swm-followup/swms-lt/.venv
cd $W
# anchored: under set -x this script's own trace lines quote the pattern
if grep -q '^TRAIN_JOB_DONE' $W/swm-exp8a-*.out 2>/dev/null; then echo RESCUE_NOOP_ALREADY_DONE; exit 0; fi
export HF_HOME=$WORK/hf_cache PYTHONPATH=$W:$W/swm-next PYTHONUNBUFFERED=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export WANDB_MODE=offline WANDB_DATA_DIR=$WORK/wandb_data
set +x
n=0
while [ ! -f $W/datasets_swm/WP16_SET_VERIFIED ] && [ $n -lt ${WAIT_MIN:-240} ]; do
  [ $((n % 10)) -eq 0 ] && echo "WAITING_FOR_SET_VERIFIED minute $n $(date '+%m-%d %H:%M')"
  sleep 60; n=$((n + 1))
done
set -x
[ -f $W/datasets_swm/WP16_SET_VERIFIED ] || { echo WAITING_SET_NOT_VERIFIED; exit 0; }
for s in 60000 62700 100000 102700 105400 108100 110800 113500 120000 122700 \
         125400 128100 130800 133500 136200 138900 141600 144300 147000 149700 \
         152400 155100 157800 160500 163200 165900 168600 171300 174000 176700 \
         179400 182100 200000 202700 205400 208100 210800 213500 216200 218900 \
         221600 224300 227000 229700 232400 235100 237800 240500 243200 245900 \
         248600 251300 254000 256700 259400 262100 264800 267500 270200 272900 \
         275600 278300 281000 283700 286400 289100 291800 294500 297200 299900 \
         302600 305300 308000 310700 313400 316100 318800 321500 324200 326900 \
         329600 332300 335000 337700 340400 343100 345800 348500 351200 353900 \
         356600 359300 362000 364700 367400 370100 372800 375500 378200 380900 \
         383600 386300 389000 391700 394400 397100 399800 402500 405200 407900 \
         410600 413300 416000 418700 421400 424100 426800 429500; do
  [ -f $W/datasets_swm/bg_v3c_wp16_k8uni_hs_s$s.h5 ] || { echo INIT_MISSING_WP16_H5_s$s; exit 1; }
done
[ -f $W/ckpts/ogbench_base_diffusion/blue_cube_green_cube.pt ] || { echo INIT_MISSING_DIFFUSION_CKPT; exit 1; }
[ -f $W/outputs_swm_lora/exp4b_warmup_v3b/ckpt_step5250/projector.pt ] || { echo INIT_MISSING_PROJECTOR; exit 1; }
[ -f $W/swm-next/swm_lora/splits/exp8a_split.json ] || { echo INIT_MISSING_FIXED_VAL_SPLIT; exit 1; }
$V/bin/python swm-next/swm_lora/train_exp1.py --config swm-next/swm_lora/train_exp8a.yaml --resume auto || { echo TRAIN_JOB_FAILED; exit 1; }
echo TRAIN_JOB_DONE
