#!/bin/bash
#SBATCH -J swm-exp8b
#SBATCH -p gh
#SBATCH -N 1
#SBATCH -n 1
#SBATCH -t 48:00:00
#SBATCH -o %x-%j.out
# Experiment 8b: exp8a's recipe on 29 of the whole-proposal batches
# (train_exp8b.yaml), 80,367 steps. About 55 h at exp6d's pace, so submit
# twice: leg 1, then leg 2 with --dependency=afterany:<leg1> (--resume auto; the
# DONE guard makes leg 2 a no-op if leg 1 finishes). Never hold a leg.
# Its 29 files were verified (verify_v3c.py) and on /work before submission, so
# there is no wait for the WP16_SET_VERIFIED marker as in train_exp8a.sbatch.
# wandb is offline (as for exp6d) and the key file is not read: each leg writes
# wandb/offline-run-*-exp8b-v3cwp16-1p5m-b96, uploaded with `wandb sync` after the leg.
# Runs from $WORK/swm-followup/swms-wp16.
set -x
W=$WORK/swm-followup/swms-wp16
V=$WORK/swm-followup/swms-lt/.venv
cd $W
# anchored: under set -x this script's own trace lines quote the pattern
if grep -q '^TRAIN_JOB_DONE' $W/swm-exp8b-*.out 2>/dev/null; then echo RESCUE_NOOP_ALREADY_DONE; exit 0; fi
export HF_HOME=$WORK/hf_cache PYTHONPATH=$W:$W/swm-next PYTHONUNBUFFERED=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export WANDB_MODE=offline WANDB_DATA_DIR=$WORK/wandb_data
for s in 60000 62700 100000 102700 105400 108100 110800 113500 200000 202700 \
         205400 208100 210800 213500 216200 218900 221600 224300 227000 229700 \
         232400 235100 237800 240500 243200 245900 248600 251300 254000; do
  [ -f $W/datasets_swm/bg_v3c_wp16_k8uni_hs_s$s.h5 ] || { echo INIT_MISSING_WP16_H5_s$s; exit 1; }
done
[ -f $W/ckpts/ogbench_base_diffusion/blue_cube_green_cube.pt ] || { echo INIT_MISSING_DIFFUSION_CKPT; exit 1; }
[ -f $W/outputs_swm_lora/exp4b_warmup_v3b/ckpt_step5250/projector.pt ] || { echo INIT_MISSING_PROJECTOR; exit 1; }
[ -f $W/swm-next/swm_lora/splits/exp8a_split.json ] || { echo INIT_MISSING_FIXED_VAL_SPLIT; exit 1; }
$V/bin/python swm-next/swm_lora/train_exp1.py --config swm-next/swm_lora/train_exp8b.yaml --resume auto || { echo TRAIN_JOB_FAILED; exit 1; }
echo TRAIN_JOB_DONE
