#!/bin/bash
#SBATCH -J swm-exp7a
#SBATCH -p gh
#SBATCH -N 1
#SBATCH -n 1
#SBATCH -t 48:00:00
#SBATCH -o %x-%j.out
# Experiment 7a: exp6a's recipe on the no-rewind v3c set (train_exp7a.yaml),
# 80,367 steps. About 56 h at exp6a's pace, so submit twice: leg 1, then leg 2
# with --dependency=afterany:<leg1> (--resume auto; the DONE guard makes leg 2
# a no-op if leg 1 finishes). Never hold either leg.
# wandb is offline (as for exp6d) and the key file is not read: each leg writes
# wandb/offline-run-*-exp7a-v3c4x-b96, uploaded with `wandb sync` after the leg.
# Runs from $WORK/swm-followup/swms-hindsight.
set -x
W=$WORK/swm-followup/swms-hindsight
V=$WORK/swm-followup/swms-lt/.venv
cd $W
# anchored: under set -x this script's own trace lines quote the pattern
if grep -q '^TRAIN_JOB_DONE' $W/swm-exp7a-*.out 2>/dev/null; then echo RESCUE_NOOP_ALREADY_DONE; exit 0; fi
export HF_HOME=$WORK/hf_cache PYTHONPATH=$W:$W/swm-next PYTHONUNBUFFERED=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export WANDB_MODE=offline WANDB_DATA_DIR=$WORK/wandb_data
for s in 60000 62700 100000 102700 105400 108100 110800 113500; do
  [ -f $W/datasets_swm/bg_v3c_k8uni_hs_s$s.h5 ] || { echo INIT_MISSING_V3C_H5_s$s; exit 1; }
done
[ -f $W/ckpts/ogbench_base_diffusion/blue_cube_green_cube.pt ] || { echo INIT_MISSING_DIFFUSION_CKPT; exit 1; }
[ -f $W/outputs_swm_lora/exp4b_warmup_v3b/ckpt_step5250/projector.pt ] || { echo INIT_MISSING_PROJECTOR; exit 1; }
[ -f $W/swm-next/swm_lora/splits/exp7a_split.json ] || { echo INIT_MISSING_FIXED_VAL_SPLIT; exit 1; }
$V/bin/python swm-next/swm_lora/train_exp1.py --config swm-next/swm_lora/train_exp7a.yaml --resume auto || { echo TRAIN_JOB_FAILED; exit 1; }
echo TRAIN_JOB_DONE
