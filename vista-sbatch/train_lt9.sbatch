#!/bin/bash
#SBATCH -J swm-lt9
#SBATCH -p gh
#SBATCH -N 1
#SBATCH -n 1
#SBATCH -t 48:00:00
#SBATCH -o %x-%j.out
# LangTable run lt9: lt5's recipe (96 examples/step x 160,734 steps) on all 147
# batches (0-146) of the WHOLE-PROPOSAL LangTable set (train_lt9.yaml): 7,349
# units (b2_yellow_star_blue_cube_c0 parked as in the other sets), 396,846
# episodes, about 6.0M examples; batches 0-19 share their episode seeds with
# the rewind and no-rewind sets. The units live on Vista scratch, reached
# through the link datasets_swm/lt_v1/lt_v1_wp -> $SCRATCH/swm-ltwp; a unit
# file exists there only after VERIFY_PASS (mv_lt_wp_gg.sbatch).
# About 216 h at the LangTable pace (745 steps/h), so submit five legs as a
# chain: leg 1, then each next leg with --dependency=afterany:<previous leg>
# (--resume auto; the DONE guard makes a leg a no-op once an earlier one has
# finished). Never hold a leg.
# wandb is offline for every leg (as for lt5: no checkpoint artifacts) and
# the key file is not read: each leg writes wandb/offline-run-*-<run_name>,
# to be uploaded in start order with `wandb sync` after each leg.
# Runs from $WORK/swm-followup/swms-lttrain.
set -x
W=$WORK/swm-followup/swms-lttrain
V=$WORK/swm-followup/swms-lt/.venv
cd $W
# anchored: under set -x this script's own trace lines quote the pattern
if grep -q '^TRAIN_JOB_DONE' $W/swm-lt9-*.out 2>/dev/null; then echo RESCUE_NOOP_ALREADY_DONE; exit 0; fi
export HF_HOME=$WORK/hf_cache PYTHONPATH=$W:$W/swm-next PYTHONUNBUFFERED=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export WANDB_MODE=offline WANDB_DATA_DIR=$WORK/wandb_data
U=$W/datasets_swm/lt_v1/lt_v1_wp/units
n0=$(ls $U/b[0-9]_*_c[0-9].h5 $U/b[1-9][0-9]_*_c[0-9].h5 $U/b1[0-3][0-9]_*_c[0-9].h5 $U/b14[0-6]_*_c[0-9].h5 2>/dev/null | wc -l)
[ "$n0" -eq 7349 ] || { echo INIT_MISSING_LT_WP_B0TO146_UNITS_have_$n0; exit 1; }
P=$(grep -E '^init_projector:' swm-next/swm_lora/train_lt9.yaml | awk '{print $2}')
[ -n "$P" ] && [ -f $W/$P/projector.pt ] || { echo INIT_MISSING_PROJECTOR; exit 1; }
[ -f $W/swm-next/swm_lora/splits/lt_v1_b0_split.json ] || { echo INIT_MISSING_FIXED_VAL_SPLIT; exit 1; }
$V/bin/python swm-next/swm_lora/train_exp1.py --config swm-next/swm_lora/train_lt9.yaml --resume auto || { echo TRAIN_JOB_FAILED; exit 1; }
echo TRAIN_JOB_DONE
