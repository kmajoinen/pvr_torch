#!/bin/bash
#SBATCH --job-name=ft_pilot_lr
#SBATCH --account=project_2019621
#SBATCH --partition=gpumedium
#SBATCH --gres=gpu:gh200:1
#SBATCH --ntasks-per-node=1
#SBATCH --mem=128G
#SBATCH --time=05:00:00
#SBATCH --cpus-per-task=24
#SBATCH --signal=USR1@600
#SBATCH --error=./outs/ft_pilot_lr_%A/%a/e.err
#SBATCH --output=./outs/ft_pilot_lr_%A/%a/o.out
#SBATCH --array=0-11

[ -f pretrain.py ] || { echo "submit from the repo root"; exit 1; }

module load python-pytorch
source "${PROJAPPL_DIR:-/projappl/project_2019621/pvr/pvr_torch}/pvr_env/bin/activate"
export WRKDIR="${SCRATCH_DIR:-/scratch/project_2019621/pvr}"

export MUJOCO_GL=egl
export PYOPENGL_PLATFORM=egl
export OMP_NUM_THREADS=8

VIP=$(ls -v "$WRKDIR"/pretrain_runs/vip_ssv2_resnet50_s1/encoder_step*.pt | tail -1)
MVP=$(ls -v "$WRKDIR"/pretrain_runs/mvp_ssv2_vits16_epochs_s1/encoder_step*.pt | tail -1)
echo "checkpoints: VIP=$VIP MVP=$MVP"

MODELS=(
  "embedding=custom_checkpoint embedding.arch=resnet50 embedding.checkpoint=$VIP embedding.head=fc embedding.head_dim=1024 embedding.name=vip50_ours"
  "embedding=custom_checkpoint embedding.arch=vit_s16 embedding.checkpoint=$MVP embedding.name=mvp_vits16_ours"
)
NAMES=(vip50_ours mvp_ours)

SCRIPTS=(train_xqc.py train_discrete.py)
ENVS=(dm_control_pixels vizdoom_pixels)
TASKS=(cheetah_run vizdoom_my_way_home)
BASE_LR=(3e-4 1e-4)
TASK_ARGS=(
  "++embedding.frame_stack=3 algo.action_repeat=4 algo.total_timesteps=200000 algo.buffer_size=200000"
  "algo.total_timesteps=1500000 algo.buffer_size=500000 algo.n_episodes_test=10"
)
FACTORS=(1 0.1 0.01)

I=$SLURM_ARRAY_TASK_ID
E=$((I / 6))
T=$(((I / 3) % 2))
F=$((I % 3))
LR=$(awk -v b=${BASE_LR[$T]} -v f=${FACTORS[$F]} 'BEGIN {printf "%g", b * f}')

SEED=${SEED:-1}
RUN_ROOT=${RUN_ROOT:-outputs/ft_pilot}
PROJECT=${PROJECT:-pvr-ft-pilot}
RUN=${TASKS[$T]}_${NAMES[$E]}_ft_lrx${FACTORS[$F]}_s${SEED}
DIR="$RUN_ROOT/${TASKS[$T]}/$RUN"
echo "run $RUN: encoder.lr=$LR dir=$DIR"

srun python3 ${SCRIPTS[$T]} \
        env=${ENVS[$T]} \
        ${MODELS[$E]} \
        ${TASK_ARGS[$T]} \
        encoder.grads=critic \
        encoder.trainable=all \
        encoder.lr=$LR \
        algo.buffer_compression=zstd \
        save.enabled=false \
        seed=$SEED \
        wandb.enabled=true \
        wandb.project=$PROJECT \
        wandb.run_name=$RUN \
        hydra.run.dir="$DIR" \
        "$@"

echo "run state: $(python3 -m src.rl.resume state "$DIR")"
