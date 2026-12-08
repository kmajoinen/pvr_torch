#!/bin/bash
#SBATCH --job-name=comp_ft_dmc
#SBATCH --mem=64G
#SBATCH --gpus=1
#SBATCH --partition=gpu-h200-71g-ia-ellis,gpu-h200-141g-ellis,gpu-h100-80g,gpu-a100-80g
#SBATCH --time=72:00:00
#SBATCH --cpus-per-task=8
#SBATCH --error=./outs/comp_ft_dmc_%A/%a/e.err
#SBATCH --output=./outs/comp_ft_dmc_%A/%a/o.out
#SBATCH --array=0-11

[ -f pretrain.py ] || { echo "submit from the repo root"; exit 1; }

module load mamba
source activate pvr_env/

export MUJOCO_GL=egl

VIP=$(ls -v "$WRKDIR"/pretrain_runs/vip_ssv2_resnet50_s1/encoder_step*.pt | tail -1)
R3M="$WRKDIR/pretrain_runs/r3m_ssv2_resnet50_s1/encoder_step1000000.pt"
echo "checkpoints: VIP=$VIP R3M=$R3M"

ENVS=(dm_control_pixels dmc_walker)
ENV_NAMES=(cheetah_run walker_walk)
ACTION_REPEATS=(4 2)

MODELS=(
  "embedding=custom_checkpoint embedding.arch=resnet50 embedding.checkpoint=$VIP embedding.head=fc embedding.head_dim=1024 embedding.name=vip50_ours"
  "embedding=custom_checkpoint embedding.arch=resnet50 embedding.checkpoint=$R3M embedding.name=r3m50_ours"
)
NAMES=(vip50_ours r3m50_ours)
TRAINABLE=(
  "[layer4.1,layer4.2,head]"
  "[layer4.1,layer4.2]"
)

AUG="augmentation=random_shift augmentation.stage=both"
NEG_WINDOW=${NEG_WINDOW:-2}
ALPHA=${ALPHA:-1.0}
TWO_STREAM=("" "++embedding.two_stream=true" "++embedding.two_stream=true")
AUX=(
  "{name:moco,weight:1.0,queue_size:4096,neg_window:$NEG_WINDOW}"
  "{name:poe_moco,weight:1.0,queue_size:4096,neg_window:$NEG_WINDOW,alpha:0.0}"
  "{name:poe_moco,weight:1.0,queue_size:4096,neg_window:$NEG_WINDOW,alpha:$ALPHA}"
)
ARM_NAMES=(arm2_moco arm3_2s_a0 arm4_2s_a$ALPHA)

A=$((SLURM_ARRAY_TASK_ID % 3))
M=$((SLURM_ARRAY_TASK_ID / 3 % 2))
E=$((SLURM_ARRAY_TASK_ID / 6))

SEED=${SEED:-1}
RUN=${ENV_NAMES[$E]}_${NAMES[$M]}_${ARM_NAMES[$A]}_xqc_s${SEED}

srun python3 train_xqc.py \
        env=${ENVS[$E]} \
        ${MODELS[$M]} \
        ++embedding.frame_stack=3 \
        encoder.grads=critic \
        "encoder.trainable=${TRAINABLE[$M]}" \
        encoder.aux_lr=1e-3 \
        $AUG \
        ${TWO_STREAM[$A]} \
        "encoder.aux=[${AUX[$A]}]" \
        algo.action_repeat=${ACTION_REPEATS[$E]} \
        algo.total_timesteps=200000 \
        algo.buffer_size=200000 \
        algo.buffer_compression=zstd \
        save.enabled=true \
        seed=$SEED \
        wandb.enabled=true \
        wandb.project=pvr-benchmark \
        wandb.run_name=$RUN \
        hydra.run.dir="outputs/comp_ft/${ENV_NAMES[$E]}/${RUN}_${SLURM_ARRAY_JOB_ID}" \
        "$@"
