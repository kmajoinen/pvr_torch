#!/bin/bash
#SBATCH --job-name=test_resume
#SBATCH --mem=64G
#SBATCH --gpus=1
#SBATCH --partition=gpu-h200-71g-ia-ellis,gpu-h200-141g-ellis,gpu-h100-80g,gpu-a100-80g
#SBATCH --time=24:00:00
#SBATCH --cpus-per-task=8
#SBATCH --signal=USR1@600
#SBATCH --error=./outs/test_resume_%A/%a/e.err
#SBATCH --output=./outs/test_resume_%A/%a/o.out
#SBATCH --array=0-2

[ -f pretrain.py ] || { echo "submit from the repo root"; exit 1; }

module load mamba
source activate pvr_env/

export MUJOCO_GL=egl

R3M="$WRKDIR/pretrain_runs/r3m_ssv2_resnet50_s1/encoder_step1000000.pt"

NAMES=(frozen_saved ft2_replay frozen_replay frozen_preempt)
VARIANTS=(
  "algo.buffer_size=500000 resume.chunk=50000"
  "algo.buffer_size=200000 algo.buffer_compression=zstd encoder.grads=critic encoder.trainable=[layer4.1,layer4.2] resume.chunk=50000"
  "algo.buffer_size=500000 resume.chunk=50000 resume.buffer=replay"
  "algo.buffer_size=500000"
)
I=$SLURM_ARRAY_TASK_ID
SEED=${SEED:-1}

srun python3 train_xqc.py \
        env=dm_control_pixels \
        embedding=custom_checkpoint embedding.arch=resnet50 embedding.checkpoint=$R3M embedding.name=r3m50_ours \
        ++embedding.frame_stack=3 \
        algo.action_repeat=4 \
        algo.total_timesteps=150000 \
        ${VARIANTS[$I]} \
        gate.at=100000 gate.threshold=200 gate.window=2 gate.action=stop \
        save.enabled=false \
        seed=$SEED \
        wandb.enabled=true \
        wandb.project=pvr-resume-test \
        wandb.run_name=cheetah_r3m50_ours_${NAMES[$I]}_s${SEED} \
        hydra.run.dir="outputs/resume_test/cheetah_r3m50_ours_${NAMES[$I]}_s${SEED}" \
        "$@"
