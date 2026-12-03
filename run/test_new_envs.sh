#!/bin/bash
#SBATCH --job-name=test_new_envs
#SBATCH --mem=64G
#SBATCH --gpus=1
#SBATCH --partition=gpu-h200-71g-ia-ellis,gpu-h200-141g-ellis,gpu-h100-80g,gpu-a100-80g
#SBATCH --time=24:00:00
#SBATCH --cpus-per-task=8
#SBATCH --signal=USR1@600
#SBATCH --error=./outs/test_new_envs_%A/%a/e.err
#SBATCH --output=./outs/test_new_envs_%A/%a/o.out
#SBATCH --array=0-6

[ -f pretrain.py ] || { echo "submit from the repo root"; exit 1; }

module load mamba
source activate pvr_env/

export MUJOCO_GL=egl
export PYOPENGL_PLATFORM=egl
export PYTHONUNBUFFERED=1

R3M="$WRKDIR/pretrain_runs/r3m_ssv2_resnet50_s1/encoder_step1000000.pt"
FROZEN="embedding=custom_checkpoint embedding.arch=resnet50 embedding.checkpoint=$R3M embedding.name=r3m50_ours"

SCRIPTS=(train_discrete.py train_discrete.py train_discrete.py train_discrete.py train_discrete.py train_xqc.py train_xqc.py)
RUNS=(
  "env=miniworld_pixels $FROZEN algo.buffer_size=500000 algo.n_episodes_test=10"
  "env=miniworld_state embedding=none algo.buffer_size=500000 algo.n_episodes_test=10"
  "env=vizdoom_pixels $FROZEN algo.buffer_size=500000 algo.n_episodes_test=10"
  "env=vizdoom_state embedding=none algo.buffer_size=500000 algo.n_episodes_test=10"
  "env=craftium_pixels $FROZEN algo.buffer_size=500000 env.allow_wallclock_dynamics=true"
  "env=shadow_hand_pixels $FROZEN ++embedding.frame_stack=3 algo.buffer_size=500000"
  "env=shadow_hand_state embedding=none algo.buffer_size=500000"
)
NAMES=(miniworld_r3m50_ours miniworld_state vizdoom_r3m50_ours vizdoom_state craftium_r3m50_ours shadow_r3m50_ours shadow_state)
I=$SLURM_ARRAY_TASK_ID
SEED=${SEED:-1}
STEPS=${STEPS:-500000}
NAME=${NAMES[$I]}_s${SEED}
[ "$STEPS" != 500000 ] && NAME=${NAME}_$((STEPS / 1000))k

if [ -n "$SMOKE" ]; then
  EXTRA="algo.total_timesteps=3000 algo.learning_starts=1000 algo.eval_frequency=2000 algo.n_episodes_test=2 ++env.n_episodes_test=2 wandb.enabled=false"
  DIR="outputs/new_envs_smoke/${NAME}_${SLURM_ARRAY_JOB_ID}"
else
  EXTRA="wandb.enabled=true wandb.project=pvr-new-envs wandb.run_name=${NAME} algo.total_timesteps=$STEPS"
  DIR="outputs/new_envs/${NAME}"
fi

srun python3 ${SCRIPTS[$I]} \
        ${RUNS[$I]} \
        save.enabled=false \
        seed=$SEED \
        $EXTRA \
        hydra.run.dir="$DIR" \
        "$@"
