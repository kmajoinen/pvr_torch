#!/bin/bash
#SBATCH --job-name=bench_miniworld
#SBATCH --account=project_2019621
#SBATCH --partition=gpumedium
#SBATCH --gres=gpu:gh200:1
#SBATCH --ntasks-per-node=1
#SBATCH --time=36:00:00
#SBATCH --cpus-per-task=72
#SBATCH --error=./outs/bench_miniworld_%A/%a/e.err
#SBATCH --output=./outs/bench_miniworld_%A/%a/o.out
#SBATCH --array=0-7

[ -f pretrain.py ] || { echo "submit from the repo root"; exit 1; }

module load python-pytorch
source "${PROJAPPL_DIR:-/projappl/project_2019621/pvr/pvr_torch}/pvr_env/bin/activate"
export WRKDIR="${SCRATCH_DIR:-/scratch/project_2019621/pvr}"

export MUJOCO_GL=egl
export PYOPENGL_PLATFORM=egl
# libGLU (MiniWorld), copied from the node into syslibs: python-pytorch runs Python in an
# Apptainer container without it, and Apptainer passes LD_LIBRARY_PATH in only as APPTAINERENV_.
SYSLIBS=/projappl/project_2019621/pvr/syslibs
export APPTAINERENV_LD_LIBRARY_PATH=$SYSLIBS SINGULARITYENV_LD_LIBRARY_PATH=$SYSLIBS

VIP=$(ls -v "$WRKDIR"/pretrain_runs/vip_ssv2_resnet50_s1/encoder_step*.pt | tail -1)
R3M="$WRKDIR/pretrain_runs/r3m_ssv2_resnet50_s1/encoder_step1000000.pt"
MVP=$(ls -v "$WRKDIR"/pretrain_runs/mvp_ssv2_vits16_epochs_s1/encoder_step*.pt | tail -1)
echo "checkpoints: VIP=$VIP R3M=$R3M MVP=$MVP"

MODELS=(
  "embedding=custom_checkpoint embedding.arch=resnet50 embedding.checkpoint=$VIP embedding.head=fc embedding.head_dim=1024 embedding.name=vip50_ours"
  "embedding=custom_checkpoint embedding.arch=resnet50 embedding.checkpoint=$R3M embedding.name=r3m50_ours"
  "embedding=custom_checkpoint embedding.arch=vit_s16 embedding.checkpoint=$MVP embedding.name=mvp_vits16_ours"
  "embedding=vip_resnet50"
  "embedding=r3m_resnet50"
  "embedding=voltron_r_mvp"
  "embedding=voltron_r_r3m_rn50"
  "embedding=none"
)
NAMES=(vip50_ours r3m50_ours mvp_ours vip50 r3m50 r_mvp r_r3m50 state)
ENVS=(miniworld_pixels miniworld_pixels miniworld_pixels miniworld_pixels miniworld_pixels miniworld_pixels miniworld_pixels miniworld_state)
FRAME_STACK=("" "" "" "" "" "" "" "")

M=$SLURM_ARRAY_TASK_ID

SEEDS=(${SEEDS:-${SEED:-1 2 3}})
CPUS=($(python3 -c 'import os; print(*sorted(os.sched_getaffinity(0)))'))
C=$(( ${#CPUS[@]} / ${#SEEDS[@]} ))
LOGS=outs/bench_miniworld_${SLURM_ARRAY_JOB_ID}/${SLURM_ARRAY_TASK_ID}
mkdir -p "$LOGS"

PIDS=()
for i in "${!SEEDS[@]}"; do
    SEED=${SEEDS[$i]}
    OMP_NUM_THREADS=$C taskset -c "$(IFS=,; echo "${CPUS[*]:i*C:C}")" \
    python3 train_discrete.py \
        env=${ENVS[$M]} \
        ${MODELS[$M]} \
        ${FRAME_STACK[$M]} \
        algo.total_timesteps=3000000 \
        algo.buffer_size=500000 \
        algo.n_episodes_test=10 \
        save.enabled=false \
        seed=$SEED \
        wandb.enabled=true \
        wandb.project=pvr-benchmark \
        wandb.run_name=miniworld_fourrooms_${NAMES[$M]}_dqn_s${SEED} \
        hydra.run.dir="outputs/benchmark/miniworld_fourrooms/${NAMES[$M]}_dqn_s${SEED}_${SLURM_ARRAY_JOB_ID}" \
        "$@" > "$LOGS/s$SEED.out" 2> "$LOGS/s$SEED.err" &
    PIDS+=($!)
done

RC=0
for i in "${!PIDS[@]}"; do wait ${PIDS[$i]} || { echo "seed ${SEEDS[$i]} failed"; RC=1; }; done
exit $RC
