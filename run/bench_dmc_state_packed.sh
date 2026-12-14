#!/bin/bash
#SBATCH --job-name=bench_dmc_state
#SBATCH --mem=16G
#SBATCH --gpus=1
#SBATCH --partition=gpu-h200-71g-ia-ellis,gpu-h200-141g-ellis,gpu-h100-80g,gpu-a100-80g
#SBATCH --time=24:00:00
#SBATCH --cpus-per-task=6
#SBATCH --error=./outs/bench_dmc_state_%A/%a/e.err
#SBATCH --output=./outs/bench_dmc_state_%A/%a/o.out
#SBATCH --array=0-1

[ -f pretrain.py ] || { echo "submit from the repo root"; exit 1; }

module load mamba
source activate pvr_env/

export MUJOCO_GL=egl

TASKS=(cheetah-run walker-walk)
ENV_NAMES=(cheetah_run walker_walk)
ACTION_REPEATS=(4 2)

E=$SLURM_ARRAY_TASK_ID

SEEDS=(${SEEDS:-${SEED:-1 2 3}})
CPUS=($(python3 -c 'import os; print(*sorted(os.sched_getaffinity(0)))'))
C=$(( ${#CPUS[@]} / ${#SEEDS[@]} ))
LOGS=outs/bench_dmc_state_${SLURM_ARRAY_JOB_ID}/${SLURM_ARRAY_TASK_ID}
mkdir -p "$LOGS"

PIDS=()
for i in "${!SEEDS[@]}"; do
    SEED=${SEEDS[$i]}
    OMP_NUM_THREADS=$C taskset -c "$(IFS=,; echo "${CPUS[*]:i*C:C}")" \
    python3 train_xqc.py \
        env=dm_control_state \
        env.id=dm_control/${TASKS[$E]}-v0 \
        env.name=dmc_${ENV_NAMES[$E]}_state \
        embedding=none \
        algo.action_repeat=${ACTION_REPEATS[$E]} \
        algo.total_timesteps=500000 \
        algo.buffer_size=500000 \
        save.enabled=false \
        seed=$SEED \
        wandb.enabled=true \
        wandb.project=pvr-benchmark \
        wandb.run_name=${ENV_NAMES[$E]}_state_xqc_s${SEED} \
        hydra.run.dir="outputs/benchmark/${ENV_NAMES[$E]}/state_xqc_s${SEED}_${SLURM_ARRAY_JOB_ID}" \
        "$@" > "$LOGS/s$SEED.out" 2> "$LOGS/s$SEED.err" &
    PIDS+=($!)
done

RC=0
for i in "${!PIDS[@]}"; do wait ${PIDS[$i]} || { echo "seed ${SEEDS[$i]} failed"; RC=1; }; done
exit $RC
