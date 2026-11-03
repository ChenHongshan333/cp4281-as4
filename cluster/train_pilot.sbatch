#!/bin/bash
#SBATCH --job-name=as4-train-pilot
#SBATCH --partition=gpu
#SBATCH --account=allusers
#SBATCH --qos=normal
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --gres=gpu:1
#SBATCH --mem=12G
#SBATCH --time=00:45:00
#SBATCH --no-requeue
#SBATCH --chdir=/home/h/hongshan/cp4281-as4/repo
#SBATCH --output=/home/h/hongshan/cp4281-as4/logs/train_pilot_%j.log

set -euo pipefail
TASK_PROJECT_ROOT="$HOME/cp4281-as4"
export TMPDIR="$TASK_PROJECT_ROOT/.tmp"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
mkdir -p "$TMPDIR"
hostname
date -Is
printf 'Batch job=%s nodes=%s allocated_gpus=%s visible_devices=%s\n' \
  "$SLURM_JOB_ID" "${SLURM_JOB_NODELIST:-unset}" \
  "${SLURM_JOB_GPUS:-unset}" "${CUDA_VISIBLE_DEVICES:-unset}"

# Explicit GPU job step, as in the successful smoke launch.
exec srun --ntasks=1 --cpus-per-task=1 --gres=gpu:1 bash -c '
set -euo pipefail
TASK_PROJECT_ROOT="$HOME/cp4281-as4"
TASK_PYTHON="$TASK_PROJECT_ROOT/.venv/bin/python"
TASK_RUN_DIR="$TASK_PROJECT_ROOT/runs/pilot_${SLURM_JOB_ID}"
printf "Step=%s allocated_gpus=%s visible_devices=%s\n" \
  "${SLURM_STEP_ID:-unset}" "${SLURM_STEP_GPUS:-unset}" "${CUDA_VISIBLE_DEVICES:-unset}"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv || \
  printf "nvidia-smi query failed; checking PyTorch CUDA directly.\n"
"$TASK_PYTHON" -u -B -m scripts.audits.check_training_env --gpu-smoke

"$TASK_PYTHON" -u -B -m scripts.train \
  --root "$TASK_PROJECT_ROOT/data/rigid_v1" --output "$TASK_RUN_DIR" \
  --purpose pilot --device cuda --steps 3000 --batch-size 128 \
  --contact-mode geometry --position-correction attachments --attachment-tolerance-mm 5 \
  --val-episodes 200 --val-windows 2000 --validate-every 500 \
  --rollout-episodes 32 --rollout-every 1000 --log-every 100 --seed 4281

# Use the saved correction settings and the same val scope as local comparisons.
"$TASK_PYTHON" -u -B -m scripts.evaluate \
  --root "$TASK_PROJECT_ROOT/data/rigid_v1" --split val \
  --weights-dir "$TASK_RUN_DIR/best" --device cuda --batch-size 128 \
  --windows 20000 --max-episodes 200 --seed 4281 --diagnostics \
  --output "$TASK_RUN_DIR/eval"
'
