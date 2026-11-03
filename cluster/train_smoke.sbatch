#!/bin/bash
#SBATCH --job-name=as4-train-smoke
#SBATCH --partition=gpu
#SBATCH --account=allusers
#SBATCH --qos=normal
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --gres=gpu:1
#SBATCH --mem=8G
#SBATCH --time=00:15:00
#SBATCH --no-requeue
#SBATCH --chdir=/home/h/hongshan/cp4281-as4/repo
#SBATCH --output=/home/h/hongshan/cp4281-as4/logs/train_smoke_%j.log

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

# Use an explicit GPU job step, matching the successful CUDA preflight launch.
# nvidia-smi is diagnostic; actual CUDA forward/backward is the required gate.
exec srun --ntasks=1 --cpus-per-task=1 --gres=gpu:1 bash -c '
set -euo pipefail
TASK_PROJECT_ROOT="$HOME/cp4281-as4"
printf "Step=%s allocated_gpus=%s visible_devices=%s\n" \
  "${SLURM_STEP_ID:-unset}" "${SLURM_STEP_GPUS:-unset}" "${CUDA_VISIBLE_DEVICES:-unset}"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv || \
  printf "nvidia-smi query failed; checking PyTorch CUDA directly.\n"
"$TASK_PROJECT_ROOT/.venv/bin/python" -u -B -m scripts.audits.check_training_env --gpu-smoke
exec "$TASK_PROJECT_ROOT/.venv/bin/python" -u -B -m scripts.train \
  --root "$TASK_PROJECT_ROOT/data/rigid_v1" \
  --output "$TASK_PROJECT_ROOT/runs/smoke_${SLURM_JOB_ID}" \
  --purpose smoke --device cuda --steps 200 --batch-size 128 \
  --max-train-episodes 1000 --val-episodes 50 --val-windows 512 \
  --rollout-episodes 8 --validate-every 100 --seed 4281
'
