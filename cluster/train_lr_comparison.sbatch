#!/bin/bash
#SBATCH --job-name=as4-lr-compare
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
#SBATCH --output=/home/h/hongshan/cp4281-as4/logs/train_lr_%j.log

set -euo pipefail
TASK_PROJECT_ROOT="$HOME/cp4281-as4"
export TMPDIR="$TASK_PROJECT_ROOT/.tmp"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
mkdir -p "$TMPDIR"
hostname
date -Is
exec srun --ntasks=1 --cpus-per-task=1 --gres=gpu:1 bash -c '
set -euo pipefail
TASK_PROJECT_ROOT="$HOME/cp4281-as4"
TASK_PYTHON="$TASK_PROJECT_ROOT/.venv/bin/python"
printf "Job=%s step=%s allocated_gpus=%s visible_devices=%s\n" \
  "$SLURM_JOB_ID" "${SLURM_STEP_ID:-unset}" "${SLURM_STEP_GPUS:-unset}" "${CUDA_VISIBLE_DEVICES:-unset}"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv || true
"$TASK_PYTHON" -u -B -m scripts.audits.check_training_env --gpu-smoke
exec "$TASK_PYTHON" -u -B -m scripts.lr_ablation \
  --root "$TASK_PROJECT_ROOT/data/rigid_v1" \
  --output "$TASK_PROJECT_ROOT/runs/lr_${SLURM_JOB_ID}" \
  --purpose train --device cuda --steps 10000 --batch-size 128 \
  --lr 0.0003 --min-lr 0.00003 --decay-start 1000 \
  --validate-every 500 --val-episodes 200 --selection-windows 2000 \
  --selection-rollouts 32 --score-windows 20000 --seed 4281
'
