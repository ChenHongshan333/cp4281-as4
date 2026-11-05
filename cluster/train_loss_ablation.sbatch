#!/bin/bash
#SBATCH --job-name=as4-loss-compare
#SBATCH --partition=gpu
#SBATCH --account=allusers
#SBATCH --qos=normal
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --gres=gpu:1
#SBATCH --exclude=xgpe2,xgpe6
#SBATCH --mem=12G
#SBATCH --time=01:30:00
#SBATCH --no-requeue
#SBATCH --chdir=/home/h/hongshan/cp4281-as4/repo
#SBATCH --output=/home/h/hongshan/cp4281-as4/logs/loss_compare_%j.log

set -euo pipefail
export TMPDIR="$HOME/cp4281-as4/.tmp"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
mkdir -p "$TMPDIR"
hostname
date -Is
exec srun --ntasks=1 --cpus-per-task=1 --gres=gpu:1 bash -c '
set -euo pipefail
TASK_PROJECT_ROOT="$HOME/cp4281-as4"
TASK_PYTHON="$TASK_PROJECT_ROOT/.venv/bin/python"
TASK_OUTPUT="$TASK_PROJECT_ROOT/runs/loss_compare_${SLURM_JOB_ID}"
"$TASK_PYTHON" -u -B -m scripts.audits.check_training_env --gpu-smoke
"$TASK_PYTHON" -u -B -m scripts.loss_ablation \
  --source "$TASK_PROJECT_ROOT/runs/finetune_lr_1077387/training/lower" \
  --root "$TASK_PROJECT_ROOT/data/rigid_v1" --output "$TASK_OUTPUT" \
  --total-steps 50000 --device cuda --gpu-preflight
cp cluster/train_loss_ablation.sbatch "$TASK_OUTPUT/launch.sbatch"
'
