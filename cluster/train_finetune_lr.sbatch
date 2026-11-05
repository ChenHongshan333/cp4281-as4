#!/bin/bash
#SBATCH --job-name=as4-finetune-lr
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
#SBATCH --output=/home/h/hongshan/cp4281-as4/logs/finetune_lr_%j.log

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
TASK_OUTPUT="$TASK_PROJECT_ROOT/runs/finetune_lr_${SLURM_JOB_ID}"
"$TASK_PYTHON" -u -B -m scripts.audits.check_training_env --gpu-smoke
"$TASK_PYTHON" -u -B -m scripts.finetune_ablation \
  --source "$TASK_PROJECT_ROOT/runs/interaction30k_1075377/training/interaction_h4" \
  --root "$TASK_PROJECT_ROOT/data/rigid_v1" --output "$TASK_OUTPUT" \
  --total-steps 40000 --lower-lr 0.0001 --device cuda --gpu-preflight
cp cluster/train_finetune_lr.sbatch "$TASK_OUTPUT/launch.sbatch"
'
