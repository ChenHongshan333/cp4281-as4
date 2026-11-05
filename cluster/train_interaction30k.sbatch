#!/bin/bash
#SBATCH --job-name=as4-interaction30k
#SBATCH --partition=gpu
#SBATCH --account=allusers
#SBATCH --qos=normal
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --gres=gpu:1
#SBATCH --exclude=xgpe2,xgpe6
#SBATCH --mem=12G
#SBATCH --time=02:30:00
#SBATCH --no-requeue
#SBATCH --chdir=/home/h/hongshan/cp4281-as4/repo
#SBATCH --output=/home/h/hongshan/cp4281-as4/logs/interaction30k_%j.log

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
TASK_OUTPUT="$TASK_PROJECT_ROOT/runs/interaction30k_${SLURM_JOB_ID}"
"$TASK_PYTHON" -u -B -m scripts.audits.check_training_env --gpu-smoke
"$TASK_PYTHON" -u -B -m scripts.interaction_long_run \
  --source "$TASK_PROJECT_ROOT/runs/interaction_pilot_1075143" \
  --root "$TASK_PROJECT_ROOT/data/rigid_v1" --output "$TASK_OUTPUT" \
  --total-steps 30000 --device cuda --gpu-preflight
cp cluster/train_interaction30k.sbatch "$TASK_OUTPUT/launch.sbatch"
'
