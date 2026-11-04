#!/bin/bash
#SBATCH --job-name=as4-val-holdout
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
#SBATCH --output=/home/h/hongshan/cp4281-as4/logs/eval_holdout_%j.log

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
TASK_OUTPUT="$TASK_PROJECT_ROOT/runs/holdout_${SLURM_JOB_ID}"
"$TASK_PYTHON" -u -B -m scripts.audits.check_training_env --gpu-smoke
test ! -e "$TASK_OUTPUT"
"$TASK_PYTHON" -u -B -m scripts.evaluate_holdout \
  --root "$TASK_PROJECT_ROOT/data/rigid_v1" \
  --run-dir "$TASK_PROJECT_ROOT/runs/constant30k_1067571" \
  --reference-dir "$TASK_PROJECT_ROOT/runs/lr_1067140/constant" \
  --output "$TASK_OUTPUT" --device cuda
cp cluster/evaluate_holdout.sbatch "$TASK_OUTPUT/launch.sbatch"
'
