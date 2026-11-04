#!/bin/bash
#SBATCH --job-name=as4-constant-30k
#SBATCH --partition=gpu
#SBATCH --account=allusers
#SBATCH --qos=normal
#SBATCH --nodes=1
#SBATCH --nodelist=xgpd3
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --gres=gpu:1
#SBATCH --mem=12G
#SBATCH --time=00:45:00
#SBATCH --no-requeue
#SBATCH --chdir=/home/h/hongshan/cp4281-as4/repo
#SBATCH --output=/home/h/hongshan/cp4281-as4/logs/train_constant30k_%j.log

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
TASK_RUN_DIR="$TASK_PROJECT_ROOT/runs/constant30k_${SLURM_JOB_ID}"
for TASK_REFERENCE_FILE in \
  constant/train/run.json \
  constant/train/initial/model.pt \
  constant/train/checkpoints/step_010000/model.pt \
  constant/eval/best_e1/scores.json \
  constant/eval/best_e1/e1_windows.npz; do
  test -f "$TASK_PROJECT_ROOT/runs/lr_1067140/$TASK_REFERENCE_FILE"
done
printf "Job=%s step=%s allocated_gpus=%s visible_devices=%s\n" \
  "$SLURM_JOB_ID" "${SLURM_STEP_ID:-unset}" "${SLURM_STEP_GPUS:-unset}" "${CUDA_VISIBLE_DEVICES:-unset}"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv || true
"$TASK_PYTHON" -u -B -m scripts.audits.check_training_env --gpu-smoke
test ! -e "$TASK_RUN_DIR"
mkdir "$TASK_RUN_DIR"
cp cluster/train_constant_30k.sbatch "$TASK_RUN_DIR/launch.sbatch"

"$TASK_PYTHON" -u -B -m scripts.train \
  --root "$TASK_PROJECT_ROOT/data/rigid_v1" --output "$TASK_RUN_DIR/train" \
  --purpose train --device cuda --steps 30000 --batch-size 128 \
  --lr 0.0003 --lr-schedule constant --min-lr 0.00003 --lr-decay-start 1000 \
  --contact-mode geometry --position-correction attachments --attachment-tolerance-mm 5 \
  --validate-every 500 --rollout-every 500 --val-episodes 200 --val-windows 2000 \
  --rollout-episodes 32 --log-every 100 --seed 4281

"$TASK_PYTHON" -u -B -m scripts.evaluate_candidates \
  --run-dir "$TASK_RUN_DIR/train" --root "$TASK_PROJECT_ROOT/data/rigid_v1" \
  --output "$TASK_RUN_DIR/candidate_eval" --device cuda \
  --reference-train-dir "$TASK_PROJECT_ROOT/runs/lr_1067140/constant/train" \
  --reference-eval-dir "$TASK_PROJECT_ROOT/runs/lr_1067140/constant/eval/best_e1" \
  --windows 20000 --episodes 200 --batch-size 128 --seed 4281
'
