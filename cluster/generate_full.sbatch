#!/bin/bash
#SBATCH --job-name=as4-data
#SBATCH --partition=long
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=1G
#SBATCH --time=08:00:00
#SBATCH --no-requeue
#SBATCH --chdir=/home/h/hongshan/cp4281-as4/repo
#SBATCH --output=/home/h/hongshan/cp4281-as4/logs/generate_%j.log

set -euo pipefail

TASK_PROJECT_ROOT="$HOME/cp4281-as4"
TASK_PYTHON="$TASK_PROJECT_ROOT/.venv/bin/python"
TASK_DATA_ROOT="$TASK_PROJECT_ROOT/data/rigid_v1"
export TMPDIR="$TASK_PROJECT_ROOT/.tmp"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
mkdir -p "$TMPDIR"

printf 'Slurm job: %s\n' "${SLURM_JOB_ID:-manual}"
hostname
date -Is
"$TASK_PYTHON" -c "import sys, numpy, pyb2d3; from importlib.metadata import version; print(sys.version); print('numpy:', numpy.__version__, 'pyb2d3:', version('pyb2d3'))"
find rigid_sim scripts -type f -name '*.py' -print0 | sort -z | xargs -0 sha256sum

# The generator refuses nonempty output roots; it does not resume partial runs.
exec "$TASK_PYTHON" -u -B -m scripts.generate_dataset \
  --root "$TASK_DATA_ROOT" \
  --train 90000 --val 5000 --test 5000 \
  --seed 4281 --purpose dataset
