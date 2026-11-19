#!/usr/bin/env bash
#SBATCH --account=deltausers
#SBATCH --partition=delta
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=80G
#SBATCH --time=1-00:00:00
#SBATCH --job-name=rsed-study
set -euo pipefail
cd "${REPO_ROOT:-${SLURM_SUBMIT_DIR}}"
export JAX_PLATFORMS="${JAX_PLATFORMS:-cuda}"
export PYTHONDONTWRITEBYTECODE=1
exec "${RSED_PYTHON:-python}" -m experiments.run --manifest "$1" --task-index "${SLURM_ARRAY_TASK_ID}"
