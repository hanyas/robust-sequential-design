#!/usr/bin/env bash
# Usage: bash experiments/launchers/slurm/submit.sh path/to/manifest.json [sbatch options]
set -euo pipefail
manifest=$1
shift
count=$("${RSED_PYTHON:-python}" -m experiments.run --manifest "$manifest" --count)
if (( count < 1 )); then
    exit 1
fi
exec sbatch --array="0-$((count - 1))" "$@" experiments/launchers/slurm/train.sbatch "$manifest"
