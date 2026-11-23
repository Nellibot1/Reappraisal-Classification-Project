#!/usr/bin/env bash
set -euo pipefail

script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
project_dir="$(cd "$script_dir/../.." && pwd)"
cd "$script_dir"

export REAPPRAISAL_PROJECT_DIR="${REAPPRAISAL_PROJECT_DIR:-$project_dir}"
export REAPPRAISAL_DATA_DIR="${REAPPRAISAL_DATA_DIR:-$REAPPRAISAL_PROJECT_DIR/data}"

if [[ ! -f "$REAPPRAISAL_DATA_DIR/annotate-lime.csv" ]]; then
  echo "Missing $REAPPRAISAL_DATA_DIR/annotate-lime.csv. Set REAPPRAISAL_DATA_DIR to the project data directory." >&2
  exit 2
fi

export REAPPRAISAL_MULTITASK_OUTPUT_DIR="${REAPPRAISAL_MULTITASK_OUTPUT_DIR:-$script_dir/outputs}"
export REAPPRAISAL_RUN_TRAINING="${REAPPRAISAL_RUN_TRAINING:-1}"
export REAPPRAISAL_EPOCHS="${REAPPRAISAL_EPOCHS:-30}"
export REAPPRAISAL_SEEDS="${REAPPRAISAL_SEEDS:-42,43,44}"
export REAPPRAISAL_LR_SCHEDULE="${REAPPRAISAL_LR_SCHEDULE:-constant}"
export REAPPRAISAL_RESUME="${REAPPRAISAL_RESUME:-1}"

mkdir -p "$REAPPRAISAL_MULTITASK_OUTPUT_DIR"

python -m jupyter nbconvert \
  --to notebook \
  --execute high_roi_multitask_heads_evaluation.ipynb \
  --ExecutePreprocessor.timeout=-1 \
  --output high_roi_multitask_heads_evaluation.executed.ipynb \
  --output-dir "$REAPPRAISAL_MULTITASK_OUTPUT_DIR"
