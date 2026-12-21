#!/usr/bin/env bash
set -euo pipefail

PROJECT_DIR="${PROJECT_DIR:-/data/nfs/projects/reappraisal_class}"
MODEL_KEY="${LLM_MODEL_KEY:-kimi_k3}"
OUTPUT_DIR="${LLM_OUTPUT_DIR:-$PROJECT_DIR/Code/LLM/outputs/prompt_experiments_seed42}"
RUNNER="$PROJECT_DIR/Code/LLM/run_llm_prompt_experiments.py"
LOG_DIR="$OUTPUT_DIR/logs"
RUN_TEST=0
DRY_RUN=0

usage() {
  cat <<'EOF'
Usage: run_extended_prompt_reasoning.sh [--dry-run] [--run-test]

  --dry-run   Validate the dataset, plan, and request counts without API calls.
  --run-test  After validation-only selection, run exactly the selected condition
              on test. Omit this flag to preserve the test gate.

Environment overrides:
  PROJECT_DIR, LLM_MODEL_KEY, LLM_OUTPUT_DIR
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --dry-run)
      DRY_RUN=1
      ;;
    --run-test)
      RUN_TEST=1
      ;;
    -h|--help)
      usage
      exit 0
      ;;
    *)
      echo "Unknown argument: $1" >&2
      usage >&2
      exit 2
      ;;
  esac
  shift
done

PROMPT_CONDITIONS=(
  p0_definitions_zero_direct_joint
  p1_names_zero_direct_joint
  p2_names_one_direct_joint
  p3_definitions_one_direct_joint
  p4_definitions_three_direct_joint
  p5_definitions_one_evidence_joint
  p6_definitions_one_binary_joint
  p7_definitions_one_direct_one_vs_rest
)
REASONING_CONDITIONS=(r_minimal r_medium r_high)

cd "$PROJECT_DIR"
source .venv/bin/activate

if [[ "$DRY_RUN" -eq 1 ]]; then
  echo "Dry-running remaining prompt variants for $MODEL_KEY"
  python -u "$RUNNER" \
    --project-dir "$PROJECT_DIR" \
    --output-dir "$OUTPUT_DIR" \
    --stage dry-run \
    --phase prompt_ablation \
    --models "$MODEL_KEY" \
    --conditions \
      p4_definitions_three_direct_joint \
      p5_definitions_one_evidence_joint \
      p6_definitions_one_binary_joint \
      p7_definitions_one_direct_one_vs_rest

  echo "Dry-running reasoning-effort comparison for $MODEL_KEY"
  python -u "$RUNNER" \
    --project-dir "$PROJECT_DIR" \
    --output-dir "$OUTPUT_DIR" \
    --stage dry-run \
    --phase reasoning \
    --models "$MODEL_KEY" \
    --conditions "${REASONING_CONDITIONS[@]}"
  exit 0
fi

mkdir -p "$LOG_DIR"
LOG_FILE="$LOG_DIR/extended_prompt_reasoning_$(date +%Y%m%dT%H%M%S).log"
exec > >(tee -a "$LOG_FILE") 2>&1

echo "$(date -Is): waiting for OPENROUTER_API_KEY in the tmux global environment"
while ! tmux show-environment -g OPENROUTER_API_KEY 2>/dev/null \
  | grep -q '^OPENROUTER_API_KEY='; do
  sleep 30
done

OPENROUTER_API_KEY="$(
  tmux show-environment -g OPENROUTER_API_KEY \
    | sed 's/^OPENROUTER_API_KEY=//'
)"
export OPENROUTER_API_KEY
tmux set-environment -gu OPENROUTER_API_KEY
trap 'unset OPENROUTER_API_KEY' EXIT

echo "$(date -Is): running remaining prompt variants for $MODEL_KEY"
python -u "$RUNNER" \
  --project-dir "$PROJECT_DIR" \
  --output-dir "$OUTPUT_DIR" \
  --stage validation \
  --phase prompt_ablation \
  --models "$MODEL_KEY" \
  --conditions \
    p4_definitions_three_direct_joint \
    p5_definitions_one_evidence_joint \
    p6_definitions_one_binary_joint \
    p7_definitions_one_direct_one_vs_rest

echo "$(date -Is): running controlled reasoning-effort comparison for $MODEL_KEY"
python -u "$RUNNER" \
  --project-dir "$PROJECT_DIR" \
  --output-dir "$OUTPUT_DIR" \
  --stage validation \
  --phase reasoning \
  --models "$MODEL_KEY" \
  --conditions "${REASONING_CONDITIONS[@]}"

echo "$(date -Is): evaluating all cached conditions"
python -u "$RUNNER" \
  --project-dir "$PROJECT_DIR" \
  --output-dir "$OUTPUT_DIR" \
  --stage evaluate \
  --phase all \
  --models "$MODEL_KEY"

SELECTED="$(
  MODEL_KEY="$MODEL_KEY" OUTPUT_DIR="$OUTPUT_DIR" python - <<'PY'
import os
from pathlib import Path

import pandas as pd

model = os.environ["MODEL_KEY"]
path = Path(os.environ["OUTPUT_DIR"]) / "validation_summary.csv"
conditions = {
    "p0_definitions_zero_direct_joint",
    "p1_names_zero_direct_joint",
    "p2_names_one_direct_joint",
    "p3_definitions_one_direct_joint",
    "p4_definitions_three_direct_joint",
    "p5_definitions_one_evidence_joint",
    "p6_definitions_one_binary_joint",
    "p7_definitions_one_direct_one_vs_rest",
    "r_minimal",
    "r_medium",
    "r_high",
}
table = pd.read_csv(path)
selected = table[
    table["model_key"].eq(model) & table["condition"].isin(conditions)
].dropna(subset=["macro_mae"])
missing = sorted(conditions - set(selected["condition"]))
if missing:
    raise SystemExit(f"Selection blocked; incomplete validation conditions: {missing}")
winner = selected.sort_values(
    ["macro_mae", "mean_brier", "condition"], kind="stable"
).iloc[0]
print(winner["condition"])
PY
)"

if [[ "$SELECTED" == r_* ]]; then
  SELECTED_PHASE="reasoning"
else
  SELECTED_PHASE="prompt_ablation"
fi

echo "$(date -Is): validation selected $MODEL_KEY/$SELECTED"

if [[ "$RUN_TEST" -eq 0 ]]; then
  echo "Test remains gated. Re-run this launcher with --run-test to score only $SELECTED."
  echo "Results: $OUTPUT_DIR"
  echo "Log: $LOG_FILE"
  exit 0
fi

echo "$(date -Is): running the single explicitly gated test condition"
python -u "$RUNNER" \
  --project-dir "$PROJECT_DIR" \
  --output-dir "$OUTPUT_DIR" \
  --stage test \
  --phase "$SELECTED_PHASE" \
  --models "$MODEL_KEY" \
  --conditions "$SELECTED" \
  --allow-test

echo "$(date -Is): extended prompt/reasoning experiment complete"
echo "Results: $OUTPUT_DIR"
echo "Log: $LOG_FILE"
