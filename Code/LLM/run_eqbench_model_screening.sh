#!/usr/bin/env bash
set -euo pipefail

PROJECT_DIR="${PROJECT_DIR:-/data/nfs/projects/reappraisal_class}"
OUTPUT_DIR="${LLM_OUTPUT_DIR:-$PROJECT_DIR/Code/LLM/outputs/prompt_experiments_seed42}"
RUNNER="$PROJECT_DIR/Code/LLM/run_llm_prompt_experiments.py"
LOG_DIR="$OUTPUT_DIR/logs"
STAGE=""

usage() {
  cat <<'EOF'
Usage: run_eqbench_model_screening.sh --dry-run|--smoke|--validation

Screens the EQ-Bench 4 top-six models with one shared condition:
definitions, zero-shot, direct joint probabilities, and low reasoning effort.

  --dry-run     Validate models, prompts, and request counts without API calls.
  --smoke       Score ten validation rows per model.
  --validation  Complete all 91 validation rows per model, resuming the cache.

This launcher never calls the test split.
Environment overrides: PROJECT_DIR, LLM_OUTPUT_DIR
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --dry-run) STAGE="dry-run" ;;
    --smoke) STAGE="smoke" ;;
    --validation) STAGE="validation" ;;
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

if [[ -z "$STAGE" ]]; then
  usage >&2
  exit 2
fi

MODELS=(
  claude_opus_5
  claude_opus_5_5
  muse_wonder
  kimi_k3
  claude_fable_5
  gpt_5_5
)
CONDITION="screen_eqbench_low"

cd "$PROJECT_DIR"
source .venv/bin/activate

if [[ "$STAGE" == "dry-run" ]]; then
  exec python -u "$RUNNER" \
    --project-dir "$PROJECT_DIR" \
    --output-dir "$OUTPUT_DIR" \
    --stage dry-run \
    --phase model_screening \
    --models "${MODELS[@]}" \
    --conditions "$CONDITION"
fi

mkdir -p "$LOG_DIR"
LOG_FILE="$LOG_DIR/eqbench_model_screen_${STAGE}_$(date +%Y%m%dT%H%M%S).log"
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

python -u "$RUNNER" \
  --project-dir "$PROJECT_DIR" \
  --output-dir "$OUTPUT_DIR" \
  --stage "$STAGE" \
  --phase model_screening \
  --models "${MODELS[@]}" \
  --conditions "$CONDITION"

echo "$(date -Is): EQ-Bench model screen $STAGE complete"
echo "Results: $OUTPUT_DIR"
echo "Log: $LOG_FILE"
