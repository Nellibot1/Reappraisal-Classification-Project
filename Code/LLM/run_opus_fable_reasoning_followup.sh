#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
DEFAULT_PROJECT_DIR="$(cd "$SCRIPT_DIR/../.." && pwd)"
PROJECT_DIR="${PROJECT_DIR:-$DEFAULT_PROJECT_DIR}"
OUTPUT_DIR="${LLM_OUTPUT_DIR:-$PROJECT_DIR/Code/LLM/outputs/prompt_experiments_seed42}"
RUNNER="$PROJECT_DIR/Code/LLM/run_llm_prompt_experiments.py"
ANALYZER="$PROJECT_DIR/Code/LLM/analyze_reasoning_followup.py"
LOG_DIR="$OUTPUT_DIR/logs"
STAGE=""

MODELS=(claude_opus_5 claude_fable_5)

usage() {
  cat <<'EOF'
Usage: run_opus_fable_reasoning_followup.sh --dry-run|--smoke|--validation|--analyze

Compares low versus high reasoning for Claude Opus 5 and Claude Fable 5.
Kimi is deliberately excluded. Validation is the only scored split; this
launcher never calls the test set.

  --dry-run     Preview the high-reasoning requests without API calls.
  --smoke       Populate up to ten high-reasoning validation rows per model.
  --validation  Complete high-reasoning validation, then run paired analysis.
  --analyze     Rebuild the paired analysis from complete cached predictions.

The existing r_low cache is required for --validation and --analyze.
Environment overrides: PROJECT_DIR, LLM_OUTPUT_DIR
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --dry-run) STAGE="dry-run" ;;
    --smoke) STAGE="smoke" ;;
    --validation) STAGE="validation" ;;
    --analyze) STAGE="analyze" ;;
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

cd "$PROJECT_DIR"

if [[ "$STAGE" == "analyze" ]]; then
  exec .venv/bin/python "$ANALYZER" \
    --output-dir "$OUTPUT_DIR" \
    --models "${MODELS[@]}"
fi

if [[ "$STAGE" == "dry-run" ]]; then
  exec .venv/bin/python "$RUNNER" \
    --project-dir "$PROJECT_DIR" \
    --output-dir "$OUTPUT_DIR" \
    --stage dry-run \
    --phase reasoning \
    --models "${MODELS[@]}" \
    --conditions r_high
fi

PROGRESS_PATH="$OUTPUT_DIR/progress.csv"
if [[ ! -f "$PROGRESS_PATH" ]]; then
  echo "Existing r_low cache audit is missing: $PROGRESS_PATH" >&2
  echo "Point LLM_OUTPUT_DIR at the completed prompt_experiments_seed42 directory." >&2
  exit 2
fi
for model in "${MODELS[@]}"; do
  if ! grep -q "^${model},.*,r_low,reasoning,validation,91,91,91,91,True$" \
    "$PROGRESS_PATH"; then
    echo "Complete r_low validation cache not found for $model in $PROGRESS_PATH" >&2
    exit 2
  fi
done

mkdir -p "$LOG_DIR"
LOG_FILE="$LOG_DIR/opus_fable_reasoning_${STAGE}_$(date +%Y%m%dT%H%M%S).log"
exec > >(tee -a "$LOG_FILE") 2>&1

if [[ -z "${OPENROUTER_API_KEY:-}" ]]; then
  if ! command -v tmux >/dev/null 2>&1; then
    echo "OPENROUTER_API_KEY is not set and tmux is unavailable." >&2
    exit 2
  fi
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
fi
trap 'unset OPENROUTER_API_KEY' EXIT

.venv/bin/python "$RUNNER" \
  --project-dir "$PROJECT_DIR" \
  --output-dir "$OUTPUT_DIR" \
  --stage "$STAGE" \
  --phase reasoning \
  --models "${MODELS[@]}" \
  --conditions r_high

if [[ "$STAGE" == "validation" ]]; then
  .venv/bin/python "$ANALYZER" \
    --output-dir "$OUTPUT_DIR" \
    --models "${MODELS[@]}"
fi

echo "$(date -Is): Opus/Fable reasoning follow-up $STAGE complete"
echo "Results: $OUTPUT_DIR"
echo "Log: $LOG_FILE"
