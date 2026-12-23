# LLM prompting experiments

[Complete few-shot prompt, all eight demonstrations and actual model answers](../../docs/experiments/llm-prompt-examples.md). The full original participant wording is available only in the Git-ignored local companion linked there.

[Detailed experiment report: actual prompt templates, frozen demonstrations, cached model answers, and results](LLM_PROMPTING_EXPERIMENTS.md).

This directory contains a staged, resumable experiment runner for testing LLMs
on the eight-label reappraisal task. It implements:

- zero-shot and few-shot prompting;
- definitions versus label names only;
- direct probabilities, hard `0/1` outputs, and probabilities with short evidence;
- all eight strategies jointly versus one class per call;
- minimal, medium, and high reasoning effort;
- self-consistency with `n = 1, 3, 5, 9` sampled calls;
- strict-majority labels computed from the actual annotation vote counts;
- validation-only prompt selection and threshold tuning;
- an explicit gate before any test-set calls.

The older notebook remains available for exploration. The runner is the more
reproducible entry point because every successful response is appended to a
JSONL cache immediately.

## Files

- `prompt_experiment_plan.json`: models and experimental conditions;
- `llm_prompt_experiments.py`: prompts, parsing, caching, aggregation, and metrics;
- `run_llm_prompt_experiments.py`: command-line runner;
- `test_llm_prompt_experiments.py`: offline unit tests;
- `LLM_PROMPTING_EXPERIMENTS.md`: completed validation results, interpretation,
  and real cached model-output examples.

## Validate without spending API credits

From the project root:

```bash
source .venv/bin/activate
python -m unittest Code/LLM/test_llm_prompt_experiments.py
python Code/LLM/run_llm_prompt_experiments.py \
  --stage dry-run \
  --phase model_screening
```

The dry run loads the frozen `424/91/91` split, constructs the fixed
training-only demonstration pool, estimates the number of calls, and prints one
complete request. It does not require an API key.

## 1. Screen models

Keep the API key outside files:

```bash
export OPENROUTER_API_KEY="your-key"
```

First score ten validation rows per model:

```bash
python Code/LLM/run_llm_prompt_experiments.py \
  --stage smoke \
  --phase model_screening
```

Then complete all 91 validation rows:

```bash
python Code/LLM/run_llm_prompt_experiments.py \
  --stage validation \
  --phase model_screening
```

Inspect `outputs/prompt_experiments_seed42/validation_summary.csv`, primarily
sorting by `macro_mae`. The smoke-test rows are reused automatically.

The model identifiers were carried over from the original notebook. Verify that
they are still the exact OpenRouter models you intend to study before making a
publication run; do not silently replace a model after a phase has started.

## 2. Run prompt ablations on the selected models

For example, after selecting `glm_5_2`:

```bash
python Code/LLM/run_llm_prompt_experiments.py \
  --stage smoke \
  --phase prompt_ablation \
  --models glm_5_2

python Code/LLM/run_llm_prompt_experiments.py \
  --stage validation \
  --phase prompt_ablation \
  --models glm_5_2
```

`p0` through `p3` contain the definitions-by-examples comparison. `p4` tests
three examples per strategy, which means 24 joint demonstrations. `p7` makes
eight calls per item and is therefore substantially more expensive.

## 3. Compare reasoning effort

Run this only for models that support the OpenRouter reasoning parameter:

```bash
python Code/LLM/run_llm_prompt_experiments.py \
  --stage validation \
  --phase reasoning \
  --models glm_5_2
```

The prompt is held constant while reasoning effort changes from minimal to
medium to high.

## 4. Test self-consistency scaling

```bash
python Code/LLM/run_llm_prompt_experiments.py \
  --stage smoke \
  --phase self_consistency \
  --models glm_5_2

python Code/LLM/run_llm_prompt_experiments.py \
  --stage validation \
  --phase self_consistency \
  --models glm_5_2
```

The `n = 1, 3, 5, 9` conditions share a prompt/cache identity. Therefore the
first sample is reused at every scale and completing `n = 9` also completes all
smaller conditions. Probabilities are averaged per item and label before metrics
are calculated. Hard-output conditions enforce odd sample counts.

## 5. Run the untouched test set once

After choosing a model and condition from validation results, name both
explicitly and acknowledge the test gate:

```bash
python Code/LLM/run_llm_prompt_experiments.py \
  --stage test \
  --phase prompt_ablation \
  --models glm_5_2 \
  --conditions p3_definitions_one_direct_joint \
  --allow-test
```

The command refuses to call the test set unless the selected model-condition
has complete validation predictions. Validation-selected per-label thresholds
are then applied to test predictions.

## Evaluate an existing cache

```bash
python Code/LLM/run_llm_prompt_experiments.py \
  --stage evaluate \
  --phase all
```

Main outputs are:

- `raw_responses.jsonl`: resumable successful-call cache;
- `failures.jsonl`: failed requests or parsing attempts;
- `progress.csv`: completeness by model, condition, and split;
- `validation_summary.csv`: prompt/model selection metrics;
- `validation_per_label.csv`: label-level validation metrics;
- `validation_thresholds.csv`: thresholds selected without test access;
- `test_summary.csv` and `test_per_label.csv`: created only for complete test runs;
- `validation_predictions/` and `test_predictions/`: score tables without raw text.

The primary comparison metric is macro MAE against human vote fractions.
Macro F1 uses strict-majority ground truth (`positive_votes > n_votes / 2`).

## Screen the EQ-Bench 4 leaders

The experiment plan includes the top six models shown on the EQ-Bench 4
leaderboard on 2026-12-20:

1. Claude Opus 5 (`anthropic/claude-opus-5`)
2. Claude Opus 5.5 (`anthropic/claude-opus-5.5`)
3. Muse Wonder (`meta/muse-wonder`)
4. Kimi K3 (`moonshotai/kimi-k3`)
5. Claude Fable 5 (`anthropic/claude-fable-5`)
6. GPT-5.5 (`openai/gpt-5.5`)

EQ-Bench is used only to shortlist emotionally capable models. Its Elo is based
on LLM-judged roleplays and psychological analysis tasks; it is not the outcome
measure for this reappraisal classifier. Every shortlisted model is therefore
screened again on the frozen reappraisal validation split.

The shared `screen_eqbench_low` condition uses definitions, zero examples,
direct joint probabilities, and **low** reasoning effort. Low is the strongest
common compatibility point across all six model APIs. The launcher never calls
the test split:

```bash
cd /data/nfs/projects/reappraisal_class
bash Code/LLM/run_eqbench_model_screening.sh --dry-run
bash Code/LLM/run_eqbench_model_screening.sh --smoke
bash Code/LLM/run_eqbench_model_screening.sh --validation
```

After the screen, run the one-example prompt only on the validation winner(s).
Do not run every prompt ablation on every model. If reasoning effort remains a
research question, compare the common low/high endpoints while holding the
model, prompt, examples, temperature policy, and output schema fixed:

```bash
python Code/LLM/run_llm_prompt_experiments.py \
  --stage validation \
  --phase reasoning \
  --models SELECTED_MODEL_KEY \
  --conditions r_low r_high
```

### What the reasoning comparison measures

The runner sends OpenRouter's `reasoning.effort` control and excludes hidden
reasoning text from the response. It does **not** grade chain-of-thought. It
grades only the final eight probabilities against human vote fractions using
macro MAE (primary), macro RMSE, mean Pearson/Spearman correlation, average
precision, Brier score, soft-label BCE, strict-majority F1, and hamming loss.
It also records latency, token usage, cost, parse failures, and the resolved
model ID. A higher reasoning setting is useful only if it improves held-out
prediction quality enough to justify its additional cost and latency.

## Completed validation results

The six-model zero-shot screen and the targeted three-model one-example
comparison are complete. All conditions below used the same 91 validation rows,
direct joint probabilities, and low reasoning effort.

### Zero-shot definitions prompt

| Model | Macro MAE ↓ | Brier ↓ | Macro F1 ↑ | Cost (USD) |
| --- | ---: | ---: | ---: | ---: |
| Claude Opus 5 | **0.1469** | **0.0880** | **0.7079** | 0.4275 |
| Claude Fable 5 | 0.1535 | 0.0896 | 0.6604 | 0.8636 |
| Kimi K3 | 0.1538 | 0.0938 | 0.6835 | 0.4420 |
| Claude Opus 5.5 | 0.1611 | 0.0950 | 0.6681 | **0.3464** |
| GPT-5.5 | 0.1694 | 0.1096 | 0.6789 | 0.6387 |
| Muse Wonder | 0.1712 | 0.1091 | 0.6229 | 1.2324 |

### Definitions plus one example per strategy

| Model | Macro MAE ↓ | Brier ↓ | Soft BCE ↓ | Macro F1 ↑ | Cost (USD) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Claude Fable 5 | **0.1332** | 0.0836 | 0.8831 | 0.6988 | 2.3147 |
| Claude Opus 5 | 0.1344 | **0.0821** | **0.7546** | **0.7292** | 1.1573 |
| Kimi K3 | 0.1413 | 0.0852 | 0.8604 | 0.6822 | **0.3807** |

The one-example prompt reduced macro MAE by 8.5% for Opus, 13.2% for
Fable, and 8.1% for Kimi. Paired row-bootstrap intervals excluded zero for all
three improvements. However, soft-label BCE became substantially worse because
the demonstrations encouraged more exact `0` and `1` probabilities. The prompt
therefore improved the primary MAE without uniformly improving calibration.

Fable's `0.0013` MAE advantage over Opus was not distinguishable in a paired
bootstrap. Opus had the better RMSE, Brier score, macro F1, latency, and cost,
making it the more balanced candidate for a final controlled reasoning
comparison.

See [`LLM_PROMPTING_EXPERIMENTS.md`](LLM_PROMPTING_EXPERIMENTS.md) for the full
tables, paired uncertainty estimates, earlier Kimi ablations, exact prompt
configuration, limitations, and real outputs copied from the response cache.

The new zero-shot and one-example conditions did not call the test split. The
shared cache does contain older Kimi test responses for `p3` and the
prompt-equivalent `r_minimal`; do not use those historical test results for
further prompt selection.

## Run the controlled Opus/Fable reasoning follow-up

The follow-up compares `r_low` with `r_high` for Claude Opus 5 and Claude
Fable 5. Kimi is deliberately excluded because its completed
minimal/low/high comparison already shows no MAE benefit from more reasoning.

```bash
cd /data/nfs/projects/reappraisal_class
bash Code/LLM/run_opus_fable_reasoning_followup.sh --dry-run
bash Code/LLM/run_opus_fable_reasoning_followup.sh --smoke
bash Code/LLM/run_opus_fable_reasoning_followup.sh --validation
```

The launcher requests only the missing `r_high` validation responses and reuses
the existing `r_low` cache. It never calls the test split. After validation it
runs `analyze_reasoning_followup.py`, which creates
`reasoning_followup_summary.csv` and `reasoning_followup_analysis.json` with a
50,000-sample paired row-bootstrap interval for high-minus-low MAE. High
reasoning is selected only when that entire interval is below zero; otherwise
the recommendation remains low reasoning.

If the follow-up does not establish a reliable MAE improvement, freeze Claude
Opus 5 with the one-example, low-reasoning prompt. Do not use the existing test
result to select another prompt or model.

## Resume the extended Kimi prompt/reasoning run on the server

`run_extended_prompt_reasoning.sh` completes `p4` through `p7` and the
minimal/medium/high reasoning comparison, while reusing all cached `p0` through
`p3` responses. It ranks the complete prompt and reasoning candidate set by
validation macro MAE (then Brier score) and leaves test gated by default.

In a server tmux session:

```bash
cd /data/nfs/projects/reappraisal_class
bash Code/LLM/run_extended_prompt_reasoning.sh --dry-run
bash Code/LLM/run_extended_prompt_reasoning.sh
```

Supply the key from a separate shell without saving it in the repository or
shell history:

```bash
read -s -p "OpenRouter key: " OPENROUTER_API_KEY
echo
tmux set-environment -g OPENROUTER_API_KEY "$OPENROUTER_API_KEY"
unset OPENROUTER_API_KEY
```

After reviewing `validation_summary.csv`, explicitly permit the one selected
test condition by rerunning:

```bash
bash Code/LLM/run_extended_prompt_reasoning.sh --run-test
```

The second run resumes from the JSONL cache, so completed validation calls are
not repeated. Set `LLM_MODEL_KEY` only when intentionally running a different
model from the experiment plan.
