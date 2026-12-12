# LLM prompting experiments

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
- `test_llm_prompt_experiments.py`: offline unit tests.

## Validate without spending API credits

From the project root:

```bash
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
