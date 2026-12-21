# LLM prompting experiments: validation results and output examples

## Main finding

Adding one fixed training example per reappraisal strategy improved validation
macro mean absolute error (MAE) for Claude Opus 5, Claude Fable 5, and Kimi K3.
The improvement was consistent in a paired row bootstrap, but it came with a
calibration tradeoff: the models returned more exact zeros and ones, which made
soft-label binary cross-entropy substantially worse.

Claude Fable 5 obtained the lowest few-shot macro MAE (`0.1332`), but its
advantage over Claude Opus 5 (`0.1344`) was too small to distinguish reliably
with 91 validation items. Claude Opus 5 had the lower RMSE and Brier score,
higher macro F1, lower latency, and approximately half the API cost. It is the
best practical candidate if a single model must be selected now.

These are validation findings. The six-model zero-shot screen and the
three-model few-shot comparison did not query the test split.

## Research questions

The experiments address four questions:

1. Which emotionally capable LLMs best predict the eight reappraisal labels?
2. Do label definitions outperform label names alone?
3. Does adding a fixed training example for each strategy improve prediction?
4. Does additional reasoning effort improve held-out predictions enough to
   justify its cost and latency?

The primary target is the fraction of human annotators who marked each strategy
as present. The eight predictions are independent probabilities and are not
required to sum to one.

## Dataset and controls

The experiments use the frozen seed-42 split:

| Split | Rows | Role |
| --- | ---: | --- |
| Train | 424 | Supplies the fixed demonstration pool |
| Validation | 91 | Model, prompt, and reasoning selection |
| Test | 91 | Final evaluation only |

The split SHA-256 is
`2b37989e0cdca3d7dadc5787ede6a5b7af569512812a8ee5824ada98e82b2c28`.
The training-only demonstration-pool SHA-256 is
`1f163c07760a963a58225a3b5347a79baddc8b5d94be391ce11456fcd5c36c86`.

All comparisons used the same validation rows, output schema, maximum response
length, and parser. Successful calls were appended immediately to the JSONL
cache and reused on resumed runs.

## Labels

| Code | Strategy |
| --- | --- |
| `GM` | Growth mindset |
| `PR` | Positive repurposing |
| `A` | Aberration |
| `EJ` | External justification |
| `N` | Normalizing |
| `UC` | Unwarranted conclusions |
| `V` | Validation |
| `H` | Humor |

## Prompt conditions

### Zero-shot model screen

Condition: `screen_eqbench_low`

- Strategy definitions were included.
- No demonstrations were included.
- All eight probabilities were requested in one JSON object.
- Reasoning effort was `low` and hidden reasoning was excluded.
- One sample was collected per item.
- Temperature was `0.0` for Kimi K3 and Muse Wonder. It was omitted for the
  Claude and GPT models because those model APIs did not support the parameter.
- Provider fallback was disabled, and the resolved model identifier was saved.

The six models were shortlisted from the EQ-Bench 4 leaderboard on
2026-12-20. EQ-Bench was used only for candidate selection; the models were
ranked here using the reappraisal validation data.

### One-example prompt comparison

Condition: `r_low`

The zero-shot prompt was extended with one fixed training example for each of
the eight strategies. In joint mode, this produced eight demonstrations in the
same prompt. Reasoning remained `low`, so the comparison isolates the addition
of demonstrations rather than changing both prompting and reasoning.

The three models taken forward were Claude Opus 5, Claude Fable 5, and Kimi K3.

### Output schema

Every model was instructed to return only this object:

```json
{
  "GM": 0.0,
  "PR": 0.0,
  "A": 0.0,
  "EJ": 0.0,
  "N": 0.0,
  "UC": 0.0,
  "V": 0.0,
  "H": 0.0
}
```

The probabilities were described as the probability that a trained annotator
would mark the strategy as present. The prompt explicitly stated that labels
were not mutually exclusive and that probabilities must not be normalized to
sum to one.

## Evaluation

The primary metric is macro MAE against human vote fractions. It measures the
average absolute probability error for each label and then averages across the
eight labels. Lower values are better.

Secondary metrics include:

- macro RMSE against human vote fractions;
- mean Pearson and Spearman correlation;
- mean average precision;
- Brier score against strict-majority labels;
- binary cross-entropy against the soft human vote fractions;
- macro and micro F1 against strict-majority labels at a `0.5` threshold;
- hamming loss;
- latency, token usage, API cost, parse failures, and resolved model ID.

The runner does not inspect or grade hidden chain-of-thought. Reasoning effort
is an API control, and only the final probability object is evaluated.

## Six-model zero-shot results

All six models completed 91 validation items with the same zero-shot prompt and
low reasoning condition.

| Rank | Model | Macro MAE ↓ | Brier ↓ | Soft BCE ↓ | Macro F1 ↑ | Median latency (s) | Cost (USD) |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | Claude Opus 5 | **0.1469** | **0.0880** | 0.4279 | **0.7079** | **1.49** | 0.4275 |
| 2 | Claude Fable 5 | 0.1535 | 0.0896 | 0.4201 | 0.6604 | 2.22 | 0.8636 |
| 3 | Kimi K3 | 0.1538 | 0.0938 | 0.4565 | 0.6835 | 2.24 | 0.4420 |
| 4 | Claude Opus 5.5 | 0.1611 | 0.0950 | **0.4200** | 0.6681 | 1.64 | **0.3464** |
| 5 | GPT-5.5 | 0.1694 | 0.1096 | 0.4963 | 0.6789 | 2.88 | 0.6387 |
| 6 | Muse Wonder | 0.1712 | 0.1091 | 0.4586 | 0.6229 | 2.97 | 1.2324 |

Claude Opus 5 led the primary metric and most operational criteria. Claude
Fable 5 and Kimi K3 were close enough to justify carrying both into the targeted
prompt comparison.

## One-example, low-reasoning results

| Rank | Model | Macro MAE ↓ | RMSE ↓ | Brier ↓ | Soft BCE ↓ | Macro F1 ↑ | Median latency (s) | Cost (USD) |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | Claude Fable 5 | **0.1332** | 0.2044 | 0.0836 | 0.8831 | 0.6988 | 2.88 | 2.3147 |
| 2 | Claude Opus 5 | 0.1344 | **0.1998** | **0.0821** | **0.7546** | **0.7292** | **1.41** | 1.1573 |
| 3 | Kimi K3 | 0.1413 | 0.2146 | 0.0852 | 0.8604 | 0.6822 | 1.95 | **0.3807** |

The bold soft-BCE value is the best among these three few-shot conditions, not
an improvement over zero-shot. All three soft-BCE values became worse after
demonstrations were added.

### Prompt effect within each model

| Model | Zero-shot MAE | One-example MAE | Absolute change | Relative change | Paired bootstrap 95% CI for change |
| --- | ---: | ---: | ---: | ---: | ---: |
| Claude Opus 5 | 0.1469 | 0.1344 | **−0.0125** | **−8.5%** | [−0.0191, −0.0058] |
| Claude Fable 5 | 0.1535 | 0.1332 | **−0.0203** | **−13.2%** | [−0.0284, −0.0122] |
| Kimi K3 | 0.1538 | 0.1413 | **−0.0124** | **−8.1%** | [−0.0217, −0.0031] |

The intervals come from 50,000 paired bootstrap resamples of the 91 validation
rows, preserving all eight labels within each resampled row. They are
descriptive uncertainty estimates, not preregistered hypothesis tests.

Claude Fable 5's MAE advantage over Claude Opus 5 was `0.0013`; the paired
bootstrap interval for Opus minus Fable was `[−0.0057, 0.0083]`. The data do not
establish a reliable difference between them on macro MAE.

### Interpretation of the calibration tradeoff

The one-example prompt improved MAE, Brier score, and hamming loss for all three
models. RMSE improved for both Claude models but became slightly worse for Kimi.
The prompt also encouraged coarse, confident probabilities such as `0.0`,
`0.1`, `0.9`, and `1.0`. Exact or near-exact endpoints are heavily penalized by
soft-label cross-entropy when even a minority of annotators chose the opposite
label.

The result therefore supports two conclusions:

1. Demonstrations helped the models approximate the average annotation pattern
   under the primary MAE criterion.
2. The resulting probabilities should not be described as uniformly better
   calibrated without a separate calibration analysis.

## Earlier Kimi K3 prompt and reasoning ablations

These completed Kimi conditions help explain why the targeted follow-up used
definitions, joint probabilities, and one example per strategy.

| Condition | Prompt summary | Macro MAE ↓ | Brier ↓ | Soft BCE ↓ | Cost (USD) |
| --- | --- | ---: | ---: | ---: | ---: |
| `p3` / `r_minimal` | Definitions, one example per strategy, minimal reasoning | **0.1364** | 0.0867 | 0.9441 | 0.2489 |
| `r_high` | Same prompt, high reasoning | 0.1405 | 0.0852 | 0.9011 | 0.7861 |
| `r_low` | Same prompt, low reasoning | 0.1413 | **0.0852** | 0.8604 | 0.3807 |
| `p0` / screen baseline | Definitions, zero-shot, minimal reasoning | 0.1579 | 0.0966 | 0.4735 | 0.4838 |
| `p6` | Definitions, one example, hard binary outputs | 0.1832 | 0.1168 | 2.9520 | 0.3867 |
| `p2` | Label names only, one example | 0.1883 | 0.1290 | 0.8547 | 0.4823 |
| `p1` | Label names only, zero-shot | 0.1940 | 0.1348 | 0.4956 | 0.5468 |
| `p7` | One-vs-rest probabilities, eight calls per item | 0.2892 | 0.2379 | 1.3136 | 1.2842 |

`p3` and `r_minimal` are prompt-equivalent and reuse the same cached calls; they
are not independent experiments. The reasoning results do not show a monotonic
benefit from greater effort: minimal reasoning had the best Kimi macro MAE,
while low and high reasoning had slightly better majority-label Brier scores.

## Real model-output examples

The following JSON values are copied from the cached OpenRouter response
contents. Only whitespace was reformatted, and model-name comments were added.
Examples were selected without using model performance: item `1434` is the
first validation item in the frozen row order, and item `1143` has the highest
mean human-label entropy in the validation split.

### Example 1: first frozen validation item

**Key:** `1434`

**Situation:** My friend hung out with others without me and posted a lot of
pictures together on Instagram. I worry she is going to abandon me.

**Reappraisal:** Your friend must feel so secure in the relationship you have
that she feels happy to post these pics without upsetting you. If she had tried
to keep it quiet, that would be different, but she didn't.

Human vote fractions:

```json
{"GM": 0.0, "PR": 0.6, "A": 0.0, "EJ": 0.0, "N": 0.2, "UC": 0.0, "V": 0.4, "H": 0.0}
```

Zero-shot, low-reasoning outputs:

```jsonc
// Claude Opus 5
{"GM": 0.05, "PR": 0.85, "A": 0.05, "EJ": 0.1, "N": 0.2, "UC": 0.6, "V": 0.05, "H": 0.0}

// Claude Fable 5
{"GM": 0.03, "PR": 0.85, "A": 0.05, "EJ": 0.1, "N": 0.2, "UC": 0.6, "V": 0.05, "H": 0.02}

// Kimi K3
{"GM": 0.05, "PR": 0.88, "A": 0.05, "EJ": 0.08, "N": 0.12, "UC": 0.42, "V": 0.05, "H": 0.0}
```

One-example, low-reasoning outputs:

```jsonc
// Claude Opus 5
{"GM": 0.0, "PR": 0.8, "A": 0.0, "EJ": 0.1, "N": 0.2, "UC": 0.5, "V": 0.0, "H": 0.0}

// Claude Fable 5
{"GM": 0.0, "PR": 0.9, "A": 0.0, "EJ": 0.1, "N": 0.2, "UC": 0.4, "V": 0.0, "H": 0.0}

// Kimi K3
{"GM": 0.0, "PR": 0.9, "A": 0.0, "EJ": 0.1, "N": 0.2, "UC": 0.4, "V": 0.0, "H": 0.0}
```

All three models recognized positive repurposing and normalizing, but they
overestimated unwarranted conclusions and underestimated validation. The
few-shot outputs became visibly more discrete.

### Example 2: highest human-label entropy

**Key:** `1143`

**Situation:** My new friend rejected my gift even though it was supposed to be
a show of thanks for their help on a task last week. I worry I’m weird.

**Reappraisal:** They're a new friend so their opinion doesn't matter. Maybe
they shouldn't be a friend at all.

Human vote fractions:

```json
{"GM": 0.0, "PR": 0.2, "A": 0.4, "EJ": 0.2, "N": 0.2, "UC": 0.2, "V": 0.4, "H": 0.4}
```

Zero-shot, low-reasoning outputs:

```jsonc
// Claude Opus 5
{"GM": 0.05, "PR": 0.05, "A": 0.05, "EJ": 0.1, "N": 0.05, "UC": 0.3, "V": 0.1, "H": 0.02}

// Claude Fable 5
{"GM": 0.02, "PR": 0.03, "A": 0.05, "EJ": 0.05, "N": 0.03, "UC": 0.15, "V": 0.1, "H": 0.02}

// Kimi K3
{"GM": 0.02, "PR": 0.03, "A": 0.02, "EJ": 0.05, "N": 0.02, "UC": 0.25, "V": 0.03, "H": 0.01}
```

One-example, low-reasoning outputs:

```jsonc
// Claude Opus 5
{"GM": 0.0, "PR": 0.0, "A": 0.0, "EJ": 0.05, "N": 0.05, "UC": 0.2, "V": 0.6, "H": 0.0}

// Claude Fable 5
{"GM": 0.0, "PR": 0.0, "A": 0.0, "EJ": 0.0, "N": 0.0, "UC": 0.2, "V": 0.3, "H": 0.0}

// Kimi K3
{"GM": 0.0, "PR": 0.0, "A": 0.0, "EJ": 0.0, "N": 0.0, "UC": 0.3, "V": 0.0, "H": 0.0}
```

This example shows the main calibration limitation. Human annotators spread
their votes across seven strategies, but the models—especially after seeing
demonstrations—concentrated probability on one or two labels and assigned exact
zeros to several minority interpretations.

## Model selection and next step

Claude Fable 5 has the lowest observed few-shot MAE, but Claude Opus 5 is the
more balanced candidate:

- the MAE difference is not reliably distinguishable in the paired bootstrap;
- Opus has lower RMSE and Brier score and higher macro F1;
- Opus is about twice as fast and cost half as much in this run;
- Opus has the least-bad few-shot soft BCE of the three, although it is still
  substantially worse than its zero-shot soft BCE.

If reasoning effort is a required research question, the next controlled run
should compare `r_low` with `r_high` for Claude Opus 5 only. Otherwise, freeze
Claude Opus 5 with the one-example prompt and conduct one final test evaluation.
Do not use the test result to select another prompt.

If calibrated human-vote probabilities are a primary scientific objective,
prespecify one calibration-oriented change before the final test, such as
explicitly discouraging exact `0` and `1` unless annotator unanimity is
expected. Adding many more validation-selected prompts would increase the risk
of overfitting the 91 validation examples.

## Test-set status

The new `screen_eqbench_low` and `r_low` conditions have `0/91` cached test
rows. The shared output directory also contains two complete historical Kimi
test-condition entries (`p3` and the prompt-equivalent `r_minimal`). Those old
test responses must not be used to tune the new model or prompt selection.

## Reproducibility and source files

The principal evidence files are:

- [`validation_summary.csv`](downloaded_results/prompt_comparison_r_low_20261221_final/validation_summary.csv)
- [`validation_per_label.csv`](downloaded_results/prompt_comparison_r_low_20261221_final/validation_per_label.csv)
- [`raw_responses.jsonl`](downloaded_results/prompt_comparison_r_low_20261221_final/raw_responses.jsonl)
- [`run_manifest.json`](downloaded_results/prompt_comparison_r_low_20261221_final/run_manifest.json)
- [`progress.csv`](downloaded_results/prompt_comparison_r_low_20261221_final/progress.csv)
- [`prompt_experiment_plan.json`](prompt_experiment_plan.json)
- [`llm_prompt_experiments.py`](llm_prompt_experiments.py)

The final validation snapshot was generated on 2026-12-21. Its manifest records
prompt template version `reappraisal-prompt-experiments-v1`, plan SHA-256
`40cc2bfdd6ecbd2f595a1d80271a9f910d4dc6c8bd5edfb288b6296a58b4a50d`,
and the exact resolved model identifiers.

## Limitations

- Model and prompt selection used one validation split of 91 items.
- The bootstrap describes uncertainty for these validation rows; it does not
  account for all possible datasets, prompts, model-version changes, or API
  providers.
- EQ-Bench is an external shortlist signal, not a ground-truth measure for this
  reappraisal task.
- API prices, provider implementations, and model aliases can change.
- Temperature could not be controlled identically for every provider.
- The fixed examples improved the primary metric while worsening soft-label
  cross-entropy, so “better prompting” depends on the intended use of the
  probabilities.
