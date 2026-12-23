# EQ-Bench model screen: Opus is the balanced candidate

> **Prompt and output reference:** [Exact zero-shot and few-shot prompt templates, all eight training demonstrations, all ablation instructions and cached JSON answers](../../Code/LLM/LLM_PROMPTING_EXPERIMENTS.md#the-actual-classification-prompts). See also the [real model outputs for binary, evidence and per-label modes](../../Code/LLM/LLM_PROMPTING_EXPERIMENTS.md#example-3-what-different-output-modes-actually-returned).


## Direct answer

**Kimi K3 is not the current validation leader.** When all six EQ-Bench candidates receive the same zero-shot prompt, **Claude Opus 5 performs best overall**. In the common one-example comparison completed for the top three candidates, Claude Fable 5 has the lowest observed MAE, while Opus is statistically tied on MAE and stronger on most secondary and operational measures.

Kimi remains useful because it is the only shortlisted LLM with a historical untouched test result. That result cannot establish model superiority because the comparable Claude conditions were never run on a clean test set.

## What was held constant

All six models classified the same 91 validation responses using:

- the same eight strategy definitions;
- zero examples;
- all eight probability outputs in one call;
- low reasoning effort;
- one sample per item; and
- a nominal temperature of `0.0` where the provider accepted that parameter.

The primary selection metric is macro MAE against human vote fractions. Lower is better. Validation macro F1 uses the ordinary `0.5` threshold; it is not an untouched test result.

## Example of the common zero-shot model response

The prompt's exact opening is:

```text
You are annotating cognitive reappraisals for psychological research. Judge the reappraisal in relation to the situation. Do not judge whether the response is good advice.
```

It then lists eight definitions, requests independent probabilities, and
supplies a situation and its reappraisal. For the first frozen validation
item (key 1434), Claude Opus 5 and Kimi K3 gave these actual zero-shot answers:

```jsonc
// Claude Opus 5
{"GM": 0.05, "PR": 0.85, "A": 0.05, "EJ": 0.1, "N": 0.2, "UC": 0.6, "V": 0.05, "H": 0.0}

// Kimi K3
{"GM": 0.05, "PR": 0.88, "A": 0.05, "EJ": 0.08, "N": 0.12, "UC": 0.42, "V": 0.05, "H": 0.0}
```

The input concerns a friend posting photos from a gathering; the reappraisal
suggests those public photos indicate security in the friendship. Humans
assigned PR 0.6, N 0.2, V 0.4 and zero elsewhere. Both models noticed PR but
overestimated UC and underestimated V. This is one saved example, not a
ranking based on a single item. See the [literal full prompt](../../Code/LLM/LLM_PROMPTING_EXPERIMENTS.md#the-actual-classification-prompts)
and [more cached outputs](../../Code/LLM/LLM_PROMPTING_EXPERIMENTS.md#real-model-output-examples).

## Complete six-model results

| Rank by MAE | Model | OpenRouter model ID | MAE ↓ | RMSE ↓ | Pearson ↑ | Avg. precision ↑ | Brier ↓ | Macro F1 ↑ | Median latency | Recorded cost |
|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | **Claude Opus 5** | `anthropic/claude-opus-5` | **0.147** | **0.203** | **0.687** | 0.746 | **0.088** | **0.708** | **1.49 s** | $0.43 |
| 2 | Claude Fable 5 | `anthropic/claude-fable-5` | 0.153 | 0.208 | 0.675 | 0.769 | 0.090 | 0.660 | 2.22 s | $0.86 |
| 3 | Kimi K3 | `moonshotai/kimi-k3` | 0.154 | 0.214 | 0.658 | 0.736 | 0.094 | 0.683 | 2.24 s | $0.44 |
| 4 | Claude Opus 5.5 | `anthropic/claude-opus-5.5` | 0.161 | 0.212 | 0.662 | **0.776** | 0.095 | 0.668 | 1.64 s | **$0.35** |
| 5 | GPT-5.5 | `openai/gpt-5.5` | 0.169 | 0.231 | 0.648 | 0.764 | 0.110 | 0.679 | 2.88 s | $0.64 |
| 6 | Muse Wonder | `meta/muse-wonder` | 0.171 | 0.233 | 0.655 | 0.737 | 0.109 | 0.623 | 2.97 s | $1.23 |

Costs are the recorded totals for 91 validation calls and can change with provider pricing. Latency is the median observed response time, not a guaranteed service level.

### Secondary aggregate metrics

| Model | Spearman ↑ | Soft BCE ↓ | Micro F1 ↑ | Hamming loss ↓ |
|---|---:|---:|---:|---:|
| Claude Opus 5 | **0.548** | 0.428 | 0.671 | **0.126** |
| Claude Fable 5 | 0.536 | 0.420 | **0.686** | 0.130 |
| Kimi K3 | 0.525 | 0.457 | 0.671 | 0.136 |
| Claude Opus 5.5 | 0.536 | **0.420** | 0.657 | 0.136 |
| GPT-5.5 | 0.525 | 0.496 | 0.654 | 0.154 |
| Muse Wonder | 0.519 | 0.459 | 0.639 | 0.158 |

Rounded values can hide very small differences. Claude Opus 5.5 has the lowest unrounded soft BCE (`0.419993`), narrowly ahead of Claude Fable 5 (`0.420087`).

## Operational comparison

| Model | Prompt tokens | Completion tokens | Total tokens | What stands out |
|---|---:|---:|---:|---|
| Claude Opus 5 | 52,741 | 6,552 | 59,293 | Fastest and strongest overall screen |
| Claude Fable 5 | 52,741 | 6,724 | 59,465 | Second-best MAE, but relatively expensive |
| Kimi K3 | 47,137 | 27,178 | 74,315 | Much longer outputs than the Claude models |
| Claude Opus 5.5 | 52,923 | 6,734 | 59,657 | Lowest recorded cost and highest average precision |
| GPT-5.5 | 35,031 | 15,451 | **50,482** | Fewest total tokens, but weaker MAE |
| Muse Wonder | 36,372 | 58,517 | 94,889 | Highest token use, latency, and cost in this screen |

## Different models are strong on different labels

The aggregate ranking hides label-specific differences:

- Claude Opus 5 has the lowest MAE for `A`, `N`, and `V`.
- Kimi K3 has the lowest MAE for `EJ`, the joint-highest F1 for `GM`, and the highest F1 for `EJ`.
- Claude Opus 5.5 has the lowest MAE for `PR` and the highest F1 for `V`.
- Claude Fable 5 has the lowest MAE for `UC` and the highest F1 for `PR`, `UC`, and `H`.
- GPT-5.5 has the lowest MAE for `GM` and `H`.
- Muse Wonder has the highest Pearson correlation for `N`, despite ranking last on overall MAE.

Rare-label F1 must be read very cautiously: this validation split contains only one majority-positive `A` example and four majority-positive `H` examples. A perfect `A` or `H` F1 can therefore reflect only a handful of decisions.

## Common one-example results for the leading three

The zero-shot prompt was extended with the same eight training-only demonstrations. Reasoning effort stayed at `low`, so this comparison changes the examples without also changing the reasoning setting.

| Rank by MAE | Model | MAE ↓ | RMSE ↓ | Pearson ↑ | Brier ↓ | Soft BCE ↓ | Macro F1 ↑ | Median latency | Recorded cost |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | Claude Fable 5 | **0.1332** | 0.2044 | **0.6900** | 0.0836 | 0.8831 | 0.6988 | 2.88 s | $2.31 |
| 2 | **Claude Opus 5** | 0.1344 | **0.1998** | 0.6829 | **0.0821** | **0.7546** | **0.7292** | **1.41 s** | $1.16 |
| 3 | Kimi K3 | 0.1413 | 0.2146 | 0.6696 | 0.0852 | 0.8604 | 0.6822 | 1.95 s | **$0.38** |

The prompt improved MAE relative to the common zero-shot condition for all three models. The 50,000-sample paired row-bootstrap intervals for the change exclude zero:

| Model | Zero-shot MAE | One-example MAE | Change | 95% bootstrap interval |
|---|---:|---:|---:|---:|
| Claude Opus 5 | 0.1469 | 0.1344 | -0.0125 | `-0.0191` to `-0.0058` |
| Claude Fable 5 | 0.1535 | 0.1332 | -0.0203 | `-0.0284` to `-0.0122` |
| Kimi K3 | 0.1538 | 0.1413 | -0.0124 | `-0.0217` to `-0.0031` |

Fable's `0.0013` advantage over Opus is not distinguishable with these 91 validation items: the interval for Opus minus Fable is `-0.0057` to `+0.0083`. Opus is therefore the more balanced current candidate because it has better RMSE, Brier score, macro F1, latency, cost, and the least-bad soft BCE.

The one-example prompt also makes all three models more confident, worsening soft-label BCE even as MAE improves. This is a real calibration tradeoff, not a uniform improvement.

## Why Kimi still matters

Kimi's historical `minimal`-reasoning prompt improves validation macro MAE from `0.154` in the common EQ-Bench screen to `0.136`, and its untouched test MAE is `0.126`. Under the fully comparable `low`-reasoning condition, however, Kimi's validation MAE is `0.141`.

| Configuration | Split | MAE ↓ | Pearson ↑ | Macro F1 ↑ |
|---|---|---:|---:|---:|
| Claude Opus 5, common zero-shot screen | Validation | 0.147 | 0.687 | **0.708** |
| Kimi K3, common zero-shot screen | Validation | 0.154 | 0.658 | 0.683 |
| Kimi K3, one example + low reasoning | Validation | 0.141 | 0.670 | 0.682 |
| Kimi K3, one example + minimal reasoning | Validation | **0.136** | 0.668 | 0.673 |
| Kimi K3, selected prompt | Untouched test | **0.126** | 0.664 | 0.586 |

The last row cannot be compared directly with validation rows. It is a useful historical held-out result, not evidence that Kimi is the best underlying model.

## What would settle the model ranking?

The common one-example experiment is complete for Opus 5, Fable 5, and Kimi K3. Run condition `r_low` on the remaining three models—Claude Opus 5.5, GPT-5.5, and Muse Wonder—using validation data only. Then compare all six with the same prompt, demonstration-pool hash, split, and primary metric.

After validation, evaluate one predeclared winner on genuinely new data or with a nested full-dataset protocol. Testing every candidate on the existing test split and selecting the winner afterward would turn the test set into another validation set; the historical Kimi test result has already been inspected.

Until that comparison exists, the defensible conclusions are:

1. **Best fair zero-shot model screen:** Claude Opus 5.
2. **Lowest observed common one-example MAE among the completed three:** Claude Fable 5.
3. **Best balanced one-example candidate:** Claude Opus 5.
4. **Only completed shortlisted-LLM test result:** the historical Kimi minimal-reasoning configuration.
5. **Best model across the entire six-model one-example shortlist:** not yet established.

## Evidence

- [Complete validation summary](../../Code/LLM/downloaded_results/eqbench_validation_20261220_final/validation_summary.csv)
- [Per-label validation metrics](../../Code/LLM/downloaded_results/eqbench_validation_20261220_final/validation_per_label.csv)
- [Validation predictions](../../Code/LLM/downloaded_results/eqbench_validation_20261220_final/validation_predictions/)
- [Run manifest](../../Code/LLM/downloaded_results/eqbench_validation_20261220_final/run_manifest.json)
- [Common one-example validation summary](../../Code/LLM/downloaded_results/prompt_comparison_r_low_20261221_final/validation_summary.csv)
- [Full prompting experiment report](../../Code/LLM/LLM_PROMPTING_EXPERIMENTS.md)
- [Prompt plan](../../Code/LLM/prompt_experiment_plan.json)
- [Kimi few-shot deep dive](kimi-few-shot.md)

## Reasoning follow-up

The latest recovered high-reasoning cache has 10 of 91 validation items for each of Claude Opus 5 and Claude Fable 5. The remaining rows are needed before comparing high and low reasoning. Read the [reasoning follow-up guide](llm-reasoning-followup.md) for the actual prompt structure, saved model outputs, and interruption details.
