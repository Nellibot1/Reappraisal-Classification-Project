# LLM model comparison: zero-shot and few-shot prompting

> **Prompt and output reference:** [Exact zero-shot and few-shot prompt templates, all eight training demonstrations, all ablation instructions and cached JSON answers](../../Code/LLM/LLM_PROMPTING_EXPERIMENTS.md#the-actual-classification-prompts). See also the [real model outputs for binary, evidence and per-label modes](../../Code/LLM/LLM_PROMPTING_EXPERIMENTS.md#example-3-what-different-output-modes-actually-returned).


## Main findings

When all six EQ-Bench candidates receive the same zero-shot prompt, **Claude Opus 5 performs best overall**. In the common one-example comparison completed for the top three candidates, Claude Fable 5 has the lowest observed MAE, while Opus is statistically tied on MAE and stronger on most secondary and operational measures.

All candidates are compared on the same validation items in each completed prompt condition. A separately selected Kimi configuration was evaluated on the fixed test set; no matching test runs exist for the other shortlisted models.

## What was held constant

All six models classified the same 91 validation responses using:

- the same eight strategy definitions;
- zero examples;
- all eight probability outputs in one call;
- low reasoning effort;
- one sample per item; and
- a nominal temperature of `0.0` where the provider accepted that parameter.

The primary selection metric is macro MAE against human vote fractions. Lower is better. Validation macro F1 uses the ordinary `0.5` threshold; it is not an untouched test result.

## What the model actually sees and returns

The [complete few-shot prompt and all eight training demonstrations](llm-prompt-examples.md) show exactly where the examples are inserted. The instruction text and human annotation vectors are unchanged; participant text is summarized in the shareable guide. The local companion contains the verbatim rendered prompt.

For example, the model sees one demonstration showing growth mindset with a human vote fraction of 1.0, positive repurposing of 0.2, and all other scores zero. The same prompt contains seven additional annotated demonstrations. It then classifies a new response using the same eight-score JSON format.

The [saved answer comparison](llm-prompt-examples.md#actual-saved-answers-from-every-completed-model) contains the complete outputs from **all six zero-shot models** and **all three completed few-shot models** on the same two validation items, with item-level MAE. This makes it possible to see precisely which strategies each model over- or underestimates.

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

## Historical test result and comparability

Kimi's historical `minimal`-reasoning prompt improves validation macro MAE from `0.154` in the common EQ-Bench screen to `0.136`, and its untouched test MAE is `0.126`. Under the fully comparable `low`-reasoning condition, however, Kimi's validation MAE is `0.141`.

| Configuration | Split | MAE ↓ | Pearson ↑ | Macro F1 ↑ |
|---|---|---:|---:|---:|
| Claude Opus 5, common zero-shot screen | Validation | 0.147 | 0.687 | **0.708** |
| Kimi K3, common zero-shot screen | Validation | 0.154 | 0.658 | 0.683 |
| Kimi K3, one example + low reasoning | Validation | 0.141 | 0.670 | 0.682 |
| Kimi K3, one example + minimal reasoning | Validation | **0.136** | 0.668 | 0.673 |
| Kimi K3, selected prompt | Untouched test | **0.126** | 0.664 | 0.586 |

The last row cannot be compared directly with validation rows. It is a useful historical held-out result, not evidence that Kimi is the best underlying model.

## Detailed per-strategy comparison

Each row uses the same 91 validation items. A lower MAE means the model more closely matches the human vote fraction for that particular strategy. F1 uses majority-positive human annotations and a fixed score cutoff of 0.5. Rare strategies have very small support, so their F1 is especially unstable.

### Zero-shot MAE ↓ by strategy

| Strategy (majority support) | Claude Opus 5 | Claude Fable 5 | Kimi K3 | Claude Opus 5.5 | GPT-5.5 | Muse Wonder |
|---|---:|---:|---:|---:|---:|---:|
| GM (17) | 0.122 | 0.126 | 0.109 | 0.117 | **0.102** | 0.112 |
| PR (46) | 0.229 | 0.227 | 0.245 | **0.225** | 0.232 | 0.278 |
| A (1) | **0.070** | 0.096 | 0.075 | 0.112 | 0.113 | 0.088 |
| EJ (23) | 0.188 | 0.204 | **0.170** | 0.185 | 0.203 | 0.203 |
| N (18) | **0.150** | 0.154 | 0.158 | 0.183 | 0.178 | 0.180 |
| UC (14) | 0.234 | **0.219** | 0.266 | 0.266 | 0.335 | 0.300 |
| V (9) | **0.136** | 0.139 | 0.158 | 0.143 | 0.151 | 0.161 |
| H (4) | 0.046 | 0.062 | 0.049 | 0.059 | **0.040** | 0.047 |

### Zero-shot F1 ↑ by strategy

| Strategy (majority support) | Claude Opus 5 | Claude Fable 5 | Kimi K3 | Claude Opus 5.5 | GPT-5.5 | Muse Wonder |
|---|---:|---:|---:|---:|---:|---:|
| GM (17) | 0.786 | 0.786 | **0.867** | 0.741 | **0.867** | 0.828 |
| PR (46) | 0.775 | **0.786** | 0.768 | 0.768 | 0.785 | 0.769 |
| A (1) | **1.000** | 0.333 | **1.000** | 0.667 | 0.667 | 0.500 |
| EJ (23) | 0.500 | 0.545 | **0.596** | 0.450 | 0.500 | 0.390 |
| N (18) | **0.812** | 0.800 | 0.743 | 0.765 | 0.700 | 0.739 |
| UC (14) | 0.400 | **0.500** | 0.423 | 0.431 | 0.424 | 0.400 |
| V (9) | 0.533 | 0.533 | 0.500 | **0.667** | 0.632 | 0.500 |
| H (4) | 0.857 | **1.000** | 0.571 | 0.857 | 0.857 | 0.857 |

### Few-shot MAE ↓ by strategy

| Strategy (majority support) | Claude Opus 5 | Claude Fable 5 | Kimi K3 |
|---|---:|---:|---:|
| GM (17) | **0.095** | 0.133 | 0.097 |
| PR (46) | 0.220 | **0.206** | 0.222 |
| A (1) | **0.050** | **0.050** | 0.052 |
| EJ (23) | **0.186** | 0.196 | 0.188 |
| N (18) | **0.133** | 0.133 | 0.144 |
| UC (14) | 0.205 | **0.173** | 0.226 |
| V (9) | 0.144 | **0.130** | 0.157 |
| H (4) | 0.044 | **0.044** | 0.044 |

### Few-shot F1 ↑ by strategy

| Strategy (majority support) | Claude Opus 5 | Claude Fable 5 | Kimi K3 |
|---|---:|---:|---:|
| GM (17) | 0.786 | 0.741 | **0.828** |
| PR (46) | 0.777 | 0.787 | **0.788** |
| A (1) | **1.000** | 0.667 | 0.500 |
| EJ (23) | 0.478 | 0.566 | **0.593** |
| N (18) | **0.872** | 0.800 | 0.780 |
| UC (14) | 0.432 | 0.467 | **0.512** |
| V (9) | 0.632 | **0.706** | 0.600 |
| H (4) | **0.857** | **0.857** | **0.857** |

The tables separate the two questions: how well a prediction matches human agreement and how well the model makes a majority decision. The average over labels can hide a model that excels at growth mindset but struggles with humor, validation or aberration. Look at both tables before choosing a model for a particular label.

## Direct model-to-model comparisons

For each pair we compare errors on exactly the same 91 items. For each item we average absolute error over the eight strategies. Subtract the second model’s error from the first; negative means the first is closer to human ratings. Resample those paired items 10,000 times (seed 42) to estimate the 95% percentile interval. This is an exploratory item-bootstrap comparison, not a significance ranking adjusted for multiple comparisons or a guarantee of performance on new situations.

### Zero-shot

| Model pair | MAE difference (first − second) | 95% interval | Lower observed error with interval excluding 0 |
|---|---:|---:|---:|
| Opus 5 vs Fable 5 | -0.0066 | -0.0127 to -0.0005 | Opus 5 |
| Opus 5 vs Kimi K3 | -0.0069 | -0.0149 to +0.0010 | Unresolved |
| Opus 5 vs Opus 5.5 | -0.0142 | -0.0203 to -0.0083 | Opus 5 |
| Opus 5 vs GPT-5.5 | -0.0225 | -0.0314 to -0.0135 | Opus 5 |
| Opus 5 vs Muse Wonder | -0.0243 | -0.0328 to -0.0158 | Opus 5 |
| Fable 5 vs Kimi K3 | -0.0003 | -0.0075 to +0.0068 | Unresolved |
| Fable 5 vs Opus 5.5 | -0.0076 | -0.0129 to -0.0023 | Fable 5 |
| Fable 5 vs GPT-5.5 | -0.0159 | -0.0235 to -0.0083 | Fable 5 |
| Fable 5 vs Muse Wonder | -0.0177 | -0.0260 to -0.0095 | Fable 5 |
| Kimi K3 vs Opus 5.5 | -0.0074 | -0.0144 to -0.0003 | Kimi K3 |
| Kimi K3 vs GPT-5.5 | -0.0156 | -0.0224 to -0.0085 | Kimi K3 |
| Kimi K3 vs Muse Wonder | -0.0174 | -0.0246 to -0.0105 | Kimi K3 |
| Opus 5.5 vs GPT-5.5 | -0.0083 | -0.0152 to -0.0013 | Opus 5.5 |
| Opus 5.5 vs Muse Wonder | -0.0101 | -0.0169 to -0.0033 | Opus 5.5 |
| GPT-5.5 vs Muse Wonder | -0.0018 | -0.0096 to +0.0057 | Unresolved |

### Few-shot

| Model pair | MAE difference (first − second) | 95% interval | Lower observed error with interval excluding 0 |
|---|---:|---:|---:|
| Opus 5 vs Fable 5 | +0.0013 | -0.0057 to +0.0084 | Unresolved |
| Opus 5 vs Kimi K3 | -0.0069 | -0.0144 to +0.0008 | Unresolved |
| Fable 5 vs Kimi K3 | -0.0082 | -0.0168 to +0.0005 | Unresolved |

**How to read the pairwise results:** Opus 5 has lower zero-shot MAE than every other model with unadjusted intervals excluding zero. Fable and Kimi are not clearly separated in zero-shot; GPT-5.5 and Muse Wonder also overlap. With the common few-shot prompt, all three pairwise MAE intervals include zero. Their point estimates differ, but these 91 responses do not establish any of the three as reliably superior on MAE. Opus still has the best observed F1 and fastest latency in that condition, while Kimi has the lowest recorded cost.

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

The raw cache, re-evaluated offline, contains 91/91 Opus 5 and 30/91 Fable 5 high-reasoning validation items. Opus high reasoning did not improve MAE reliably (0.1378 versus 0.1344 at low). Only Fable requires additional requests. Read the [reasoning follow-up guide](llm-reasoning-followup.md) for the actual prompt structure, saved model outputs, and interruption details.
