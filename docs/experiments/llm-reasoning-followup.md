# LLM reasoning: does asking the model to think more improve predictions?

> **Prompt and output reference:** [Exact zero-shot and few-shot prompt templates, all eight training demonstrations, all ablation instructions and cached JSON answers](../../Code/LLM/LLM_PROMPTING_EXPERIMENTS.md#the-actual-classification-prompts). See also the [real model outputs for binary, evidence and per-label modes](../../Code/LLM/LLM_PROMPTING_EXPERIMENTS.md#example-3-what-different-output-modes-actually-returned).


Updated 23 December 2026, based on the latest recovered local results.

## What the experiment actually does

A hosted LLM gets instructions, the eight strategy definitions, eight demonstrations (one selected from the training split for each strategy) and an item to classify. Each demonstration includes the human vote fractions for all eight labels. The LLM returns a JSON object with eight numbers from 0 to 1, estimating the share of annotators who would mark each strategy.

For example, the actual system prompt is:

> You are a careful psychological text annotation assistant.

The user prompt begins:

> You are annotating cognitive reappraisals for psychological research. Judge the reappraisal in relation to the situation. Do not judge whether the response is good advice.

Next come the definitions, output instructions, training demonstrations and the situation/reappraisal to annotate. The last instruction is to return only the requested JSON object. See the [prompt builder](../../Code/LLM/llm_prompt_experiments.py) for the full template.

The API's reasoning effort is a separate setting (minimal, low or high). It is not a request for a written explanation. We keep the classification prompt and examples fixed while changing that setting. The API request excludes returned hidden reasoning; we evaluate the final scores, not an imagined explanation of the model's thinking.

## Completed results

All rows below use the same 91 validation examples and eight labels. Majority macro F1 uses a fixed 0.5 score threshold. Recorded cost is the sum of successful requests for that condition, not a price quote.

| Model | Reasoning effort | MAE ↓ | Pearson ↑ | Majority F1 ↑ | Median latency | Recorded cost |
|---|---|---:|---:|---:|---:|---:|
| Kimi K3 | minimal | **0.136** | 0.668 | 0.673 | 1.69 s | $0.25 |
| Kimi K3 | low | 0.141 | 0.670 | 0.682 | 1.95 s | $0.38 |
| Kimi K3 | high | 0.140 | 0.665 | **0.695** | 2.99 s | $0.79 |
| Claude Opus 5 | low | 0.134 | 0.683 | 0.729 | 1.41 s | $1.16 |
| Claude Fable 5 | low | 0.133 | 0.690 | 0.699 | 2.88 s | $2.31 |

For Kimi, increasing reasoning improves fixed-threshold F1 but worsens probability error and increases cost and time. Minimal reasoning won on the main metric, MAE. Opus and Fable are stronger low-reasoning candidates than Kimi on MAE, but we do not yet know whether high reasoning helps either.

## What's missing?

| Model | Low reasoning | High reasoning |
|---|---:|---:|
| Claude Opus 5 | 91/91 | 10/91 |
| Claude Fable 5 | 91/91 | 10/91 |

The latest partial download includes completed smoke runs (10 items each); the full validation run was interrupted by API authentication and then a per-key spending limit (HTTP 401 and 403). The remaining 81 requests per model (162 total successful joint requests) are needed before the paired high-versus-low analysis can be completed. We do **not** report MAE or F1 from incomplete high-reasoning runs as comparable results.

Separately, Opus 5.5, GPT-5.5 and Muse Wonder still need the same one-example, low-reasoning condition (all six have finished the zero-shot screen). No new Claude test results are present. The two Kimi test-summary lines are aliases of the same prompt and predictions, not independent test experiments.

## Real classification examples

The examples describe experiment inputs in paraphrased form to avoid reproducing participant text. The numeric scores are actual saved predictions, with no made-up model reasoning.

### Example 1: why definitions matter

A person worries about being excluded from a friend's gathering. The response interprets the friend's public photos as a sign of security in the friendship. Compare Kimi under different prompt conditions on this validation item.

| Strategy | Human score | Names only, zero-shot | Definitions, zero-shot | Definitions + examples, minimal reasoning |
|---|---:|---:|---:|---:|
| PR | 0.60 | 0.85 | 0.88 | 1.00 |
| EJ | 0.00 | 0.55 | 0.08 | 0.00 |
| N | 0.20 | 0.15 | 0.30 | 0.20 |
| UC | 0.00 | 0.75 | 0.60 | 0.30 |
| V | 0.40 | 0.10 | 0.08 | 0.00 |

Definitions helped reduce the incorrect external justification estimate; demonstrations further reduced the unwarranted conclusions estimate. But validation is still underestimated, and positive repurposing is overestimated.

For this same item, the actual eight-score output from Kimi's minimal-reasoning condition was:

```json
{"GM":0.0,"PR":1.0,"A":0.0,"EJ":0.0,"N":0.2,"UC":0.3,"V":0.0,"H":0.0}
```

With high reasoning, PR fell to 0.9 and UC rose to 0.4. More reasoning is not automatically more accurate.

### Example 2: the same prompt on three models

A friend declines a thank-you gift. The response suggests they helped out of friendship and may feel uncomfortable accepting a reward.

| Strategy | Human score | Kimi low | Opus low | Fable low |
|---|---:|---:|---:|---:|
| PR | 0.80 | 0.90 | 0.90 | 0.90 |
| EJ | 0.20 | 0.80 | 0.40 | 0.50 |
| N | 0.00 | 0.30 | 0.10 | 0.00 |
| UC | 0.00 | 0.50 | 0.30 | 0.20 |
| V | 0.20 | 0.00 | 0.00 | 0.00 |

Opus and Fable are closer to the annotators on several labels in this example. All three overestimate positive repurposing and miss validation. These deliberately selected examples illustrate errors; they are not representative estimates of model performance. Use the complete validation scores above for ranking.

## Next steps

Resume the cached Claude runs with a working API key and sufficient authorized budget, then run the paired analysis. The launcher is validation-only and never scores the test set. Complete the other three low-reasoning models before declaring a full shortlist winner, and reserve fresh data for final confirmation.

- [Partial progress audit](../../Code/LLM/downloaded_results/opus_fable_reasoning_followup_20261221_partial/progress.csv)
- [Completed validation metrics](../../Code/LLM/downloaded_results/opus_fable_reasoning_followup_20261221_partial/validation_summary.csv)
- [Reasoning follow-up launcher](../../Code/LLM/run_opus_fable_reasoning_followup.sh)
- [Paired analysis script](../../Code/LLM/analyze_reasoning_followup.py)
- [Full prompt comparison and model screen](eqbench-model-screen.md)
- [Kimi's prompt ablation](kimi-few-shot.md)
