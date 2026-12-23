# Prompt design experiments: definitions, examples and output format

> **Prompt and output reference:** [Exact zero-shot and few-shot prompt templates, all eight training demonstrations, all ablation instructions and cached JSON answers](../../Code/LLM/LLM_PROMPTING_EXPERIMENTS.md#the-actual-classification-prompts). See also the [real model outputs for binary, evidence and per-label modes](../../Code/LLM/LLM_PROMPTING_EXPERIMENTS.md#example-3-what-different-output-modes-actually-returned).


## In one sentence

Kimi K3 receives the eight strategy definitions plus one training example per strategy and returns all eight probabilities in a single call, without updating the model's weights.

## What it does

The prompt contains:

1. the situation and reappraisal to classify;
2. plain-language definitions of the eight labels;
3. eight demonstrations selected only from the training split; and
4. a structured output format for eight probabilities.

Prompt choice and decision thresholds were selected on the 91-item validation split. The chosen prompt was then used once on the untouched 91-item test split.

## How the few-shot prompt looks

[Read the complete rendered few-shot message with all eight demonstrations and actual JSON answers across models](llm-prompt-examples.md). The full verbatim participant inputs are in the linked local-only companion. Here is a smaller worked excerpt from the same prompt.

The exact instructions request “eight independent probabilities in [0, 1]”
and specify that each is the probability that a trained annotator would
mark a strategy present. Immediately before the test item, the selected
prompt includes eight demonstrations in this format:

```text
DEMONSTRATION FOR GM (positive):
SITUATION: [original training situation]
REAPPRAISAL: [original training reappraisal]
HUMAN ANNOTATION: {"GM": 1.0, "PR": 0.2, "A": 0.0, "EJ": 0.0, "N": 0.0, "UC": 0.0, "V": 0.0, "H": 0.0}
```

This is the actual annotation vector of training key 723, with input text
redacted. It frames workplace discipline as an opportunity for growth.
Each demonstration provides the entire vector, not just its selected label.

On validation key 1434 (a friend's public photos reinterpreted as security
in the friendship), the selected Kimi prompt actually returned:

```json
{"GM": 0.0, "PR": 1.0, "A": 0.0, "EJ": 0.0, "N": 0.2, "UC": 0.3, "V": 0.0, "H": 0.0}
```

Human annotations were PR 0.6, N 0.2, V 0.4 and zero for the other five
labels. Thus Kimi detected the main strategy but missed validation and
overestimated PR and UC. See the [full prompt and exact demonstration pool](../../Code/LLM/LLM_PROMPTING_EXPERIMENTS.md#the-actual-classification-prompts)
for all eight examples and alternate schemas.

## Results

| Split | Macro MAE ↓ | Mean Pearson ↑ | Majority macro F1 ↑ |
|---|---:|---:|---:|
| Validation | 0.136 | 0.668 | 0.673 |
| Test | **0.126** | **0.664** | **0.586** |

On the same fixed test split, this is better than the original RoBERTa comparison run on both macro MAE (`0.133`) and majority macro F1 (`0.515`). It required no task-specific training.

## Comparison with other models

The model comparison uses identical prompts and validation items. A separately selected configuration has a held-out test result; the other shortlisted models have not been tested on an equivalent new test set.

The common one-example comparison is shown here, alongside selected alternative settings. See the [complete six-model leaderboard](eqbench-model-screen.md) for all zero-shot models and every pairwise comparison.

| Model and prompt | Validation MAE ↓ | Pearson ↑ | Macro F1 ↑ |
|---|---:|---:|---:|
| Claude Opus 5, common zero-shot screen | **0.147** | **0.687** | **0.708** |
| Kimi K3, common zero-shot screen | 0.154 | 0.658 | 0.683 |
| Claude Fable 5, one example + low reasoning | **0.133** | **0.690** | 0.699 |
| Claude Opus 5, one example + low reasoning | 0.134 | 0.683 | **0.729** |
| Kimi K3, one example + low reasoning | 0.141 | 0.670 | 0.682 |
| Kimi K3, one example + minimal reasoning | 0.136 | 0.668 | 0.673 |

The common `low`-reasoning result is the fair comparison. Fable has the lowest observed MAE, while Opus is essentially tied on MAE and stronger on most secondary metrics, latency, and cost. Kimi's lower `0.136` result changes both the model and reasoning setting, so it should not be used to rank the models. See the [complete six-model EQ-Bench comparison](eqbench-model-screen.md).

## What the prompt experiments taught us

| Prompt choice on validation | Macro MAE ↓ | What it suggests |
|---|---:|---|
| Definitions + one example per strategy | **0.136** | Best tested Kimi probability prompt |
| Definitions, zero-shot | 0.158 | Examples add useful task-specific guidance |
| Label names + one example | 0.188 | Definitions matter more than names alone |
| Hard binary output | 0.183 | Probabilities preserve useful uncertainty |
| One label per call | 0.289 | Eight separate calls were worse and costlier |

Increasing hidden reasoning from minimal to high did not improve the primary metric: validation MAE moved from `0.136` to `0.140`, median latency rose from `1.69` to `2.99` seconds, and recorded cost for the 91 rows rose from about `$0.25` to `$0.79`.

## Why it is promising

- It performs strongly without GPU training.
- The prompt is simple: definitions, a small demonstration set, and direct probabilities.
- It is easy to repeat the same prompt with other models, allowing a controlled comparison with supervised classifiers.

## A failure example

The overall score hides clear mistakes. For this response:

> Summary: a friend found someone’s first attempt at cooking amusing, and the response suggests the friend thinks the person is silly.

humans assigned humor `0.8`, positive repurposing `0.6`, and validation `0.2`. Kimi predicted humor `0.1`, positive repurposing `0.0`, and validation `0.9`. This is a reminder that a fluent general model can still read the emotional function of a sentence very differently from the annotators.

## Limitations and next test

The test result comes from one 91-item split. The model may also change behind a hosted API unless the exact version is pinned. The common one-example prompt still needs to be run on Claude Opus 5.5, GPT-5.5, and Muse Wonder. A final winner should then be evaluated on new data or under a nested full-dataset protocol rather than selected using the already-inspected test split.

## Evidence

- [Test summary](../../server-results-2026-12-20/llm-prompt-experiments/test_summary.csv)
- [Validation prompt comparison](../../server-results-2026-12-20/llm-prompt-experiments/validation_summary.csv)
- [Chosen prompt's test predictions](../../server-results-2026-12-20/llm-prompt-experiments/test_predictions/kimi_k3__p3_definitions_one_direct_joint.csv)
- [Run manifest](../../server-results-2026-12-20/llm-prompt-experiments/run_manifest.json)
- [Common one-example comparison](../../Code/LLM/downloaded_results/prompt_comparison_r_low_20261221_final/validation_summary.csv)
- [Reproducible runner guide](../../Code/LLM/README.md)

For side-by-side examples of actual prediction scores under different prompts and reasoning settings, see the [LLM reasoning follow-up guide](llm-reasoning-followup.md).
