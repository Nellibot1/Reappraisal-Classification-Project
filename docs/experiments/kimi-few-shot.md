# Kimi K3 few-shot prompting: strong results without training

## In one sentence

Kimi K3 receives the eight strategy definitions plus one training example per strategy and returns all eight probabilities in a single call, without updating the model's weights.

## What it does

The prompt contains:

1. the situation and reappraisal to classify;
2. plain-language definitions of the eight labels;
3. eight demonstrations selected only from the training split; and
4. a structured output format for eight probabilities.

Prompt choice and decision thresholds were selected on the 91-item validation split. The chosen prompt was then used once on the untouched 91-item test split.

## Results

| Split | Macro MAE ↓ | Mean Pearson ↑ | Majority macro F1 ↑ |
|---|---:|---:|---:|
| Validation | 0.136 | 0.668 | 0.673 |
| Test | **0.126** | **0.664** | **0.586** |

On the same fixed test split, this is better than the original RoBERTa comparison run on both macro MAE (`0.133`) and majority macro F1 (`0.515`). It required no task-specific training.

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
- It is easy to repeat with another model, making it a useful external baseline for supervised classifiers.

## A failure example

The overall score hides clear mistakes. For this response:

> “Your friend found it funny that you couldn't make a very good meal at your first cooking attempt. He must think you're pretty silly.”

humans assigned humor `0.8`, positive repurposing `0.6`, and validation `0.2`. Kimi predicted humor `0.1`, positive repurposing `0.0`, and validation `0.9`. This is a reminder that a fluent general model can still read the emotional function of a sentence very differently from the annotators.

## Limitations and next test

The test result comes from one 91-item split. The model may also change behind a hosted API unless the exact version is pinned. The next important test is to score all 606 items and evaluate the frozen prompt under five-fold and LOSO threshold selection, matching the transformer protocols.

## Evidence

- [Test summary](../../server-results-2026-12-20/llm-prompt-experiments/test_summary.csv)
- [Validation prompt comparison](../../server-results-2026-12-20/llm-prompt-experiments/validation_summary.csv)
- [Chosen prompt's test predictions](../../server-results-2026-12-20/llm-prompt-experiments/test_predictions/kimi_k3__p3_definitions_one_direct_joint.csv)
- [Run manifest](../../server-results-2026-12-20/llm-prompt-experiments/run_manifest.json)
- [Reproducible runner guide](../../Code/LLM/README.md)
