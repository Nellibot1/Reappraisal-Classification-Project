# Conventional RoBERTa: the strongest supervised reference

## In one sentence

This experiment fine-tunes one RoBERTa Large model to predict all eight strategy scores at once, then averages three independently trained models to make the result less dependent on a lucky random start.

## What it does

The model reads the situation and reappraisal together and returns eight numbers between 0 and 1. Each number estimates the share of annotators who would select that strategy. A validation set is used to turn those scores into yes/no majority predictions; the test fold remains untouched until evaluation.

The experiment uses two complementary tests:

- **Five-fold out-of-fold (OOF):** every one of the 606 responses is tested once, while the other folds contain responses to the same six situations.
- **Leave-one-situation-out (LOSO):** all responses to one situation are withheld together, so the model must handle a situation it never saw during training.

Each fold averages training seeds 7, 13, and 42.

## Results

| Evaluation | Macro MAE ↓ | Mean Pearson ↑ | Majority macro F1 ↑ |
|---|---:|---:|---:|
| Five-fold OOF | **0.136** | **0.620** | **0.549** |
| LOSO unseen situation | **0.148** | **0.522** | **0.481** |

This is the best completed supervised setup in the new full-dataset comparison. It also beats the label-aware version under both evaluation designs.

## Why it is promising

- It has the strongest overall probability estimates among the new approaches tested across all 606 items.
- The three-seed ensemble reduces reliance on one random initialization.
- The five-fold and LOSO protocols answer different questions, so the model's strong in-domain result is not mistaken for equally strong transfer to new situations.

## What keeps the result honest

The LOSO score is lower than the five-fold score. That drop shows that the model still learns situation-specific cues. The rarest label, `A` (aberration), is also difficult: its five-fold majority F1 is only `0.267` with 11 positive examples.

A concrete example shows both the model's strength and the task's ambiguity. For the response:

> “All people should be free to spend time with whoever they want … I would accept it as natural and see it as a growing experience.”

the human normalizing score was `1.0`; conventional RoBERTa predicted `0.80`. The label-aware alternative predicted `0.60` and also overpredicted external justification (`0.41` for a human score of `0.0`). Explicit label definitions therefore did not automatically make the model more precise.

## Best next step

Use this model as the supervised reference for future work. Any new architecture should first beat it in five-fold OOF and then show that the gain survives LOSO. More varied situations are likely to help more than additional runs on the same six situations.

## Evidence

- [Five-fold metrics](../../server-results-2026-12-17/Code/BERT_models/experiments/conventional_roberta/multilabel_5fold/FacebookAI__roberta-large/binomial_nll/oof_seed_ensemble_metrics.json)
- [Five-fold predictions](../../server-results-2026-12-17/Code/BERT_models/experiments/conventional_roberta/multilabel_5fold/FacebookAI__roberta-large/binomial_nll/oof_seed_ensemble_predictions.csv)
- [LOSO metrics](../../server-results-2026-12-20/conventional-roberta-loso/FacebookAI__roberta-large/binomial_nll/oof_seed_ensemble_metrics.json)
- [LOSO predictions](../../server-results-2026-12-20/conventional-roberta-loso/FacebookAI__roberta-large/binomial_nll/oof_seed_ensemble_predictions.csv)
