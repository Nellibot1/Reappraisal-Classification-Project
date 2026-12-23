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

## How training and evaluation work, step by step

1. Join the situation with the reappraisal and tokenize the text (turn words into the encoder's numerical input).
2. Pass the text to pretrained RoBERTa Large. A prediction head produces eight scores; a sigmoid limits each to 0–1, so labels can overlap.
3. Use binomial negative log-likelihood to compare predicted probabilities with the number of positive and total human votes. For example, three positive votes out of five give a target fraction of 0.6. A prediction of 0.8 has absolute error 0.2.
4. Use an inner validation split for early stopping and a separate F1-based threshold for each label. Repeat with three training seeds and average the predicted probabilities, then freeze the ensemble decisions before scoring the held-out fold.
5. Collect the 606 held-out predictions exactly once per protocol. Five-fold tests responses to known situations; LOSO leaves all responses to one situation out of training.

Unlike a prompted LLM, RoBERTa learns by updating model weights, so it requires training rather than just an API request.

## Worked example: how the two encoders classify the same response

This is the actual saved five-fold held-out prediction for item 1434, which is also used in the [LLM output comparison](llm-prompt-examples.md#validation-item-1434). The response interprets a friend openly sharing gathering photos as confidence in the friendship. Both encoders were evaluated with the target item outside the training fold.

| Strategy | Human fraction | Conventional score | Label-aware score | Conventional fold threshold | Conventional majority decision (1/0) |
|---|---:|---:|---:|---:|---:|
| GM | 0.000 | 0.049 | 0.020 | 0.320 | 0 |
| PR | 0.600 | 0.707 | 0.611 | 0.430 | 1 |
| A | 0.000 | 0.027 | 0.043 | 0.080 | 0 |
| EJ | 0.000 | 0.166 | 0.122 | 0.280 | 0 |
| N | 0.200 | 0.162 | 0.182 | 0.390 | 0 |
| UC | 0.000 | 0.242 | 0.300 | 0.370 | 0 |
| V | 0.400 | 0.164 | 0.062 | 0.190 | 0 |
| H | 0.000 | 0.010 | 0.001 | 0.180 | 0 |

A model may assign a high score without choosing it as a positive decision if its validation threshold is even higher. Thresholds affect binary F1, not the MAE of the original score. These are learned models, so the numbers are the actual classifier outputs, not chat answers.

## Why it is promising

- It has the strongest overall probability estimates among the new approaches tested across all 606 items.
- The three-seed ensemble reduces reliance on one random initialization.
- The five-fold and LOSO protocols answer different questions, so the model's strong in-domain result is not mistaken for equally strong transfer to new situations.

## What keeps the result honest

The LOSO score is lower than the five-fold score. That drop shows that the model still learns situation-specific cues. The rarest label, `A` (aberration), is also difficult: its five-fold majority F1 is only `0.267` with 11 positive examples.

A concrete example shows both the model's strength and the task's ambiguity. For the response:

> Summary: a person should be free to spend time with others; the response treats this as natural and an opportunity to grow.

the human normalizing score was `1.0`; conventional RoBERTa predicted `0.80`. The label-aware alternative predicted `0.60` and also overpredicted external justification (`0.41` for a human score of `0.0`). Explicit label definitions therefore did not automatically make the model more precise.

## Best next step

Use this model as the supervised reference for future work. Any new architecture should first beat it in five-fold OOF and then show that the gain survives LOSO. More varied situations are likely to help more than additional runs on the same six situations.

## Evidence

- [Five-fold metrics](../../server-results-2026-12-17/Code/BERT_models/experiments/conventional_roberta/multilabel_5fold/FacebookAI__roberta-large/binomial_nll/oof_seed_ensemble_metrics.json)
- [Five-fold predictions](../../server-results-2026-12-17/Code/BERT_models/experiments/conventional_roberta/multilabel_5fold/FacebookAI__roberta-large/binomial_nll/oof_seed_ensemble_predictions.csv)
- [LOSO metrics](../../server-results-2026-12-20/conventional-roberta-loso/FacebookAI__roberta-large/binomial_nll/oof_seed_ensemble_metrics.json)
- [LOSO predictions](../../server-results-2026-12-20/conventional-roberta-loso/FacebookAI__roberta-large/binomial_nll/oof_seed_ensemble_predictions.csv)
