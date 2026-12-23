# Jev zero-shot decisions: a complementary no-training model

## In one sentence

Jev answers eight independent yes-probability questions about each reappraisal and needs no examples or fine-tuning.

## What it does

For every `(situation, reappraisal)` pair, TypeSafe Jev receives one question for each strategy. The eight answers are independent, so they do not have to add up to 1. The model version is pinned to `typesafe/jev-1.14-20261014` in the completed run.

Jev's probabilities are produced once for all 606 items. Within each five-fold or LOSO split, only the decision thresholds are chosen on that fold's validation rows.

## Results

| Evaluation | Macro MAE ↓ | Mean Pearson ↑ | Majority macro F1 ↑ |
|---|---:|---:|---:|
| Five-fold OOF | 0.242 | 0.546 | 0.524 |
| LOSO unseen situation | 0.242 | 0.546 | **0.529** |

The soft-label metrics are identical across the two rows because Jev is not trained on the folds. The F1 values differ because each protocol chooses thresholds from different validation subsets.

## Why it is promising

- Its majority F1 stays strong when the situation is unseen.
- It is especially good at humor in the five-fold analysis (`H` F1 `0.612`).
- Its errors differ from those of a trained encoder, making it a plausible ensemble partner.

In the earlier BERT Large analysis, a validation-selected BERT–Jev blend reached five-fold macro F1 `0.543`, compared with `0.524` for Jev and `0.425` for that BERT baseline. The same blend did **not** help LOSO: it scored `0.512`, below Jev alone at `0.529`. Ensembling is therefore not automatically beneficial.

## Main weakness: probability calibration

Jev's five-fold macro MAE is `0.242`, much worse than conventional RoBERTa's `0.136`. It can rank or separate majority labels well after threshold tuning while still producing probabilities that are too far from the human vote fractions. That makes Jev more attractive for yes/no decisions than for estimating annotator agreement.

On the fixed 91-item test set, the ordinary `0.5` threshold produced macro F1 `0.415`; validation-tuned thresholds produced only `0.357`. This counterexample shows that threshold tuning can itself be unstable when the validation set is small.

## Example: useful decisions even with imperfect scores

A fixed-test response suggests that a friend who did not invite someone to a gathering may have had an innocent reason (paraphrased description of an actual item). Jev produced these scores:

| Strategy | Human vote fraction | Jev score | Decision at 0.5 | Validation-tuned decision |
|---|---:|---:|---|---|
| PR | 1.00 | 0.89 | Yes | Yes |
| EJ | 0.60 | 0.83 | Yes | Yes |
| N | 0.00 | 0.53 | Yes | No |
| UC | 0.40 | 0.59 | Yes | No |

For this item, the validation-tuned thresholds correct two false positives, even though the scores themselves remain too high. This illustrates why Jev can be useful for binary decisions but not necessarily accurate at estimating vote fractions. The overall fixed-split F1 still worsened after threshold tuning, so this one example is not a general performance claim.

## Best next step

Complete the prepared conventional RoBERTa–Jev ensemble using the new three-seed RoBERTa OOF predictions. Select blend weights inside each validation fold and report both five-fold and LOSO results. Keep Jev as a secondary model until calibration improves.

## Evidence

- [Fixed-split summary](../../Code/Jev/outputs/fixed_split_seed42/jev_summary.json)
- [Full-dataset protocol analysis](../../Code/Jev/outputs/full_protocol_analysis/analysis_summary.json)
- [Method and reproduction guide](../../Code/Jev/README.md)
