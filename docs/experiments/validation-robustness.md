# BERT Large robustness: ensembles, five-fold validation, and leave-one-situation-out

The initial experiments used one fixed random train/validation/test split. That is useful for fast, controlled comparisons, but a result can depend on which examples happened to enter the 91-item test set or on one lucky model initialization. The follow-up experiments therefore tested whether the conclusions survive different random seeds, different test folds, and a genuinely new situation.

The robustness suite below uses **BERT Large**, whereas the [earlier three-seed augmentation experiment](rare-label-augmentation.md) uses **RoBERTa Large**. Its absolute F1 values should therefore be compared within the robustness table—not treated as a direct continuation of the RoBERTa scores above.

## What the three evaluation designs mean

| Evaluation design | What is held out? | Question it answers |
|---|---|---|
| Fixed split | One random set of 91 responses; all six situation prompts still occur in training | How well does the model handle more responses to these same situations? |
| Five-fold out-of-fold (OOF) | One fifth of the responses at a time; every one of the 606 items is tested exactly once | Is the in-domain result stable across the whole dataset rather than dependent on one split? |
| Leave-one-situation-out (LOSO) | All 101 responses belonging to one situation; repeated for each of the six situations | Can the model transfer to a situation whose prompt and responses were completely absent from training? |

Here, **“leave one out” means leaving out one entire situation, not one individual response**. This is a much harder generalization test. Five-fold OOF and the fixed split both allow the model to see other responses to every situation during training; LOSO does not.

All cross-validation folds contained a separate inner validation set for early stopping and threshold selection. Synthetic paraphrases were added only when their original source belonged to that fold's training set, so no source or paraphrase could leak into validation or test. The comparison used BERT Large, training seeds 7 and 13, the same model settings in both conditions, and strict-majority labels.

## Why use a seed ensemble?

Neural models can make different predictions even with the same data and settings because their weights and batch order start randomly. The seed ensemble averages the predicted probabilities from the seed-7 and seed-13 models. One decision threshold per strategy is then chosen on validation data and frozen before evaluation. Averaging can cancel some seed-specific errors while preserving more information than majority voting over already-binarized predictions.

On the original fixed 91-item test set, the six new individual BERT-family runs had macro F1 between `0.356` and `0.401`. The strongest validation-tuned soft ensemble was the two-seed BERT Large ensemble at `0.424`. Some hard-voting combinations scored higher in the exploratory comparison, but those rules were compared on the same test set; selecting the best one after seeing its test result would be test-set overfitting. The soft-ensemble result is therefore the more defensible summary, and any final ensemble choice still needs confirmation on new data or nested/repeated cross-validation.

## What the cross-validation results show

The table reports majority-label F1 from the seed-averaged models. The 95% intervals come from 5,000 paired item bootstraps and describe the change from original to augmented training.

| Evaluation design | Items evaluated | Original macro F1 | A/H-augmented macro F1 | Augmentation change (95% interval) |
|---|---:|---:|---:|---:|
| Prior fixed split | 91 | 0.424 | 0.437 | +0.013 (`-0.022` to `+0.053`) |
| Five-fold OOF | 606 | 0.425 | 0.440 | +0.015 (`-0.005` to `+0.035`) |
| LOSO unseen situation | 606 | **0.372** | 0.313 | **-0.058** (`-0.086` to `-0.033`) |

The main conclusions are:

- **The original fixed split was reasonably representative for in-domain use.** Its scores are almost identical to five-fold OOF, so the earlier holdout was not unusually easy or hard for predicting new responses to the same six situations.
- **The apparent augmentation benefit is small and uncertain in-domain.** Five-fold OOF raises macro F1 by about `0.015`, but the interval includes zero. For the rare target labels, A improves from `0.101` to `0.133` F1 and H from `0.163` to `0.174`; even across the full dataset there are only 11 majority-A and 22 majority-H examples.
- **A new situation is substantially harder.** Original-data macro F1 drops from about `0.425` in five-fold OOF to `0.372` under LOSO. This indicates that part of the model's apparent success comes from patterns tied to the known situation prompts.
- **The current augmentation does not generalize to unseen situations.** Under LOSO it lowers macro F1 by `0.058`, with the entire bootstrap interval below zero; the original model also outperforms the augmented model in all six held-out situations. The paraphrases may reinforce situation-specific wording rather than a broadly transferable A/H signal.

For this dataset, five-fold OOF is the best primary estimate for performance on additional responses to the known situations. LOSO should accompany any claim about transfer to new situations. With only six distinct situations, LOSO is an informative stress test rather than a precise estimate over all possible future contexts; collecting more varied situations is likely more valuable than adding many more random seeds. Detailed artifacts are in the [five-fold results](../../Code/BERT_models/experiments/cross_validation/multilabel_5fold/), [LOSO results](../../Code/BERT_models/experiments/cross_validation/loso_situation/), and [validation-method comparison](../../Code/BERT_models/experiments/cross_validation/validation_method_comparison/).

For the later three-seed RoBERTa reference, see [conventional RoBERTa](conventional-roberta.md).
