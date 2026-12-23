# Does removing the two rarest labels help RoBERTa?

Updated 23 December 2026.

## What we tested

Aberration (A) and humor (H) are rare. We wanted to know whether learning these difficult labels distracts the model from the other six: GM, PR, EJ, N, UC and V.

We trained a model with eight outputs and another with six outputs. No original examples were deleted, even if they had A or H votes. Only the output layer, training loss and threshold selection changed. The 424 original training responses, 91 validation responses and 91 test responses stayed separate. We repeated training with seeds 7, 13 and 42.

The December 22 follow-up repeated the six-output RoBERTa training with uniform paraphrase augmentation (424 originals + 581 paraphrases = 1,005 rows). We compared it with the already completed eight-output augmented run, scoring **only the same six labels** in both.

## Results: the same six labels on the same 91 test responses

These are averages of three individual runs, not an ensemble. Thresholds for majority F1 were selected on validation. The eight-output models' predictions were restricted to the six retained labels before calculating the metrics.

| Training data | Outputs trained | MAE ↓ | Pearson ↑ | Majority macro F1 ↑ (mean ± SD) |
|---|---:|---:|---:|---:|
| Original | 8 | **0.153** (0.1526) | 0.682 | 0.593 ± 0.035 |
| Original | 6 | 0.158 | 0.671 | 0.599 ± 0.004 |
| Uniform augmentation | 8 | 0.153 (0.1529) | **0.698** | **0.645 ± 0.045** |
| Uniform augmentation | 6 | 0.153 (0.1534) | 0.684 | 0.634 ± 0.014 |

With augmentation, dropping A/H slightly worsens MAE (+0.0005), Pearson (-0.0131) and majority F1 (-0.0118). The F1 changes for seeds 7, 13 and 42 are +0.0107, +0.0013 and -0.0473: not a consistent gain. Augmentation itself improves six-output F1 from 0.599 to 0.634, but eight-output augmented RoBERTa is stronger on average and still predicts all eight strategies.

The earlier original-data BERT Large comparison also found mixed results: six-label F1 increased from 0.531 to 0.552, but MAE worsened from 0.163 to 0.165.

## Example from the experiment

A test response suggests a friend may not have intended to exclude someone because the other people did not know them. This is a paraphrased description of a real experiment item, not the participant's original wording. The scores below are from training seed 42, rounded to two decimals.

| Strategy | Human vote fraction | Uniform 8-output score | Uniform 6-output score |
|---|---:|---:|---:|
| Positive repurposing | 1.00 | 0.51 | 0.52 |
| External justification | 0.60 | 0.73 | 0.92 |
| Unwarranted conclusions | 0.40 | 0.14 | 0.28 |
| Validation | 0.20 | 0.07 | 0.12 |

Removing rare output labels changes the scores, but not always in the right direction: the external justification estimate becomes too high, while the unwarranted conclusions estimate is closer to the human score.

## What happens across individual training seeds?

The comparison script reads the same 91 held-out responses and verifies that the six human target columns match in every file. The eight-output model is scored on those same six columns, not on all eight. These are the saved prediction results after recomputing metrics; a change in the average alone can hide a reversal for one training seed.

| Condition | Training seed | Six-label MAE | Pearson | Six-label majority F1 |
|---|---:|---:|---:|---:|
| original 8 | 7 | 0.158 | 0.651 | 0.576 |
| original 6 | 7 | 0.154 | 0.697 | 0.596 |
| uniform 8 | 7 | 0.157 | 0.683 | 0.608 |
| uniform 6 | 7 | 0.150 | 0.697 | 0.619 |
| original 8 | 13 | 0.154 | 0.685 | 0.570 |
| original 6 | 13 | 0.153 | 0.676 | 0.604 |
| uniform 8 | 13 | 0.150 | 0.705 | 0.633 |
| uniform 6 | 13 | 0.150 | 0.697 | 0.634 |
| original 8 | 42 | 0.146 | 0.709 | 0.634 |
| original 6 | 42 | 0.167 | 0.640 | 0.597 |
| uniform 8 | 42 | 0.152 | 0.704 | 0.695 |
| uniform 6 | 42 | 0.160 | 0.659 | 0.647 |

A six-output head simply cannot predict A or H. It is only worth using if the retained labels improve consistently enough to justify losing those two capabilities.

## Conclusion

Keep all eight outputs for now. Uniform augmentation is a more promising intervention than removing rare labels. This remains a single-split experiment; it does not prove that the difference will generalize to unseen situations.

## Evidence and reproduction

- [December 22 six-label augmented manifest](../../server-results-2026-12-22/reduced-labels/uniform_augmented_split_seed42/reduced_label_comparison_manifest.json)
- [Earlier paired original-data summary](../../server-results-2026-12-20/reduced-labels/split_seed42/paired_label_ablation_summary.csv)
- [Eight-output augmentation results](../../server-results-2026-12-15/evaluation/condition_metrics_summary.csv)
- [Runner and methodology](../../Code/BERT_models/notebooks/training/REDUCED_LABEL_COMPARISON.md)
- [Recalculate the six-label comparison](compare_reduced_labels.py). Requires local result files; participant-level prediction files are private by default.
