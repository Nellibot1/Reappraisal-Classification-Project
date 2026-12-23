# DeBERTa-v3-large: which learning rate works best?

## What was done

We tested another pretrained encoder, DeBERTa-v3-large, as an alternative to RoBERTa. It reads a situation and reappraisal and learns to predict eight human annotation fractions, just like the conventional classifier.

The experiment used 424 training items and 91 validation items from the frozen seed-42 split. Three learning rates were tested with the same training seed (42). A learning rate controls how large a change the model makes to its weights during each training update. The test set was deliberately not evaluated.

## Validation results (91 items, eight labels)

| Learning rate | MAE ↓ | RMSE ↓ | Pearson ↑ | Majority F1 at 0.5 ↑ | Best epoch |
|---|---:|---:|---:|---:|---:|
| 0.000010 | **0.1397** | 0.1982 | **0.596** | **0.493** | 11 |
| 0.000006 | 0.1399 | **0.1977** | 0.558 | 0.424 | 11 |
| 0.000003 | 0.1447 | 0.1999 | 0.547 | 0.421 | 13 |

The first learning rate is the observed winner on the preselected main metric (MAE), but the second is only 0.0002 behind. Validation-tuned F1 for the first setting is 0.573; this is optimistic because threshold selection and evaluation use the same validation rows. The fixed-0.5 F1 is more comparable to the LLM validation screen.

## Example

A validation response interprets a friend's willingness to post photos openly as a sign of trust rather than rejection (paraphrased from the experiment). For the selected learning rate, the model estimated positive repurposing at 0.66 (human 0.60), normalizing at 0.27 (human 0.20) and validation at 0.06 (human 0.40). The model recognized the positive interpretation but missed some of the human agreement about validation.

## Training settings and actual predictions at each learning rate

All three runs used the pretrained microsoft/deberta-v3-large encoder, first-token pooling, batch size 4, maximum length 256 tokens, dropout 0.5, weight decay 0.01, linear scheduling, up to 30 epochs and early-stopping patience 6. The checkpoint was selected by validation loss; the learning rate was selected by macro MAE. Only learning rate changed. A pretrained encoder is a model that converts the text to a numerical representation; supervised fine-tuning adjusts its weights to predict the human vote fractions.

Here are the actual saved predictions for validation item 1434 (same item as the [hosted LLM example](llm-prompt-examples.md#validation-item-1434)). Input summary: images posted openly after a gathering may suggest security in a friendship.

| Strategy | Human | LR 1e-5 | LR 6e-6 | LR 3e-6 |
|---|---:|---:|---:|---:|
| GM | 0.000 | 0.012 | 0.016 | 0.026 |
| PR | 0.600 | 0.663 | 0.367 | 0.451 |
| A | 0.000 | 0.069 | 0.041 | 0.085 |
| EJ | 0.000 | 0.144 | 0.334 | 0.307 |
| N | 0.200 | 0.269 | 0.105 | 0.053 |
| UC | 0.000 | 0.291 | 0.218 | 0.222 |
| V | 0.400 | 0.058 | 0.075 | 0.151 |
| H | 0.000 | 0.006 | 0.004 | 0.011 |

Even on the identical item, small changes to the optimization step produce different predicted scores. Comparing the complete 91-item validation set is more reliable than selecting a model on this one example. The held-out test data was not used.

## What comes next

Confirm the selected learning rate over training seeds 7, 13 and 42. Do not rank this validation-only result against held-out test or full-dataset cross-validation figures. No DeBERTa test results were recovered.

## Evidence

- [Learning-rate summary](../../Code/BERT_models/downloaded_results/deberta_v3_large_lr_screen_seed42_final/results/deberta_v3_large_validation_summary.csv)
- [Run manifest](../../Code/BERT_models/downloaded_results/deberta_v3_large_lr_screen_seed42_final/results/deberta_v3_large_manifest.json)
- [Experiment runner](../../Code/BERT_models/notebooks/training/run_deberta_v3_large_fixed_split.py)

## Comparison with the selected LLM settings

DeBERTa's best setting is worth confirming over three seeds. Its predictions and human labels have been checked against the same 91 validation items used for LLM selection. The table uses fixed 0.5 thresholds for all models, not the optimistically tuned validation F1.

| Selected setting (validation only, eight labels) | MAE ↓ | Pearson ↑ | Majority macro F1 at 0.5 ↑ |
|---|---:|---:|---:|
| Claude Fable 5, one example/label, low | **0.133** | **0.690** | 0.699 |
| Claude Opus 5, one example/label, low | 0.134 | 0.683 | **0.729** |
| Kimi K3, one example/label, minimal | 0.136 | 0.668 | 0.673 |
| DeBERTa-v3-large, LR 1e-5, seed 42 | 0.140 | 0.596 | 0.493 |

This compares promising selected settings, **not** identical prompts or equal training budgets. The hosted models currently look stronger on these validation items, but the result does not establish an independent test winner.
