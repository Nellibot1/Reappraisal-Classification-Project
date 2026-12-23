# Earlier baselines and transformer hyperparameter tuning

## What the hyperparameter experiment tested

The tuning study asked two related questions:

1. **Learning rate:** how large should each optimization step be for each encoder?
2. **Scheduler:** after warmup, should the learning rate decay linearly, follow a cosine curve, or remain constant?

The comparison was controlled: within a model, the data construction, soft-label objective, optimizer, maximum sequence length, evaluation code, and early-stopping rule stayed fixed. Runs used AdamW with weight decay `0.01`, 10% warmup, at most 30 epochs, early-stopping patience 6, and gradient clipping at `1.0`. The best checkpoint was selected by validation loss; test metrics were reported only after checkpoint selection.

The table below describes the configurations that were actually executed and saved. It is intentionally narrower than the larger search space supported by the notebook.

| Model | Learning rates executed | Schedulers executed | Recorded seeds |
|---|---|---|---|
| BERT Base | `5e-6`, `1e-5`, `2e-5`, `3e-5` | Linear | 42 |
| BERT Large | `2e-6`, `5e-6`, `1e-5` | Linear | 42; seeds 13 and 42 for `5e-6` and `1e-5` |
| BERT Large at `1e-5` | `1e-5` | Linear, cosine, constant with warmup | Linear and cosine: 13, 42; constant: 42 |
| ModernBERT Base | `1e-5` | Linear | 42 |
| RoBERTa Large | `1e-5` | Linear | 13, 42 |

The main findings were:

- **Learning rate mattered.** For BERT Base, `3e-5` produced the best soft-label MAE and correlation, while `2e-5` produced the highest majority macro F1. For BERT Large, `1e-5` and `5e-6` were close across the two recorded seeds, while `2e-6` was weaker in its single recorded run.
- **No scheduler dominated every metric.** At BERT Large `1e-5`, linear decay had slightly better replicated MAE, cosine had slightly better replicated validation loss and majority F1, and constant-with-warmup had a promising seed-42 F1 but was not replicated.
- **RoBERTa Large produced the strongest individual run.** Seed 42 at `1e-5` with a linear scheduler reached macro MAE `0.128`, mean Pearson `0.700`, and majority macro F1 `0.570`. Across seeds 13 and 42, the same tuned configuration averaged MAE `0.135 ± 0.009`, Pearson `0.627 ± 0.103`, and majority F1 `0.518 ± 0.074`.
- **Seed variation was substantial.** The gap between the two RoBERTa seeds shows why the best single run should not be interpreted as a stable final estimate. The seed currently controls both the random data split and model initialization.

This was a staged, resource-conscious tuning experiment rather than a fully crossed grid in which every learning rate and scheduler was repeated for every model and seed.

## Earlier experiment results and context

The table below preserves the earlier architecture, TAPT, and targeted A/H augmentation results. Macro MAE and mean Pearson evaluate the predicted soft labels. Lower MAE and higher Pearson are better. Binary macro F1 is shown with its target definition because the TF-IDF and transformer experiments do not use exactly the same binary cutoff. For the newer full-dataset and prompting results, use the [latest experiment comparison](../../README.md#latest-experiment-comparison).

### Leaders from the earlier experiment series

<table>
  <tr>
    <td align="center" width="33%">
      <strong>Strongest individual Pearson</strong><br><br>
      <strong>RoBERTa Large</strong><br>
      <code>MAE 0.128 ↓</code><br>
      <code>Pearson 0.700 ↑</code><br>
      <code>Majority F1 0.570 ↑</code><br><br>
      <sub>Seed 42 · LR 1e-5 · linear scheduler</sub>
    </td>
    <td align="center" width="33%">
      <strong>Best replicated majority F1</strong><br><br>
      <strong>RoBERTa + A/H augmentation</strong><br>
      <code>MAE 0.132 ± 0.003 ↓</code><br>
      <code>Pearson 0.669 ± 0.020 ↑</code><br>
      <code>Majority F1 0.585 ± 0.028 ↑</code><br><br>
      <sub>Fixed split · training seeds 7, 13, and 42</sub>
    </td>
    <td align="center" width="33%">
      <strong>Best lightweight approach</strong><br><br>
      <strong>TF-IDF + tuned Ridge</strong><br>
      <code>MAE 0.163 ↓</code><br>
      <code>Pearson 0.492 ↑</code><br>
      <code>Binary F1 0.400 ↑</code><br><br>
      <sub>Fast classical baseline · binary target differs</sub>
    </td>
  </tr>
</table>

These labels summarize the earlier experiment series, not the current overall ranking. Individual runs should be read alongside the replicated averages, and TF-IDF's binary F1 is not directly comparable with transformer majority F1.

| Approach | Selected configuration | Seeds | Macro MAE ↓ | Mean Pearson ↑ | Binary macro F1 ↑ | Binary target |
|---|---|---:|---:|---:|---:|---|
| Prevalence baseline | Constant label prevalence | — | — | — | 0.084 | Vote fraction ≥ 0.60 |
| TF-IDF + tuned Ridge | Tuned word 1–2 grams | One split | 0.163 | 0.492 | 0.400 | Vote fraction ≥ 0.60, validation-tuned |
| ModernBERT Base | Original runner, LR `1e-5` | 13, 42 | 0.163 ± 0.001 | 0.443 ± 0.001 | 0.401 ± 0.032 | Majority |
| BERT Base | Linear schedule, LR `3e-5` | 42 | 0.145 | 0.593 | 0.443 | Majority |
| BERT Large | Linear schedule, LR `1e-5` | 13, 42 | 0.142 ± 0.006 | 0.566 ± 0.035 | 0.436 ± 0.038 | Majority |
| RoBERTa Large | Tuned series, linear schedule, LR `1e-5` | 13, 42 | 0.135 ± 0.009 | 0.627 ± 0.103 | 0.518 ± 0.074 | Majority |
| RoBERTa Large | Controlled first-token series, linear schedule, LR `1e-5` | 13, 42 | **0.130 ± 0.004** | 0.631 ± 0.040 | 0.498 ± 0.064 | Majority |
| RoBERTa Large + TAPT | Controlled first-token series, linear schedule, LR `1e-5` | 13, 42 | 0.132 ± 0.003 | 0.620 ± 0.043 | 0.508 ± 0.076 | Majority |
| RoBERTa Large + A/H augmentation | Fixed seed-42 split, paired training seeds 7, 13, 42 | 7, 13, 42 | 0.132 ± 0.003 | **0.669 ± 0.020** | **0.585 ± 0.028** | Majority |

The tuned RoBERTa Large seed-42 run has the strongest individual Pearson correlation, but its two-seed standard deviations show meaningful seed sensitivity. The augmentation experiment has the strongest replicated majority macro F1, while standard RoBERTa has the lowest replicated soft-label MAE. The augmentation estimate uses one fixed data split and three training seeds, whereas the earlier random-seed series also changes the split; their averages therefore answer different robustness questions and should not be treated as a perfectly matched ranking. TF-IDF remains a useful lightweight baseline, but its binary F1 is not directly interchangeable with majority F1 because it uses a stricter target definition.

The source artifacts are the [TF-IDF model summary](../../Code/TF_IDF/outputs/tfidf_model_summary.csv), [per-run transformer results](../../Code/BERT_models/experiments/lr_epoch_tuning/important_key_results_table.csv), the RoBERTa tuning metrics for [seed 13](../../Code/BERT_models/experiments/lr_epoch_tuning/roberta_large_lr_1e_05_random_seed13_metrics.json) and [seed 42](../../Code/BERT_models/experiments/lr_epoch_tuning/roberta_large_lr_1e_05_random_seed42_metrics.json), the TAPT comparisons for [seed 13](../../Code/BERT_models/experiments/tapt/downstream_comparison/roberta_large_tapt_comparison_seed13_by_lr.csv) and [seed 42](../../Code/BERT_models/experiments/tapt/downstream_comparison/roberta_large_tapt_comparison_seed42_by_lr.csv), and the augmentation comparisons for [seed 7](../../Code/BERT_models/experiments/augmentation/final_ah_one_per_source/roberta_large_augmentation_comparison_seed7.csv), [seed 13](../../Code/BERT_models/experiments/augmentation/final_ah_one_per_source/roberta_large_augmentation_comparison_seed13.csv), and [seed 42](../../Code/BERT_models/experiments/augmentation/final_ah_one_per_source/roberta_large_augmentation_comparison_seed42.csv). Values above are rounded to three decimals; `±` values are sample standard deviations across the listed seeds.

See also the [training notebooks and run conventions](../../Code/BERT_models/README.md) and [TAPT experiment](tapt.md).
