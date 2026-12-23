# Does task-adaptive pretraining (TAPT) improve RoBERTa?

The controlled comparison across seeds 13 and 42 gives a mixed result. Values are means with sample standard deviations:

| Variant | Macro MAE ↓ | Mean Pearson ↑ | Weak-presence macro F1 ↑ | Majority macro F1 ↑ | Strong-presence macro F1 ↑ |
|---|---:|---:|---:|---:|---:|
| Standard RoBERTa Large | **0.130 ± 0.004** | **0.631 ± 0.040** | **0.703 ± 0.013** | 0.498 ± 0.064 | **0.416 ± 0.052** |
| RoBERTa Large + TAPT | 0.132 ± 0.003 | 0.620 ± 0.043 | 0.702 ± 0.009 | **0.508 ± 0.076** | 0.399 ± 0.101 |

On average, TAPT raises majority macro F1 by about `0.010`, but it worsens macro MAE by about `0.001` and mean Pearson by about `0.011`; the weak- and strong-presence averages are also slightly lower. TAPT therefore does not provide a consistent overall improvement across the two recorded seeds. The detailed seed-level metrics are in the [seed-13](../../Code/BERT_models/experiments/tapt/downstream_comparison/roberta_large_tapt_comparison_seed13_by_lr.csv) and [seed-42](../../Code/BERT_models/experiments/tapt/downstream_comparison/roberta_large_tapt_comparison_seed42_by_lr.csv) comparison tables.

The experiment continued masked-language-model training on in-domain text and then compared the downstream classifier with a standard RoBERTa model under matched settings. See the [pretraining notebook](../../Code/BERT_models/notebooks/training/RoBERTa_Masked_Language_Modelling_TAPT.ipynb) and [downstream comparison](../../Code/BERT_models/notebooks/training/RoBERTa_TAPT_Comparison_Seed13.ipynb).
