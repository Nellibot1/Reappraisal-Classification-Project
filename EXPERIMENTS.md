# Experiment inventory

Dates below describe the original experiment files, not the date they were consolidated into this workspace.

| Date | Experiment | Main notebook | Outputs | Status |
|---|---|---|---|---|
| 2026-07-20 | Annotation agreement / IRR | `Data_exploration/IRR-reapp-annotations.ipynb` | Notebook outputs | Existing analysis |
| 2026-07-31 | LLM prompting comparison | `Code/LLM/llm_model_comparison_baseline.ipynb` | `Code/LLM/outputs/` | Partial run: cached raw scores and one failed-response record were recovered; final comparison artifacts are not present |
| 2026-07-31 | High-ROI multitask heads | `Code/multitask/high_roi_multitask_heads_evaluation.ipynb`; `Code/multitask/run_long_training.sh` | `Code/multitask/outputs/` | Resumable multi-seed scaffold with train/validation trajectories; training remains disabled by default and no recovered result artifacts were present |
| 2026-08-03 | TF-IDF ridge baseline | `Code/TF_IDF/TFIDF_Ridge_Baseline.ipynb` | `Code/TF_IDF/outputs/` | Baseline experiment and outputs present |
| 2026-08-03 | Initial model comparison | `Code/comparison/Model_comparison.ipynb` | Notebook outputs | Comparison notebook present |
| 2026-08-09 | BERT soft-label experiment suite | `Code/BERT_models/notebooks/training/BERT_Soft_Label_Experiment_Runner.ipynb` | `Code/BERT_models/experiments/baseline/` | Results present for BERT Base, BERT Large, and ModernBERT Base with seeds 13 and 42 |
| 2026-08-17 | BERT result summary and visualization | `Code/BERT_models/notebooks/analysis/01_baseline_results/Important_Results_Summary.ipynb`; `Code/BERT_models/notebooks/analysis/01_baseline_results/BERT_Visualisations.ipynb` | Notebook figures and summaries | Present |
| 2026-10-25 | Learning-rate and epoch tuning | `Code/BERT_models/notebooks/training/BERT_Soft_Label_LR_Epoch_Tuning.ipynb` | `Code/BERT_models/experiments/lr_epoch_tuning/` | Tuning artifacts present |
| 2026-10-26–27 | RoBERTa task-adaptive pretraining (TAPT) | `Code/BERT_models/notebooks/training/RoBERTa_Masked_Language_Modelling_TAPT.ipynb` | `Code/BERT_models/experiments/tapt/masked_language_modeling/` | Trained artifacts and manifests present |
| 2026-10-26–27 | RoBERTa TAPT classification comparison | `Code/BERT_models/notebooks/training/RoBERTa_TAPT_Comparison_Seed13.ipynb`; `Code/BERT_models/notebooks/analysis/03_tapt/RoBERTa_TAPT_Results_Comparison_Seed13.ipynb` | `Code/BERT_models/experiments/tapt/downstream_comparison/` | Latest experiment series; checkpoints, predictions, metrics, and comparison tables present |
| 2026-11-22 | Validation-first ensembling utilities | `Code/BERT_models/notebooks/analysis/04_error_analysis_and_ensembling/ensemble_validation_analysis.py`; `Code/BERT_models/notebooks/analysis/04_error_analysis_and_ensembling/ENSEMBLING_ANALYSIS.md` | Caller-selected validation/test predictions | Reusable strict-majority, threshold-tuning, error-dependence, and voting utilities with unit tests |
| 2026-11-22 | Long-run RoBERTa trajectory runner | `Code/BERT_models/notebooks/training/run_roberta_grokking.py` | `Code/BERT_models/experiments/grokking/` | Dry-run validated; full training not run during consolidation |

## Consolidated legacy material

The following unique items were reconciled from the former `~/Documents/Reappraisal` scratch workspace into this canonical repository:

- validation-first ensembling documentation, reusable utilities, and tests
- long-run RoBERTa and multitask launchers
- the newer resumable, multi-seed multitask training logic
- LLM comparison notebook and partial outputs recovered earlier
- extracted research-paper text recovered earlier
- Reference-library export from `~/Downloads/Reappraisal`

Machine-specific notebook paths were changed to project-relative discovery. Duplicate notebooks, outputs, and paper extracts were not copied again. The original scratch workspace was retained as a dated archive after validation.

## Suggested next steps

1. Treat `Code/BERT_models/experiments/tapt/downstream_comparison/` as the latest completed experiment series.
2. Review the cached LLM scores before resuming API calls; the notebook deliberately keeps `RUN_API = False`.
3. Add the missing auxiliary emotion and intensity labels before enabling multitask training; the notebook deliberately keeps `RUN_TRAINING = False`.
4. Keep model checkpoints and large generated artifacts out of version control if this folder is later turned into a Git repository.
