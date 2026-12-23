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
| 2026-10-26–27 | RoBERTa TAPT classification comparison | `Code/BERT_models/notebooks/training/RoBERTa_TAPT_Comparison_Seed13.ipynb`; `Code/BERT_models/notebooks/analysis/03_tapt/RoBERTa_TAPT_Results_Comparison_Seed13.ipynb` | `Code/BERT_models/experiments/tapt/downstream_comparison/` | Completed earlier series; checkpoints, predictions, metrics, and comparison tables present |
| 2026-11-22 | Validation-first ensembling utilities | `Code/BERT_models/notebooks/analysis/04_error_analysis_and_ensembling/ensemble_validation_analysis.py`; `Code/BERT_models/notebooks/analysis/04_error_analysis_and_ensembling/ENSEMBLING_ANALYSIS.md` | Caller-selected validation/test predictions | Reusable strict-majority, threshold-tuning, error-dependence, and voting utilities with unit tests |
| 2026-11-22 | Long-run RoBERTa trajectory runner | `Code/BERT_models/notebooks/training/run_roberta_grokking.py` | `Code/BERT_models/experiments/grokking/` | 200-epoch run completed across three seeds; [guide](docs/experiments/long-training.md) |
| 2026-12-17 | Reduced-label A/H ablation | `Code/BERT_models/notebooks/training/run_reduced_label_comparison.py`; `Code/BERT_models/notebooks/training/REDUCED_LABEL_COMPARISON.md` | `Code/BERT_models/experiments/reduced_labels/split_seed42/` | Three-seed original-data comparison completed; [guide](docs/experiments/reduced-labels.md) |
| 2026-12-15 | Uniform and balance-aware augmentation | `Code/BERT_models/notebooks/training/run_balanced_augmentation_comparison.py` | `server-results-2026-12-15/evaluation/` | Completed, three seeds per condition; [guide](docs/experiments/uniform-all-source-augmentation.md) |
| 2026-12-15–17 | Label-aware RoBERTa | `Code/BERT_models/notebooks/training/run_label_aware_pipeline.py` | `server-results-2026-12-15/`, `server-results-2026-12-17/` | Completed five-fold and LOSO; [guide](docs/experiments/label-aware-roberta.md) |
| 2026-12-17–20 | Conventional RoBERTa | `Code/BERT_models/notebooks/training/run_conventional_roberta_cv.py` | `server-results-2026-12-17/`, `server-results-2026-12-20/conventional-roberta-loso/` | Completed five-fold and LOSO three-seed ensembles; [guide](docs/experiments/conventional-roberta.md) |
| 2026-12-20 | Jev zero-shot protocol analysis | `Code/Jev/analyze_jev_protocols.py` | `Code/Jev/outputs/` | Completed fixed split and full dataset protocols; [guide](docs/experiments/jev-zero-shot.md) |
| 2026-12-20 | Kimi prompt ablation + reasoning | `Code/LLM/run_llm_prompt_experiments.py` | `server-results-2026-12-20/llm-prompt-experiments/` | Completed selected Kimi test and multiple validation settings; [guide](docs/experiments/kimi-few-shot.md) |
| 2026-12-20–21 | EQ-Bench LLM model screen | `Code/LLM/run_eqbench_model_screening.sh` | `Code/LLM/downloaded_results/` | Six zero-shot models complete; three common few-shot low-reasoning models complete; [guide](docs/experiments/eqbench-model-screen.md) |
| 2026-12-21 | Claude high-reasoning follow-up | `Code/LLM/run_opus_fable_reasoning_followup.sh` | `Code/LLM/downloaded_results/opus_fable_reasoning_followup_20261221_partial/` | Offline cache audit: Opus 91/91 complete; Fable 30/91 partial; [guide](docs/experiments/llm-reasoning-followup.md) |
| Latest recovered Dec 23 | DeBERTa-v3-large learning-rate screen | `Code/BERT_models/notebooks/training/run_deberta_v3_large_fixed_split.py` | `Code/BERT_models/downloaded_results/deberta_v3_large_lr_screen_seed42_final/` | Three settings complete on validation only, one seed each; [guide](docs/experiments/deberta-learning-rate.md) |
| 2026-12-22 | Uniform augmented six-label ablation | `Code/BERT_models/notebooks/training/run_reduced_label_comparison.py` | `server-results-2026-12-22/reduced-labels/` | Complete, three RoBERTa seeds; [guide and comparison](docs/experiments/reduced-labels.md) |

See the [plain-language experiment guide index](docs/experiments/README.md) for experiments, explanations and examples.

## Consolidated legacy material

The following unique items were reconciled from the former `~/Documents/Reappraisal` scratch workspace into this canonical repository:

- validation-first ensembling documentation, reusable utilities, and tests
- long-run RoBERTa and multitask launchers
- the newer resumable, multi-seed multitask training logic
- LLM comparison notebook and partial outputs recovered earlier
- extracted research-paper text recovered earlier
- Reference-library export from `~/Downloads/Reappraisal`

Machine-specific notebook paths were changed to project-relative discovery. Duplicate notebooks, outputs, and paper extracts were not copied again. The original scratch workspace was retained as a dated archive after validation.

## Suggested next steps (23 December 2026)

1. Use conventional RoBERTa's five-fold and LOSO ensembles as the primary supervised reference.
2. Run uniform eight-output augmentation inside each validation fold; keep paraphrases of held-out originals out of training.
3. Finish the Fable high-reasoning follow-up (61 items remaining in the recovered cache), then complete the other three EQ-Bench candidates on the common low-reasoning prompt.
4. Confirm the selected DeBERTa learning rate with seeds 7, 13 and 42; do not treat the validation screen as a test result.
5. Evaluate the prepared RoBERTa–Jev blend with fold-local validation selection.
6. Keep restricted raw responses, row-level predictions, credentials and large checkpoints out of public version control; see [data policy](data/README.md).
