# Analysis notebook guide

The analysis notebooks are grouped by the experiment question they answer. Run them from the repository root so project-relative data and result discovery is consistent.

| Order | Folder | Main notebook(s) | Purpose |
|---:|---|---|---|
| 1 | `01_baseline_results/` | `BERT_Visualisations.ipynb`, `Important_Results_Summary.ipynb` | Summarize and visualize the original BERT, BERT-large, ModernBERT, and learning-rate experiment results. |
| 2 | `02_parameter_tuning/` | `Experiment_Parameter_Tuning_Intuition.ipynb` | Explain architecture, learning-rate, scheduler, TAPT, augmentation, and threshold trade-offs across completed experiments. |
| 3 | `03_tapt/` | `RoBERTa_TAPT_Results_Comparison_Seed13.ipynb` | Compare standard RoBERTa-large with task-adaptively pretrained RoBERTa-large for the recorded TAPT run. |
| 4 | `04_error_analysis_and_ensembling/` | `Experiment_Error_Analysis_and_Ensembling.ipynb`, `Fixed_Split_Seed_Error_Correlation_and_Ensembling.ipynb`, `Consensus_Error_Manual_Review.ipynb` | Inspect mistakes, class-level behavior, correlated errors, seed variation, validation-first ensembles, paired fixed-split augmentation effects, separate five-fold/LOSO OOF error profiles, and detailed consensus-error evidence for expert review. |
| 5 | `05_validation_methods/` | `Validation_Methods_Comparison.ipynb` | Compare the fixed split, five-fold out-of-fold evaluation, and leave-one-situation-out evaluation. |

## Supporting files

- Builder scripts live beside the notebooks they generate. Running a builder replaces its corresponding notebook in the same folder.
- `04_error_analysis_and_ensembling/update_fixed_split_error_analysis.py` idempotently refreshes the newer-run sections of the fixed-split notebook before execution.
- `04_error_analysis_and_ensembling/build_consensus_error_review.py` builds the detailed consensus-error audit and its editable manual-review template.
- `04_error_analysis_and_ensembling/ENSEMBLING_ANALYSIS.md` documents the evaluation protocol.
- `04_error_analysis_and_ensembling/ensemble_validation_analysis.py` contains reusable analysis functions; its tests are in the same folder.
- `05_validation_methods/Validation_Methods_Comparison.executed.ipynb` is the stored executed copy. Edit the non-executed notebook and regenerate the executed copy when the analysis changes.

Experiment outputs remain under `Code/BERT_models/experiments/`; this directory contains analysis code and reports, not model checkpoints.
