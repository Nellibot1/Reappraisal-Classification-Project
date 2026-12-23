# Reappraisal Classification

This repository studies **multilabel classification of cognitive reappraisal strategies** in short text. Given a situation and a written reappraisal, the models estimate how strongly annotators would associate the response with each of eight strategies.

The repository contains the experiment notebooks and compact result artifacts for classical machine-learning, transformer, task-adaptive pretraining, large-language-model, and multitask approaches.

## Classification task

Each reappraisal can express zero, one, or several strategies:

| Code | Strategy |
|---|---|
| `GM` | Growth mindset |
| `PR` | Positive repurposing |
| `A` | Aberration |
| `EJ` | External justification |
| `N` | Normalizing |
| `UC` | Unwarranted conclusions |
| `V` | Validation |
| `H` | Humor |

The main supervised experiments use **soft labels**: the proportion of valid annotators who marked each strategy as present. Binary metrics are secondary views of the same predictions using three interpretations:

- **Weak presence:** at least one annotator selected the strategy.
- **Majority:** more than half of valid annotators selected it.
- **Strong presence:** at least 80% of valid annotators selected it.

## Latest experiment comparison

**Updated 23 December 2026** using the latest available local experiment artifacts. See the [experiment guide index](docs/experiments/README.md) for plain-language methods, actual prediction examples, and source files.

**How to read the numbers:** MAE is the average error in human vote fractions (lower is better). Pearson measures how closely predicted and human scores move together (higher is better). Majority macro F1 balances precision and recall across labels (higher is better). A score of 0.10 MAE means about ten percentage points of error.

The newest experiments test more than model size. They ask whether explicit label definitions, longer training, fewer output labels, synthetic paraphrases, or no-training decision models can improve on an ordinary RoBERTa classifier.

### What is new since the previous README?

| Latest experiment | Result | Status |
|---|---|---|
| Six-label RoBERTa with uniform augmentation (Dec 22) | On the same six labels, eight-output augmented RoBERTa scores F1 **0.645** versus 0.634 for six-output training; MAE is nearly identical (0.1529 vs 0.1534). | Complete, 3 seeds; keeping eight outputs is more promising. [Guide](docs/experiments/reduced-labels.md) |
| DeBERTa-v3-large learning-rate screen | Best validation MAE **0.1397** at learning rate 1e-5; 6e-6 is very close (0.1399). | Complete validation screen, 1 seed per setting; no test result yet. [Guide](docs/experiments/deberta-learning-rate.md) |
| Claude Opus 5 and Fable 5 high reasoning (Dec 21 snapshot) | Both have complete low-reasoning results but only **10/91** high-reasoning predictions each; API authentication and key spending-limit errors interrupted the follow-up. | Partial; 81 items per model remain. [Guide and actual LLM examples](docs/experiments/llm-reasoning-followup.md) |

### Current leaders

The short answer is:

- **Conventional RoBERTa is the strongest fully cross-validated supervised model.**
- **Claude Opus 5 is the strongest balanced LLM candidate so far.** It wins the identical zero-shot screen and is statistically tied with Claude Fable 5 on one-example MAE while giving better RMSE, Brier score, F1, latency, and cost. Kimi remains the only shortlisted LLM with a historical untouched test run, but it does not lead the fair validation comparisons.
- **Jev is the most interesting no-training model for majority decisions and unseen situations**, although its probability estimates are poorly calibrated.
- **Uniform all-source paraphrasing is the most promising data intervention**, but its gain still needs five-fold and leave-one-situation-out confirmation.

![Three-panel comparison of fixed-split error, fixed-split majority F1, and five-fold versus unseen-situation majority F1](docs/experiments/figures/latest-experiment-comparison.png)

The first two panels use the same frozen 91-item test set. The last panel evaluates all 606 items. Five-fold OOF tests new responses to the six known situations; LOSO tests a completely withheld situation. Scores should be compared **within a panel**, not across different evaluation designs.

### Most promising approaches

| Approach | Why it stands out | Important caution | Detailed explanation |
|---|---|---|---|
| **Conventional RoBERTa, three-seed ensemble** | Best new supervised five-fold result: MAE `0.136`, Pearson `0.620`, majority F1 `0.549` | LOSO F1 falls to `0.481`, so new situations remain harder | [How conventional RoBERTa works](docs/experiments/conventional-roberta.md) |
| **Claude Opus 5 / Claude Fable 5, definitions + one example per strategy** | Fable has the lowest observed validation MAE (`0.133`); Opus is essentially tied at `0.134` and is better on RMSE, Brier, F1, latency, and cost | Only three of the six EQ-Bench models have completed the common one-example condition; the existing Kimi test set is no longer pristine for a new model shoot-out | [Full EQ-Bench and few-shot comparison](docs/experiments/eqbench-model-screen.md) · [Kimi historical prompt details](docs/experiments/kimi-few-shot.md) |
| **Jev zero-shot decisions** | Majority F1 `0.524` in five-fold analysis and `0.529` under LOSO; no training examples needed | MAE `0.242` is much worse than RoBERTa, so its probabilities should not be read as annotator agreement | [How the Jev baseline works](docs/experiments/jev-zero-shot.md) |
| **Uniform all-source augmentation** | Raises fixed-split RoBERTa majority F1 from `0.515` to `0.569` across three seeds | Earlier targeted augmentation failed under LOSO; this result is not yet cross-validated | [How all-source augmentation works](docs/experiments/uniform-all-source-augmentation.md) |

### Head-to-head: fixed-split test (eight labels)

All four approaches below were evaluated on the same 91 original test responses, averaging three individual training seeds for RoBERTa and using the selected prompt once for Kimi. Majority F1 uses thresholds selected on validation. Lower MAE and higher F1 are better.

| Approach | MAE ↓ | Pearson ↑ | Majority macro F1 ↑ |
|---|---:|---:|---:|
| Original RoBERTa | 0.133 | 0.633 | 0.515 |
| RoBERTa + uniform paraphrases | 0.133 | 0.670 | 0.569 |
| RoBERTa + balance-aware paraphrases | 0.132 | 0.671 | 0.553 |
| Kimi K3, definitions + one example per label (minimal reasoning) | **0.126** | 0.664 | **0.586** |

Kimi has the strongest observed fixed-split MAE/F1 among these four; conventional RoBERTa remains the stronger **validated full-dataset supervised reference**. No equivalent new test result exists for Opus, Fable or DeBERTa. These results have different training costs and are not an independent final model shoot-out.

### Head-to-head: six retained labels only (fixed test, three seeds)

| RoBERTa training | MAE ↓ | Pearson ↑ | Majority macro F1 ↑ |
|---|---:|---:|---:|
| Original, 8 outputs | 0.1526 | 0.682 | 0.593 |
| Original, 6 outputs | 0.1580 | 0.671 | 0.599 |
| Uniform augmentation, 8 outputs | 0.1529 | **0.698** | **0.645** |
| Uniform augmentation, 6 outputs | 0.1534 | 0.684 | 0.634 |

All rows score only GM, PR, EJ, N, UC and V on identical test items. The new result reinforces keeping A and H as outputs rather than dropping them. Do not compare these six-label F1 values with eight-label F1. [Detailed method, example and reproducible calculation](docs/experiments/reduced-labels.md).

### Is Kimi really the best LLM?

**No.** In the fair comparison where all six EQ-Bench models receive the same zero-shot prompt, **Claude Opus 5 ranks first** on MAE, Pearson correlation, Brier score, macro F1, and latency. In the completed common one-example comparison, **Claude Fable 5 has the lowest observed MAE**, while Opus is effectively tied and is better on most secondary and operational measures. Kimi ranks third among those three under the same low-reasoning condition.

![Two-panel comparison of macro MAE and majority macro F1 for the six EQ-Bench shortlisted models](docs/experiments/figures/eqbench-model-screen.png)

| MAE rank | Model | Validation MAE ↓ | Pearson ↑ | Macro F1 at 0.5 ↑ | Median latency | Recorded cost |
|---:|---|---:|---:|---:|---:|---:|
| 1 | **Claude Opus 5** | **0.147** | **0.687** | **0.708** | **1.49 s** | $0.43 |
| 2 | Claude Fable 5 | 0.153 | 0.675 | 0.660 | 2.22 s | $0.86 |
| 3 | Kimi K3 | 0.154 | 0.658 | 0.683 | 2.24 s | $0.44 |
| 4 | Claude Opus 5.5 | 0.161 | 0.662 | 0.668 | 1.64 s | **$0.35** |
| 5 | GPT-5.5 | 0.169 | 0.648 | 0.679 | 2.88 s | $0.64 |
| 6 | Muse Wonder | 0.171 | 0.655 | 0.623 | 2.97 s | $1.23 |

The common one-example, low-reasoning condition has already been completed for the top three zero-shot candidates:

| One-example validation rank | Model | MAE ↓ | RMSE ↓ | Brier ↓ | Macro F1 ↑ | Median latency | Recorded cost |
|---:|---|---:|---:|---:|---:|---:|---:|
| 1 | Claude Fable 5 | **0.133** | 0.204 | 0.084 | 0.699 | 2.88 s | $2.31 |
| 2 | **Claude Opus 5** | 0.134 | **0.200** | **0.082** | **0.729** | **1.41 s** | $1.16 |
| 3 | Kimi K3 | 0.141 | 0.215 | 0.085 | 0.682 | 1.95 s | **$0.38** |

Fable's `0.0013` MAE advantage over Opus is not distinguishable in the paired bootstrap (`95%` interval for Opus minus Fable: `-0.0057` to `+0.0083`). Three models—Claude Opus 5.5, GPT-5.5, and Muse Wonder—still need the same `r_low` condition before the entire EQ-Bench shortlist is comparable. See the [complete EQ-Bench comparison](docs/experiments/eqbench-model-screen.md) for model IDs, all aggregate metrics, token use, per-label strengths, and the exact remaining experiment.

These are not interchangeable winners. Use conventional RoBERTa when accurate vote-fraction estimates and full-dataset validation matter. Among hosted LLMs, treat Claude Opus 5 as the current balanced candidate and Fable as the observed MAE leader—not as a final test-set winner. Use Jev when a zero-shot yes/no decision model or a model with different errors is useful. Treat uniform augmentation as the next hypothesis to validate, not as the final model.

```mermaid
flowchart TD
    A[What matters most?] -->|Accurate soft scores across all 606 items| B[Conventional RoBERTa]
    A -->|No training and a quick strong baseline| C[Claude Opus 5 / Fable 5 for validation; Kimi historical test]
    A -->|No training and transfer to an unseen situation| D[Jev zero-shot decisions]
    A -->|Improving a trained model with more text| E[Uniform all-source paraphrases]
    E --> F[Confirm with five-fold OOF]
    E --> G[Confirm with LOSO]
```

### Reasoning status and new encoder screen

Higher reasoning did not improve Kimi's primary metric (MAE 0.136 minimal vs 0.140 high), although majority F1 improved (0.673 to 0.695). Opus and Fable's high-reasoning results cannot yet be scored fairly: both have 10 of 91 rows, and neither has a new test result. See the [reasoning experiment guide](docs/experiments/llm-reasoning-followup.md) for examples of actual JSON scores and exact remaining work.

DeBERTa's best setting is worth confirming over three seeds. Its predictions and human labels have been checked against the same 91 validation items used for LLM selection. The table uses fixed 0.5 thresholds for all models, not the optimistically tuned validation F1.

| Selected setting (validation only, eight labels) | MAE ↓ | Pearson ↑ | Majority macro F1 at 0.5 ↑ |
|---|---:|---:|---:|
| Claude Fable 5, one example/label, low | **0.133** | **0.690** | 0.699 |
| Claude Opus 5, one example/label, low | 0.134 | 0.683 | **0.729** |
| Kimi K3, one example/label, minimal | 0.136 | 0.668 | 0.673 |
| DeBERTa-v3-large, LR 1e-5, seed 42 | 0.140 | 0.596 | 0.493 |

This compares promising selected settings, **not** identical prompts or equal training budgets. The hosted models currently look stronger on these validation items, but the result does not establish an independent test winner. [DeBERTa guide](docs/experiments/deberta-learning-rate.md).

### All newly completed or prepared experiments

| Experiment | What changed? | Best evidence | Evidence against it or remaining gap | Verdict |
|---|---|---|---|---|
| **Conventional RoBERTa full-dataset ensemble** | Standard eight-output RoBERTa Large; five folds or six LOSO folds; seeds 7, 13, and 42 averaged | Five-fold: MAE `0.136`, Pearson `0.620`, F1 `0.549`; LOSO F1 `0.481` | Rare `A` remains weak; performance drops on unseen situations | **Primary supervised reference** |
| **[Label-aware RoBERTa](docs/experiments/label-aware-roberta.md)** | Turns each response into eight response–definition pairs and reuses one scalar prediction head | Five-fold F1 `0.513`; LOSO F1 `0.445` | Conventional RoBERTa is better on MAE, Pearson, and F1 in both protocols | **Not worth the extra complexity yet** |
| **All-source paraphrase augmentation** | Adds 581 paraphrases either uniformly or with extra weight on rare labels | Uniform allocation raises fixed-split F1 from `0.515` to `0.569`; balanced allocation reaches `0.553` | Uniform beats the more complicated rarity rule; neither has full-dataset CV or LOSO evidence | **Promising; validate uniform first** |
| **[Reduced six-label training](docs/experiments/reduced-labels.md)** | Removes rare `A` and `H` from the output layer while scoring the same retained six labels | F1 changes by `+0.006` for RoBERTa and `+0.021` for BERT | MAE and Pearson get slightly worse; F1 gains are small relative to seed variation | **No clear benefit** |
| **[Long-run / “grokking” check](docs/experiments/long-training.md)** | Trains RoBERTa for 200 epochs with a constant learning rate | Three complete seeds provide a clear trajectory | Best validation loss occurs by epochs 5–7; mean loss worsens from `0.402` at its best to `0.448` at epoch 200 | **Strong evidence for early stopping, not long training** |
| **Jev zero-shot decisions** | Asks eight independent probability questions; no examples or fine-tuning | LOSO F1 `0.529`, slightly higher than its five-fold F1 `0.524` | Five-fold MAE `0.242`; validation-tuned thresholds can be unstable on the small fixed split | **Promising for binary decisions and ensembles** |
| **Kimi K3 prompt ablation** | Compares definitions, examples, binary vs. probability output, joint vs. one-label calls, and reasoning effort | Historical selected-prompt test MAE `0.126` and F1 `0.586` | Under the common one-example, low-reasoning validation condition, Kimi's MAE is `0.141`, behind Fable (`0.133`) and Opus (`0.134`) | **Useful historical test baseline, not the current validation leader** |
| **EQ-Bench model screen and few-shot follow-up** | Screens six models zero-shot, then applies the same one-example prompt to the leading candidates | Opus leads zero-shot; Fable and Opus are statistically tied on one-example MAE, with Opus stronger overall | One-example results are still missing for Opus 5.5, GPT-5.5, and Muse Wonder; no new clean test set exists | **Opus is the balanced candidate; full six-model ranking remains incomplete** |
| **Uniform augmentation + six outputs** | Removes A/H from augmented training; evaluates the same six retained labels | Six-output F1 0.634, versus 0.645 for eight-output training | Dropping outputs does not consistently help across seeds | **Keep eight outputs** |
| **DeBERTa-v3-large screen** | Three learning rates on fixed validation split | MAE 0.1397 at 1e-5 | One training seed only; no test evaluated | **Confirm selected setting** |
| **Claude high-reasoning follow-up** | Same eight demonstrations plus high API reasoning effort | Complete low-reasoning baselines; 10/91 high-reasoning rows per model | 162 successful joint requests remain; no complete high-reasoning ranking | **Incomplete** |
| **Conventional RoBERTa + Jev blend** | Prepared analysis will choose a Jev weight inside each validation fold | An earlier BERT–Jev blend improved five-fold F1 from `0.425` to `0.543` | The earlier blend hurt LOSO relative to Jev alone; the new RoBERTa blend has not been run | **Prepared, not ranked** |
| **Hybrid label-aware loss** | Adds an asymmetric majority-label term to the soft-vote loss | Runner and configuration are present | No completed result artifacts | **Method ready; evidence pending** |

The negative results are useful. Explicit definitions did not beat a standard shared output head; dropping rare labels did not reliably help the remaining labels; rarity-weighted paraphrase allocation did not beat uniform allocation; and training for 200 epochs produced overfitting rather than a late improvement.

## Repository map

```text
Code/
  TF_IDF/
    TFIDF_Ridge_Baseline.ipynb       Fast classical baseline
    outputs/                          Aggregate metrics and tuning results
  BERT_models/
    notebooks/training/               Training, tuning, CV, and long-run entry points
    notebooks/analysis/               Numbered experiment-analysis folders and navigation guide
    experiments/baseline/             BERT, BERT Large, and ModernBERT runs
    experiments/lr_epoch_tuning/      Learning-rate and scheduler experiments
    experiments/augmentation/         Original vs. augmented paired runs
    experiments/fixed_split_*/         Same-split seed and augmentation checks
    experiments/cross_validation/      Five-fold, LOSO, and ensemble results
    experiments/tapt/
      masked_language_modeling/       RoBERTa TAPT stage
      downstream_comparison/          Standard vs. TAPT classifier results
  LLM/
    llm_model_comparison_baseline.ipynb
    outputs/                          Cached prompting results
  Jev/                                Zero-shot decision model and protocol analyses
  multitask/
    high_roi_multitask_heads_evaluation.ipynb
    run_long_training.sh               Resumable multi-seed long-run launcher
  paraphrasing/
    Paraphrase_Augmentation_Experiment.ipynb
    Final_AH_One_Per_Source_Augmentation.ipynb
    outputs/                           Audits and controlled split files
  comparison/
    Model_comparison.ipynb            Cross-family comparison
Data_exploration/
  IRR-reapp-annotations.ipynb         Inter-rater reliability analysis
data/
  README.md                           Data requirements and sharing policy
EXPERIMENTS.md                        Experiment inventory and chronology
docs/experiments/                     Plain-language guides to the leading new approaches
MODEL_ARTIFACTS.md                    Model-weight storage notes
requirements-training.txt            Shared analysis/training dependencies
```

In general, `notebooks/` contains executable research code and `experiments/` or `outputs/` contains generated metrics, histories, manifests, and figures. The public result artifacts are intentionally small enough to inspect without downloading model checkpoints.

## Experimental approach

The project does not test only one model family. It moves from an interpretable classical baseline to pretrained language models, then asks whether model adaptation or data adaptation adds value. All supervised approaches predict the same eight soft labels and are evaluated on held-out data.

```mermaid
flowchart LR
    A[Annotated reappraisals] --> B[Soft-label construction]
    B --> C[Fixed train / validation / test split]
    C --> D1[TF-IDF + Ridge]
    C --> D2[Transformer fine-tuning]
    C --> D3[LLM prompting]
    D2 --> E1[Hyperparameter tuning]
    D2 --> E2[Task-adaptive pretraining]
    C --> E3[Rare-label paraphrase augmentation]
    D1 --> F[Common metrics and comparison]
    E1 --> F
    E2 --> F
    E3 --> F
    D3 --> F
```

### Approaches and research questions

| Stage | Approach | Question being tested | Evidence in this repository | Status |
|---:|---|---|---|---|
| 1 | Annotation reliability | How consistently do annotators identify each strategy? | Agreement analysis with Gwet's AC1 and Krippendorff's alpha | Analysis present |
| 2 | TF-IDF + Ridge | How far can a fast, interpretable bag-of-words baseline go? | Tuned word n-grams, soft-label regression, and validation-tuned binary thresholds | Completed |
| 3 | Transformer baselines | Do contextual encoders improve on the classical baseline? | BERT Base, BERT Large, and ModernBERT runs across seeds 13 and 42 | Completed |
| 4 | Hyperparameter tuning | How sensitive are the transformers to learning rate, scheduler, and training duration? | Controlled sweeps with early stopping and stored per-epoch histories | Completed |
| 5 | RoBERTa + TAPT | Does additional masked-language-model training on in-domain text improve downstream classification? | Standard and task-adapted RoBERTa compared with the same split and training setup | Completed for the recorded seeds |
| 6 | Paraphrase augmentation | Can label-preserving paraphrases improve the rare `A` and `H` strategies? | Controlled original-versus-augmented RoBERTa comparison across three training seeds | Completed for seeds 7, 13, and 42 |
| 7 | Fixed-split seed ensembles | Can averaging models trained with different random initializations reduce unstable predictions? | Identical train/validation/test rows across seeds, validation-tuned probability averaging, and error-correlation analysis | Completed |
| 8 | Five-fold cross-validation | Does the augmentation result hold across the full dataset rather than one favorable split? | Leakage-safe out-of-fold predictions for all 606 items, paired original/augmented runs, and bootstrap uncertainty | Completed |
| 9 | Leave-one-situation-out validation | Does the model transfer to a situation it never encountered during training? | Six LOSO folds, each withholding one complete situation | Completed |
| 10 | Long-run training | Does validation performance improve again after many epochs? | Three 200-epoch RoBERTa trajectories | Completed; shows overfitting, not grokking |
| 11 | All-source paraphrase augmentation | Is broad augmentation better than targeting only rare labels, and should extra rows favor rare labels? | Original, uniform, and balance-aware fixed-split runs across three seeds | Completed on the fixed split; robustness run pending |
| 12 | Reduced-label training | Do the six common labels improve when rare `A` and `H` are removed from the output layer? | Paired six-versus-eight-label BERT Large and RoBERTa Large runs | Completed; no clear benefit |
| 13 | Label-aware classification | Does comparing a response directly with each label definition improve learning? | Three-seed RoBERTa Large ensembles under five-fold and LOSO evaluation | Completed; conventional RoBERTa is stronger |
| 14 | LLM prompting | Can instruction-following models classify the strategies without fine-tuning? | Model screening, prompt ablations, reasoning comparison, and one validation-selected Kimi test run | Completed for the recorded conditions |
| 15 | Jev decision model | Can eight independent zero-shot decisions transfer without task-specific training? | Complete 606-item scores with five-fold and LOSO threshold analysis | Completed |
| 16 | Multitask learning | Can auxiliary prediction heads improve the shared representation? | Shared-encoder prototype | Scaffold only; training pending |

The main entry points are:

- [TF-IDF baseline](Code/TF_IDF/TFIDF_Ridge_Baseline.ipynb)
- [Transformer experiment runner](Code/BERT_models/notebooks/training/BERT_Soft_Label_Experiment_Runner.ipynb)
- [Learning-rate, scheduler, and epoch tuning](Code/BERT_models/notebooks/training/BERT_Soft_Label_LR_Epoch_Tuning.ipynb)
- [RoBERTa task-adaptive pretraining](Code/BERT_models/notebooks/training/RoBERTa_Masked_Language_Modelling_TAPT.ipynb) and [controlled downstream comparison](Code/BERT_models/notebooks/training/RoBERTa_TAPT_Comparison_Seed13.ipynb)
- [Rare-label paraphrase augmentation](Code/paraphrasing/Final_AH_One_Per_Source_Augmentation.ipynb) and [paired RoBERTa comparison](Code/BERT_models/notebooks/training/run_roberta_augmentation_comparison.py)
- [Analysis notebook guide](Code/BERT_models/notebooks/analysis/README.md)
- [Fixed-split seed and ensemble analysis](Code/BERT_models/notebooks/analysis/04_error_analysis_and_ensembling/Fixed_Split_Seed_Error_Correlation_and_Ensembling.ipynb)
- [Five-fold cross-validation](Code/BERT_models/notebooks/training/BERT_Large_Original_vs_Augmented_5Fold_CV.ipynb), [leave-one-situation-out validation](Code/BERT_models/notebooks/training/BERT_Large_Original_vs_Augmented_LOSO.ipynb), and [validation-method comparison](Code/BERT_models/notebooks/analysis/05_validation_methods/Validation_Methods_Comparison.ipynb)
- [Validation and ensemble protocol](Code/BERT_models/notebooks/analysis/04_error_analysis_and_ensembling/p/ENSEMBLING_ANALYSIS.md) and [reusable analysis utilities](Code/BERT_models/notebooks/analysis/04_error_analysis_and_ensembling/p/ensemble_validation_analysis.py)
- [Conventional RoBERTa five-fold and LOSO runner](Code/BERT_models/notebooks/training/run_conventional_roberta_cv.py)
- [Long-run RoBERTa experiment](Code/BERT_models/notebooks/training/run_roberta_grokking.py) and [executed grokking analysis](Code/BERT_models/notebooks/analysis/05_grokking/Grokking_Results_Summary.ipynb)
- [All-source paraphrase augmentation](Code/paraphrasing/BALANCED_AUGMENTATION.md)
- [Reduced-label A/H ablation](Code/BERT_models/notebooks/training/REDUCED_LABEL_COMPARISON.md)
- [Label-aware response-definition classifier](Code/BERT_models/notebooks/training/LABEL_AWARE_PIPELINE.md)
- [LLM prompting comparison notebook](Code/LLM/llm_model_comparison_baseline.ipynb), [reproducible prompting runner](Code/LLM/README.md), and [complete EQ-Bench model screen](docs/experiments/eqbench-model-screen.md)
- [Jev zero-shot decision-model baseline](Code/Jev/README.md)
- [Multitask prototype](Code/multitask/high_roi_multitask_heads_evaluation.ipynb) and [resumable launcher](Code/multitask/run_long_training.sh)
- [Annotation reliability analysis](Data_exploration/IRR-reapp-annotations.ipynb)

### What the hyperparameter experiment tested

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

### Rare-label paraphrase augmentation

The augmentation experiment tested whether adding carefully filtered paraphrases could improve the two rarest majority labels: **A (aberration)** and **H (humor)**. The seed-42 split was created before augmentation, and only training rows were eligible. Validation and test remained unchanged at 91 rows each.

For every training source with majority A or H, the pipeline generated alternative paraphrases and applied deterministic duplicate, length, and lexical-change checks followed by structured model-based checks for meaning, all eight strategy labels, added or removed content, and fluency. Exactly one passing paraphrase was selected per source; the complete original row and its soft-label and vote-count vectors were retained.

| Dataset audit | Result |
|---|---:|
| Original training rows | 424 |
| Eligible A/H sources | 23 |
| Selected synthetic rows | 23 |
| Final augmented training rows | 447 |
| Synthetic share of augmented training set | 5.1% |
| Unresolved sources | 0 |
| Candidate generations evaluated | 48 |
| Candidates passing all quality gates | 40 |

The 23 selected paraphrases had mean evaluator scores of `98.6/100` for semantic fidelity, `99.3/100` for label preservation, and `99.8/100` for fluency. These are automated quality-evaluator scores, not independent human ratings.

| Majority-positive training rows | Original | Augmented | Change |
|---|---:|---:|---:|
| A — aberration | 8 | 16 | 2.0× |
| H — humor | 15 | 30 | 2.0× |

The final model comparison used RoBERTa Large with first-token pooling, learning rate `1e-5`, a linear scheduler, batch size 4, dropout `0.5`, binomial NLL, at most 30 epochs, and early-stopping patience 6. Original and augmented conditions used the same seed-42 data split and were paired at training seeds 7, 13, and 42.

| Metric | Original training | Augmented training | Mean paired change |
|---|---:|---:|---:|
| Macro MAE ↓ | **0.131 ± 0.004** | 0.132 ± 0.003 | +0.001 |
| Mean Pearson ↑ | 0.667 ± 0.007 | **0.669 ± 0.020** | +0.002 |
| Majority macro F1 ↑ | 0.533 ± 0.043 | **0.585 ± 0.028** | +0.052 |
| A average precision ↑ | 0.781 ± 0.192 | **0.944 ± 0.096** | +0.163 |
| A F1 ↑ | 0.253 ± 0.055 | **0.453 ± 0.146** | +0.200 |
| H average precision ↑ | 0.664 ± 0.248 | **0.759 ± 0.031** | +0.095 |
| H F1 ↑ | 0.343 ± 0.302 | **0.500 ± 0.170** | +0.157 |

Augmentation raised majority macro F1 in two of the three paired runs and improved the three-seed mean by `0.052`. The targeted A and H averages also improved, while overall soft-label MAE was essentially unchanged and Pearson correlation increased only slightly. These rare-label results remain uncertain: the fixed test set contains only two majority-A and three majority-H examples, so a single prediction can move F1 substantially. The evidence supports a promising controlled result on this split, not a general claim that paraphrasing will always improve rare-label performance. See the seed-level comparisons for [seed 7](Code/BERT_models/experiments/augmentation/final_ah_one_per_source/roberta_large_augmentation_comparison_seed7.csv), [seed 13](Code/BERT_models/experiments/augmentation/final_ah_one_per_source/roberta_large_augmentation_comparison_seed13.csv), and [seed 42](Code/BERT_models/experiments/augmentation/final_ah_one_per_source/roberta_large_augmentation_comparison_seed42.csv).

### Robustness checks: ensembles, five-fold validation, and leave-one-situation-out

The initial experiments used one fixed random train/validation/test split. That is useful for fast, controlled comparisons, but a result can depend on which examples happened to enter the 91-item test set or on one lucky model initialization. The follow-up experiments therefore tested whether the conclusions survive different random seeds, different test folds, and a genuinely new situation.

The robustness suite below uses **BERT Large**, whereas the earlier three-seed augmentation table uses **RoBERTa Large**. Its absolute F1 values should therefore be compared within the robustness table—not treated as a direct continuation of the RoBERTa scores above.

#### What the three evaluation designs mean

| Evaluation design | What is held out? | Question it answers |
|---|---|---|
| Fixed split | One random set of 91 responses; all six situation prompts still occur in training | How well does the model handle more responses to these same situations? |
| Five-fold out-of-fold (OOF) | One fifth of the responses at a time; every one of the 606 items is tested exactly once | Is the in-domain result stable across the whole dataset rather than dependent on one split? |
| Leave-one-situation-out (LOSO) | All 101 responses belonging to one situation; repeated for each of the six situations | Can the model transfer to a situation whose prompt and responses were completely absent from training? |

Here, **“leave one out” means leaving out one entire situation, not one individual response**. This is a much harder generalization test. Five-fold OOF and the fixed split both allow the model to see other responses to every situation during training; LOSO does not.

All cross-validation folds contained a separate inner validation set for early stopping and threshold selection. Synthetic paraphrases were added only when their original source belonged to that fold's training set, so no source or paraphrase could leak into validation or test. The comparison used BERT Large, training seeds 7 and 13, the same model settings in both conditions, and strict-majority labels.

#### Why use a seed ensemble?

Neural models can make different predictions even with the same data and settings because their weights and batch order start randomly. The seed ensemble averages the predicted probabilities from the seed-7 and seed-13 models. One decision threshold per strategy is then chosen on validation data and frozen before evaluation. Averaging can cancel some seed-specific errors while preserving more information than majority voting over already-binarized predictions.

On the original fixed 91-item test set, the six new individual BERT-family runs had macro F1 between `0.356` and `0.401`. The strongest validation-tuned soft ensemble was the two-seed BERT Large ensemble at `0.424`. Some hard-voting combinations scored higher in the exploratory comparison, but those rules were compared on the same test set; selecting the best one after seeing its test result would be test-set overfitting. The soft-ensemble result is therefore the more defensible summary, and any final ensemble choice still needs confirmation on new data or nested/repeated cross-validation.

#### What the cross-validation results show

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

For this dataset, five-fold OOF is the best primary estimate for performance on additional responses to the known situations. LOSO should accompany any claim about transfer to new situations. With only six distinct situations, LOSO is an informative stress test rather than a precise estimate over all possible future contexts; collecting more varied situations is likely more valuable than adding many more random seeds. Detailed artifacts are in the [five-fold results](Code/BERT_models/experiments/cross_validation/multilabel_5fold/), [LOSO results](Code/BERT_models/experiments/cross_validation/loso_situation/), and [validation-method comparison](Code/BERT_models/experiments/cross_validation/validation_method_comparison/).

## Experiment tracking and visualisation

The neural experiments produce reproducible local artifacts rather than relying only on notebook output:

- each run records its model configuration, learning rate, scheduler, random seed, best epoch, and evaluation metrics;
- per-epoch training and validation losses are saved as `*_training_history.csv` files;
- early stopping restores the checkpoint with the lowest validation loss;
- the analysis notebooks turn the saved histories into learning curves and cross-run comparison tables; and
- metrics and compact result artifacts remain inspectable without downloading full model checkpoints.

Use [BERT Visualisations](Code/BERT_models/notebooks/analysis/01_baseline_results/BERT_Visualisations.ipynb) for the full visual analysis and [Important Results Summary](Code/BERT_models/notebooks/analysis/01_baseline_results/Important_Results_Summary.ipynb) for the condensed comparison. The TAPT workflow additionally exports an MLM loss curve for each run.

> **Possible next improvement — Weights & Biases:** W&B is not currently connected to these notebooks. A useful extension would be to mirror the existing configuration, loss, and metric logs to W&B for live run comparison and optional completion/failure notifications. The committed CSV and JSON files should remain the reproducible source of truth.

## Earlier experiment results and context

The table below preserves the earlier architecture, TAPT, and targeted A/H augmentation results. Macro MAE and mean Pearson evaluate the predicted soft labels. Lower MAE and higher Pearson are better. Binary macro F1 is shown with its target definition because the TF-IDF and transformer experiments do not use exactly the same binary cutoff. For the newer full-dataset and prompting results, use the [latest experiment comparison](#latest-experiment-comparison).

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

The source artifacts are the [TF-IDF model summary](Code/TF_IDF/outputs/tfidf_model_summary.csv), [per-run transformer results](Code/BERT_models/experiments/lr_epoch_tuning/important_key_results_table.csv), the RoBERTa tuning metrics for [seed 13](Code/BERT_models/experiments/lr_epoch_tuning/roberta_large_lr_1e_05_random_seed13_metrics.json) and [seed 42](Code/BERT_models/experiments/lr_epoch_tuning/roberta_large_lr_1e_05_random_seed42_metrics.json), the TAPT comparisons for [seed 13](Code/BERT_models/experiments/tapt/downstream_comparison/roberta_large_tapt_comparison_seed13_by_lr.csv) and [seed 42](Code/BERT_models/experiments/tapt/downstream_comparison/roberta_large_tapt_comparison_seed42_by_lr.csv), and the augmentation comparisons for [seed 7](Code/BERT_models/experiments/augmentation/final_ah_one_per_source/roberta_large_augmentation_comparison_seed7.csv), [seed 13](Code/BERT_models/experiments/augmentation/final_ah_one_per_source/roberta_large_augmentation_comparison_seed13.csv), and [seed 42](Code/BERT_models/experiments/augmentation/final_ah_one_per_source/roberta_large_augmentation_comparison_seed42.csv). Values above are rounded to three decimals; `±` values are sample standard deviations across the listed seeds.

### Does TAPT improve RoBERTa?

The controlled comparison across seeds 13 and 42 gives a mixed result. Values are means with sample standard deviations:

| Variant | Macro MAE ↓ | Mean Pearson ↑ | Weak-presence macro F1 ↑ | Majority macro F1 ↑ | Strong-presence macro F1 ↑ |
|---|---:|---:|---:|---:|---:|
| Standard RoBERTa Large | **0.130 ± 0.004** | **0.631 ± 0.040** | **0.703 ± 0.013** | 0.498 ± 0.064 | **0.416 ± 0.052** |
| RoBERTa Large + TAPT | 0.132 ± 0.003 | 0.620 ± 0.043 | 0.702 ± 0.009 | **0.508 ± 0.076** | 0.399 ± 0.101 |

On average, TAPT raises majority macro F1 by about `0.010`, but it worsens macro MAE by about `0.001` and mean Pearson by about `0.011`; the weak- and strong-presence averages are also slightly lower. TAPT therefore does not provide a consistent overall improvement across the two recorded seeds. The detailed seed-level metrics are in the [seed-13](Code/BERT_models/experiments/tapt/downstream_comparison/roberta_large_tapt_comparison_seed13_by_lr.csv) and [seed-42](Code/BERT_models/experiments/tapt/downstream_comparison/roberta_large_tapt_comparison_seed42_by_lr.csv) comparison tables.

