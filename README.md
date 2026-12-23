# Reappraisal Classification

Multilabel classification of cognitive reappraisal strategies from a situation and a written response. The dataset contains **606 responses across six situations**. Models predict human annotation fractions for eight strategies: growth mindset (GM), positive repurposing (PR), aberration (A), external justification (EJ), normalizing (N), unwarranted conclusions (UC), validation (V), and humor (H).

[Experiment guides](docs/experiments/README.md) · [Experiment history](EXPERIMENTS.md) · [Data and sharing policy](data/README.md) · [Training and analysis notebooks](Code/BERT_models/README.md)

## Latest experiment comparison

**23 December 2026 — based on the latest recovered local results.**

The most promising directions are conventional RoBERTa, uniform paraphrase augmentation, Claude Opus 5 / Fable 5 prompting, and Jev for zero-shot majority decisions.

![Three-panel comparison of fixed-split error, fixed-split majority F1, and five-fold versus unseen-situation majority F1](docs/experiments/figures/latest-experiment-comparison.png)

**Reading the results:** MAE measures error in human vote fractions (lower is better); Pearson and majority macro F1 should be higher. Fixed-split tests use 91 responses; five-fold out-of-fold (OOF) evaluates all 606 responses from known situations; leave-one-situation-out (LOSO) evaluates transfer to a held-out situation. Compare scores only within the same evaluation design, label set, and threshold rule.

### 1. Conventional RoBERTa and Jev: generalization

RoBERTa Large predicts all eight labels with a three-seed ensemble. Jev scores each strategy independently without task-specific training; its decision thresholds are selected within validation folds.

| Approach | Five-fold MAE ↓ | Five-fold Pearson ↑ | Five-fold F1 ↑ | LOSO F1 ↑ |
|---|---:|---:|---:|---:|
| [Conventional RoBERTa](docs/experiments/conventional-roberta.md) | **0.136** | **0.620** | **0.549** | 0.481 |
| [Jev zero-shot](docs/experiments/jev-zero-shot.md) | 0.242 | 0.546 | 0.524 | **0.529** |

**Result:** RoBERTa is the strongest fully cross-validated supervised reference. Jev is stronger on unseen-situation majority decisions, but its raw scores are less accurate estimates of annotator agreement.

### 2. Uniform all-source augmentation

Added 581 label-preserving paraphrases to the 424 original training responses; validation and test remained original. These are three-seed averages on the frozen 91-item test set with validation-selected thresholds.

| RoBERTa training | MAE ↓ | Pearson ↑ | Majority F1 ↑ |
|---|---:|---:|---:|
| Original | 0.133 | 0.633 | 0.515 |
| Uniform augmentation | 0.133 | 0.670 | **0.569** |
| Balance-aware augmentation | **0.132** | **0.671** | 0.553 |

**Result:** Uniform augmentation improves F1 by 0.054. The December 22 six-label follow-up also favors keeping all eight outputs (0.645 vs. 0.634 F1 on the same six retained labels). Five-fold and LOSO confirmation of uniform augmentation is still pending.

[Augmentation method, label counts and actual paraphrases](docs/experiments/uniform-all-source-augmentation.md) · [Six-label comparison](docs/experiments/reduced-labels.md)

### 3. LLM prompting: Claude Opus 5 and Fable 5

Six shortlisted models received the same zero-shot prompt; Opus 5 led that screen. The top three models were then tested with definitions and one training example per label at low reasoning effort.

![Two-panel comparison of macro MAE and majority macro F1 for the six EQ-Bench shortlisted models](docs/experiments/figures/eqbench-model-screen.png)

| Common few-shot condition (91 validation items) | MAE ↓ | Pearson ↑ | F1 at 0.5 ↑ |
|---|---:|---:|---:|
| Claude Opus 5 | 0.134 | 0.683 | **0.729** |
| Claude Fable 5 | **0.133** | **0.690** | 0.699 |
| Kimi K3 | 0.141 | 0.670 | 0.682 |

**Result:** The paired bootstrap does not resolve the small MAE difference between Fable and Opus; Opus is the more balanced candidate on F1, RMSE, latency and cost. Kimi's historical selected-prompt test result remains strong (MAE 0.126, F1 0.586), but does not establish a fair test-set winner across all LLMs. Claude high-reasoning runs are incomplete in the local snapshot (10/91 items per model); three shortlisted models still need the common few-shot condition.

[Full model screen, prompts and comparisons](docs/experiments/eqbench-model-screen.md) · [Actual LLM answers and ablations](Code/LLM/LLM_PROMPTING_EXPERIMENTS.md) · [Reasoning follow-up](docs/experiments/llm-reasoning-followup.md)

### 4. DeBERTa-v3-large learning-rate screen

Three learning rates were tested on the same 91 validation items. The best observed setting (1e-5) achieved **MAE 0.1397**, Pearson 0.596, and F1 0.493 at a fixed 0.5 threshold. The 6e-6 setting was almost tied on MAE (0.1399). This is a one-seed validation screen, not a held-out test result. [Full learning-rate comparison](docs/experiments/deberta-learning-rate.md)

### Current priorities

1. Confirm uniform eight-output augmentation using five-fold OOF and LOSO.
2. Finish the common LLM few-shot and high-reasoning comparisons; evaluate the selected model on fresh data.
3. Confirm DeBERTa over three seeds and evaluate the proposed fold-local RoBERTa–Jev blend.

```mermaid
flowchart TD
    A[What matters most?] -->|Accurate soft scores across all 606 items| B[Conventional RoBERTa]
    A -->|No training and a quick strong baseline| C[Claude Opus 5 / Fable 5 for validation; Kimi historical test]
    A -->|No training and transfer to an unseen situation| D[Jev zero-shot decisions]
    A -->|Improving a trained model with more text| E[Uniform all-source paraphrases]
    E --> F[Confirm with five-fold OOF]
    E --> G[Confirm with LOSO]
```

## Experimental approach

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

[All experiment guides](docs/experiments/README.md) · [Visual analysis notebooks](Code/BERT_models/notebooks/analysis/01_baseline_results/BERT_Visualisations.ipynb) · [Model artifacts](MODEL_ARTIFACTS.md)

## Earlier experiment results

Selected historical results and what they established. Fixed-split metrics below come from different run series and are not a matched ranking; detailed protocols and seed-level comparisons are in the linked guides. F1 uses strict-majority human labels except for TF-IDF (vote fraction ≥ 0.60).

| Earlier experiment | Main result | Conclusion / detailed report |
|---|---|---|
| TF-IDF + tuned Ridge | MAE 0.163; Pearson 0.492; binary F1 0.400 | Lightweight baseline with a different binary target. [Baseline and tuning](docs/experiments/transformer-tuning.md) |
| BERT / ModernBERT / RoBERTa tuning | Best individual RoBERTa run: MAE 0.128; Pearson 0.700; F1 0.570 | RoBERTa led tuning; results were seed-sensitive. [Detailed comparison](docs/experiments/transformer-tuning.md) |
| RoBERTa + TAPT | MAE 0.132 vs. 0.130 without TAPT; F1 0.508 vs. 0.498 | No consistent improvement across two seeds. [TAPT](docs/experiments/tapt.md) |
| Targeted A/H paraphrases | Fixed-split RoBERTa F1 0.533 → 0.585 | Promising fixed-split gain on rare labels. [Prompts, counts and examples](docs/experiments/rare-label-augmentation.md) |
| BERT Large robustness | A/H augmentation: five-fold F1 0.425 → 0.440; LOSO 0.372 → 0.313 | Gain did not transfer to unseen situations. [Robustness and ensembles](docs/experiments/validation-robustness.md) |
| Label-aware RoBERTa | Five-fold F1 0.513; LOSO 0.445 | Weaker than conventional RoBERTa. [Experiment](docs/experiments/label-aware-roberta.md) |
| Reduced-label training | Original RoBERTa six-label F1 0.593 → 0.599; MAE worsened | No consistent benefit from dropping A/H. [Ablation](docs/experiments/reduced-labels.md) |
| 200-epoch RoBERTa | Best validation loss at epochs 5–7 | Extended training overfit; early stopping preferred. [Long training](docs/experiments/long-training.md) |
