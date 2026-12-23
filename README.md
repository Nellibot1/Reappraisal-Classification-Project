# Reappraisal Classification

Multilabel classification of cognitive reappraisal strategies from a situation and a written response. The dataset contains **606 responses across six situations**. Models predict human annotation fractions for eight strategies: growth mindset (GM), positive repurposing (PR), aberration (A), external justification (EJ), normalizing (N), unwarranted conclusions (UC), validation (V), and humor (H).

[Experiment guides](docs/experiments/README.md) · [Experiment history](EXPERIMENTS.md) · [Data and sharing policy](data/README.md) · [Training and analysis notebooks](Code/BERT_models/README.md)

## Latest experiment comparison

**23 December 2026 — based on the latest recovered local results.**

The most promising directions are conventional RoBERTa, uniform paraphrase augmentation, Claude Opus 5 / Fable 5 prompting, and Jev for zero-shot majority decisions.

![Latest fixed-split and full-dataset comparisons of macro MAE and majority macro F1, including targeted augmentation and the BERT–Jev blend](docs/experiments/figures/latest-experiment-comparison.png)

Figures generated from the saved experiment metrics and the December 23 reasoning-cache audit using [the figure-building script](docs/experiments/build_latest_comparison.py).

**Reading the results:** MAE measures error in human vote fractions (lower is better); Pearson and majority macro F1 should be higher. Fixed-split tests use 91 responses; five-fold out-of-fold (OOF) evaluates all 606 responses from known situations; leave-one-situation-out (LOSO) evaluates transfer to a held-out situation. Compare scores only within the same evaluation design, label set, and threshold rule.

### 1. Full-dataset leaderboard: generalization

Conventional RoBERTa Large was fine-tuned to predict all eight soft-label scores simultaneously, then ensembled across training seeds 7, 13 and 42. A label-aware alternative instead scored each response against one strategy definition at a time. Jev used eight independent zero-shot yes/no probability questions, and a separate experiment blended Jev with the earlier two-seed BERT Large model.

All approaches below evaluate the same 606 original items under each protocol. Majority decisions use fold-local validation thresholds. The leaderboard is ordered by **five-fold majority macro F1**, with a separate LOSO F1 rank.

| Five-fold rank | Approach | Five-fold MAE ↓ | Five-fold Pearson ↑ | Five-fold F1 ↑ | LOSO MAE ↓ | LOSO F1 ↑ | LOSO rank |
|---:|---|---:|---:|---:|---:|---:|---:|
| 1 | [Conventional RoBERTa (3 seeds)](docs/experiments/conventional-roberta.md) | **0.136** | **0.620** | **0.549** | **0.148** | 0.481 | 3 |
| 2 | [BERT Large + Jev blend](docs/experiments/jev-zero-shot.md#9-ensemble-experiment-original-data-bert-large--jev) | 0.186 | 0.580 | 0.543 | 0.199 | 0.512 | 2 |
| 3 | [Jev zero-shot](docs/experiments/jev-zero-shot.md) | 0.242 | 0.546 | 0.524 | 0.242 | **0.529** | 1 |
| 4 | [Label-aware RoBERTa](docs/experiments/label-aware-roberta.md) | 0.145 | 0.577 | 0.513 | 0.152 | 0.445 | 4 |

**What we learned:**

- **Conventional RoBERTa is the strongest supervised reference:** it achieves the best five-fold F1 and soft-label MAE, but F1 drops by 0.068 on unseen situations.
- **Jev leads the LOSO majority decisions**, despite much larger errors in vote-fraction estimation. It predicts the probability that a strategy applies, which is not necessarily the proportion of annotators selecting it. It is particularly promising as a complementary decision model.
- **Combining BERT with Jev works in-domain:** the blend raises five-fold F1 from 0.425 (BERT alone) to 0.543. It does not beat Jev alone in LOSO. The newer conventional RoBERTa–Jev blend has not yet been evaluated.
- Supplying explicit label definitions to a fine-tuned RoBERTa did not improve performance. The conventional eight-output architecture remains preferable.

[RoBERTa training and evaluation](docs/experiments/conventional-roberta.md) · [Jev prompts, example answers, threshold tuning and ensembles](docs/experiments/jev-zero-shot.md)

### 2. Fixed-split test leaderboard: strongest observed results

On the frozen seed-42 split, model training and prompt demonstrations used the 424 training items, settings were selected on 91 validation items, and the final runs were evaluated on 91 original test items. The table includes selected eight-label results, ordered by **majority macro F1**. RoBERTa results are means across three training seeds; Kimi uses one validation-selected prompt. The earlier targeted augmentation series is a separate experiment, not a budget-matched comparison with uniform augmentation.

| Rank | Approach | MAE ↓ | Pearson ↑ | Majority F1 ↑ | Evaluation |
|---:|---|---:|---:|---:|---|
| 1 | [Kimi K3 — definitions + one example/label](docs/experiments/kimi-few-shot.md) | **0.126** | 0.664 | **0.586** | Selected prompt, minimal reasoning |
| 2 | [RoBERTa + targeted A/H paraphrases](docs/experiments/rare-label-augmentation.md) | 0.132 | 0.669 | 0.585 | Earlier 3-seed control series |
| 3 | [RoBERTa + uniform paraphrases](docs/experiments/uniform-all-source-augmentation.md) | 0.133 | 0.670 | 0.569 | 3-seed, 581 synthetic rows |
| 4 | RoBERTa + balance-aware paraphrases | 0.132 | **0.671** | 0.553 | 3-seed, 581 synthetic rows |
| 5 | Original RoBERTa (all-source control) | 0.133 | 0.633 | 0.515 | 3-seed, no synthetic rows |

These are observed historical test scores, not a fresh independent model shoot-out. Small differences in F1 (such as 0.586 versus 0.585) should not be interpreted as a reliable superiority claim. No equivalent held-out test results are available for the newer Claude or DeBERTa settings.

#### What the augmentation experiment tested

Two larger augmentation conditions each added 581 quality-screened, label-preserving paraphrases to the 424 training originals. The uniform approach distributes paraphrases across training sources, while the balance-aware approach allocates more to sources containing rare strategies. Synthetic examples inherit their source's full soft-label vector; no synthetic responses enter validation or test.

- Uniform augmentation increases majority F1 from **0.515 to 0.569** (+0.054), compared with 0.553 for balance-aware augmentation under the same budget.
- The earlier A/H-only experiment added just 23 paraphrases, doubling the count of majority-positive A and H training examples. F1 rose from 0.533 to 0.585 in its matched RoBERTa control series, but a later BERT Large robustness experiment found a negative LOSO effect.
- The December 22 follow-up tested whether removing A and H from the output layer helps the remaining six strategies. With uniform augmentation, the eight-output model scored **0.645** F1 on those six labels, versus 0.634 for the six-output model (MAE 0.1529 vs 0.1534). This favors retaining all eight outputs. Six-label scores are not comparable with the eight-label leaderboard.

![Six-label test comparison of original versus uniform-augmented training with eight or six output labels](docs/experiments/figures/reduced-label-comparison.png)

Uniform augmentation is the more promising broad intervention for the next five-fold and LOSO runs. Its benefit is not yet demonstrated across new situations.

[Augmentation counts by label, actual paraphrases, generation and quality-evaluation prompts](docs/experiments/uniform-all-source-augmentation.md) · [Six-label results](docs/experiments/reduced-labels.md)

### 3. LLM prompting leaderboard: model selection on validation

The EQ-Bench shortlist was screened using the same zero-shot prompt. The prompt describes the eight strategy definitions and asks the model to return eight scores estimating human agreement. The three leading models were then given the same eight training demonstrations (one selected per strategy) at low reasoning effort. This tests whether examples improve the models' understanding of the annotation task without fine-tuning.

![Validation MAE and fixed-0.5 majority F1 for the six zero-shot models and all completed few-shot reasoning settings](docs/experiments/figures/eqbench-model-screen.png)

Only completed 91/91 validation runs are plotted. Fable high reasoning is excluded because the recovered cache contains only 30/91 completed items.

#### Common zero-shot prompt (91 validation responses)

| MAE rank | Model | MAE ↓ | Pearson ↑ | F1 at 0.5 ↑ |
|---:|---|---:|---:|---:|
| 1 | Claude Opus 5 | **0.147** | **0.687** | **0.708** |
| 2 | Claude Fable 5 | 0.153 | 0.675 | 0.660 |
| 3 | Kimi K3 | 0.154 | 0.658 | 0.683 |
| 4 | Claude Opus 5.5 | 0.161 | 0.662 | 0.668 |
| 5 | GPT-5.5 | 0.169 | 0.648 | 0.679 |
| 6 | Muse Wonder | 0.171 | 0.655 | 0.623 |

#### Common few-shot prompt (low reasoning, same validation responses)

| MAE rank | Model | MAE ↓ | Pearson ↑ | F1 at 0.5 ↑ | Median latency | Recorded cost (91 calls) |
|---:|---|---:|---:|---:|---:|---:|
| 1 | Claude Fable 5 | **0.133** | **0.690** | 0.699 | 2.88 s | $2.31 |
| 2 | Claude Opus 5 | 0.134 | 0.683 | **0.729** | **1.41 s** | $1.16 |
| 3 | Kimi K3 | 0.141 | 0.670 | 0.682 | 1.95 s | **$0.38** |

**What we learned:**

- Opus 5 is the strongest zero-shot model and the more balanced few-shot candidate (higher F1, lower RMSE, latency and cost than Fable). Fable has the lowest observed few-shot MAE, but the paired bootstrap confidence interval for the difference includes zero.
- Adding demonstrations reduced MAE for all three models by roughly 0.012–0.020, although some confidence-sensitive metrics worsened.
- Increasing Kimi's reasoning effort from minimal to high raised validation F1 (0.673 → 0.695) but worsened MAE (0.136 → 0.140). More reasoning did not automatically improve the main soft-label metric.
- The three other shortlisted models still need the same few-shot condition. Re-evaluation of the raw response cache confirms Opus high reasoning is complete (91/91; MAE 0.138, F1 0.729), with no reliable MAE improvement over low reasoning. Fable high reasoning is incomplete (30/91). No new Claude test results are available.

[Full model screen, prompts and comparisons](docs/experiments/eqbench-model-screen.md) · [Full few-shot prompt and actual model answers](docs/experiments/llm-prompt-examples.md) · [Reasoning follow-up](docs/experiments/llm-reasoning-followup.md)

### 4. DeBERTa-v3-large: preliminary encoder screen

DeBERTa-v3-large was fine-tuned using the same 424 training items and compared at three learning rates on the 91-item validation split. All three settings used training seed 42. The leaderboard is ranked by validation MAE, the learning-rate selection metric.

| MAE rank | Learning rate | MAE ↓ | Pearson ↑ | F1 at 0.5 ↑ |
|---:|---:|---:|---:|---:|
| 1 | 1e-5 | **0.1397** | **0.596** | **0.493** |
| 2 | 6e-6 | 0.1399 | 0.558 | 0.424 |
| 3 | 3e-6 | 0.1447 | 0.547 | 0.421 |

![DeBERTa learning-rate comparison on validation: macro MAE and fixed-0.5 majority F1](docs/experiments/figures/deberta-learning-rate.png)

The top two learning rates are almost tied on MAE. The selected DeBERTa configuration is close to the leading few-shot LLMs on validation MAE, but trails their fixed-threshold F1. Confirmation over three seeds is needed before drawing an architecture-level conclusion. This is validation evidence only, not a test result.

[Full learning-rate comparison and LLM comparison](docs/experiments/deberta-learning-rate.md)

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

## Earlier experiments: historical leaderboard

These selected configurations precede the latest fixed-split comparisons. The transformer rows are ordered by observed majority macro F1; differing split seeds and run counts prevent a strictly matched ranking. Means across multiple seeds are shown rather than cherry-picked best runs. TF-IDF uses a different binary target (vote fraction ≥ 0.60) and is shown without a rank.

| F1 rank | Model / configuration | Seeds | Macro MAE ↓ | Mean Pearson ↑ | Binary macro F1 ↑ |
|---:|---|---|---:|---:|---:|
| 1 | [RoBERTa Large — tuned linear, LR 1e-5](docs/experiments/transformer-tuning.md) | 13, 42 | 0.135 | 0.627 | **0.518** |
| 2 | [RoBERTa Large + TAPT](docs/experiments/tapt.md) | 13, 42 | 0.132 | 0.620 | 0.508 |
| 3 | RoBERTa Large — first-token control | 13, 42 | **0.130** | **0.631** | 0.498 |
| 4 | BERT Base — tuned linear, LR 3e-5 | 42 | 0.145 | 0.593 | 0.443 |
| 5 | BERT Large — tuned linear, LR 1e-5 | 13, 42 | 0.142 | 0.566 | 0.436 |
| 6 | ModernBERT Base — LR 1e-5 | 13, 42 | 0.163 | 0.443 | 0.401 |
| — | TF-IDF + tuned Ridge (different binary target) | One split | 0.163 | 0.492 | 0.400 |

The best individual tuned RoBERTa run (seed 42) achieved MAE 0.128, Pearson 0.700 and majority F1 0.570; the multi-seed mean is more representative. TAPT (additional in-domain masked-language-model training) did not consistently outperform its matched first-token control.

Other earlier findings that use different evaluation designs:

| Experiment | Comparison | Result |
|---|---|---|
| [Targeted A/H augmentation robustness (BERT Large)](docs/experiments/validation-robustness.md) | Original → augmented, five-fold F1 | 0.425 → 0.440 |
| Same BERT Large robustness experiment | Original → augmented, LOSO F1 | 0.372 → 0.313 |
| [Reduced-label training](docs/experiments/reduced-labels.md) | Eight → six outputs, original RoBERTa, scoring six labels | F1 0.593 → 0.599; MAE 0.1526 → 0.1580 |
| [200-epoch RoBERTa training](docs/experiments/long-training.md) | Best validation loss (epochs 5–7) → loss at epoch 200 | 0.402 → 0.448 (overfitting) |

See the [experiment guide index](docs/experiments/README.md) for seed-level results, full comparisons, examples and reproducible evidence.
