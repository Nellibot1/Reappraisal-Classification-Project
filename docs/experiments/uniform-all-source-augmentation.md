# All-source augmentation: promising, but uniform allocation wins

## In one sentence

This experiment paraphrases every training response and asks whether giving extra paraphrases to rare strategies works better than distributing the same synthetic-data budget uniformly.

## What it does

The frozen seed-42 split contains 424 training, 91 validation, and 91 test responses. The experiment adds exactly 581 accepted paraphrases to each augmented condition:

- **Uniform:** every source gets at least one paraphrase and the remaining budget is spread evenly.
- **Balance-aware:** every source gets at least one paraphrase, while extra rows are directed toward sources containing rarer soft labels.

Both augmented training sets contain 1,005 rows. Validation and test contain only original responses. RoBERTa Large is trained with seeds 7, 13, and 42 under each condition.

## Results

| Training data | Macro MAE ↓ | Mean Pearson ↑ | Majority macro F1 ↑ |
|---|---:|---:|---:|
| Original 424 rows | 0.133 | 0.633 | 0.515 |
| Uniform 1,005 rows | 0.133 | 0.670 | **0.569** |
| Balance-aware 1,005 rows | **0.132** | **0.671** | 0.553 |

Both augmented conditions improve the fixed-split mean F1, but the simpler uniform allocation is better by `0.016`. The evidence therefore supports broad paraphrasing more than the inverse-rarity allocation rule.

## A concrete paraphrase

One original response says:

> “The father probably hasn't seen his children and grandchildren in some time and wanted to check in on them.”

An accepted paraphrase says:

> “Your father likely hasn’t had the chance to visit his children and grandchildren recently and came by to see how everyone was doing.”

The wording changes while the intended positive repurposing and external justification labels are kept. Every synthetic row copies its source's complete soft-label vector; it does not create new annotations.

## Why it is promising

- The improvement is replicated across three training seeds on a controlled split.
- It helps overall majority F1 rather than only the two rarest labels.
- Uniform allocation is easy to explain and avoids a complicated rarity-weighting rule that did not win here.

## Why it is still preliminary

The result uses one 91-item test set. The earlier A/H-only augmentation looked helpful on a fixed split but became harmful under LOSO (`-0.058` macro F1). Adding many paraphrases can reinforce situation-specific language, and 581 synthetic rows may magnify any label-preservation mistakes. The fixed-split result should therefore be treated as a reason to run cross-validation, not as the final winner.

## Best next step

Build the paraphrase pool for all 606 original items, then select training-only sources separately inside each five-fold and LOSO fold. Compare uniform augmentation with the unaugmented conventional RoBERTa reference before spending effort on a more complex allocation rule.

## Evidence

- [Three-seed aggregate metrics](../../server-results-2026-12-15/evaluation/condition_metrics_summary.csv)
- [Per-seed paired changes](../../server-results-2026-12-15/evaluation/paired_deltas_by_seed.csv)
- [Selected paraphrase audit](../../server-results-2026-12-15/augmentation-data/selected_paraphrase_pool.csv)
- [Method and reproduction guide](../../Code/paraphrasing/BALANCED_AUGMENTATION.md)

## December 22 follow-up

Training with uniform augmentation but only six outputs reached majority F1 0.634 when evaluated on those same six labels. The eight-output augmented model reached 0.645 on the six-label comparison. Keeping all eight outputs is still preferable. See the [matched six-label results](reduced-labels.md).
