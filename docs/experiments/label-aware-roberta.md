# Label-aware RoBERTa: do explicit definitions help a trained model?

## Idea

A conventional classifier predicts all eight strategies at the same time. The label-aware approach instead pairs each response with a single strategy definition, predicts one score, and repeats this for all eight labels using the same shared model.

For example, consider a response that treats someone spending time with other people as normal. The conventional model returns eight scores in one pass. The label-aware model sees the response with the definition of normalizing in one pass, the definition of growth mindset in another, and so on. The eight predictions can all be positive at once.

## What happened?

| Model | Five-fold majority F1 ↑ | Leave-one-situation-out F1 ↑ |
|---|---:|---:|
| Conventional RoBERTa | **0.549** | **0.481** |
| Label-aware RoBERTa | 0.513 | 0.445 |

Both protocols evaluate 606 original items. Conventional RoBERTa also wins on MAE and Pearson in both protocols.

In one actual five-fold item (paraphrased), a response treats freedom to spend time with others as natural and an opportunity to grow. Humans assigned normalizing 1.0; conventional RoBERTa scored it 0.80 and label-aware RoBERTa scored it 0.60. The label-aware model also predicted external justification at 0.41 although the human score was zero.

The additional definitions did not compensate for the extra complexity. A hybrid loss that also emphasizes majority decisions has been prepared, but no completed results are available.

## Why this differs from ordinary RoBERTa

In conventional classification a single encoder pass produces eight scores. In label-aware classification each example is paired with the natural-language definition of one strategy, and the same model produces one scalar score for that pair. For example, one pair asks whether the reappraisal treats a situation as a learning opportunity, and another pairs the identical reappraisal with the humor definition. This creates eight label-specific pairs per response, not eight new independent participant examples.

The same outer folds and training seeds allow us to compare the architecture rather than changes in held-out situations. Explicit label descriptions could help if strategy meaning is difficult to learn from the few positive examples, but they also increase the work and no longer require one forward pass for all eight labels.

| Protocol | Conventional MAE | Label-aware MAE | Conventional Pearson | Label-aware Pearson |
|---|---:|---:|---:|---:|
| Five-fold | 0.136 | 0.145 | 0.620 | 0.577 |
| LOSO | 0.148 | 0.152 | 0.522 | 0.474 |

## Worked example: how the two encoders classify the same response

This is the actual saved five-fold held-out prediction for item 1434, which is also used in the [LLM output comparison](llm-prompt-examples.md#validation-item-1434). The response interprets a friend openly sharing gathering photos as confidence in the friendship. Both encoders were evaluated with the target item outside the training fold.

| Strategy | Human fraction | Conventional score | Label-aware score | Conventional fold threshold | Conventional majority decision (1/0) |
|---|---:|---:|---:|---:|---:|
| GM | 0.000 | 0.049 | 0.020 | 0.320 | 0 |
| PR | 0.600 | 0.707 | 0.611 | 0.430 | 1 |
| A | 0.000 | 0.027 | 0.043 | 0.080 | 0 |
| EJ | 0.000 | 0.166 | 0.122 | 0.280 | 0 |
| N | 0.200 | 0.162 | 0.182 | 0.390 | 0 |
| UC | 0.000 | 0.242 | 0.300 | 0.370 | 0 |
| V | 0.400 | 0.164 | 0.062 | 0.190 | 0 |
| H | 0.000 | 0.010 | 0.001 | 0.180 | 0 |

A model may assign a high score without choosing it as a positive decision if its validation threshold is even higher. Thresholds affect binary F1, not the MAE of the original score. These are learned models, so the numbers are the actual classifier outputs, not chat answers.

## Evidence

- [Training method](../../Code/BERT_models/notebooks/training/LABEL_AWARE_PIPELINE.md)
- [Five-fold metrics](../../server-results-2026-12-15/Code/BERT_models/experiments/label_aware/multilabel_5fold/FacebookAI__roberta-large/binomial_nll/oof_seed_ensemble_metrics.json)
- [LOSO metrics](../../server-results-2026-12-17/Code/BERT_models/experiments/label_aware/loso_situation/FacebookAI__roberta-large/binomial_nll/oof_seed_ensemble_metrics.json)
- [Conventional reference](conventional-roberta.md)
