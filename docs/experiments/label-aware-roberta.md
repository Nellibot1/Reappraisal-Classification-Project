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

## Evidence

- [Training method](../../Code/BERT_models/notebooks/training/LABEL_AWARE_PIPELINE.md)
- [Five-fold metrics](../../server-results-2026-12-15/Code/BERT_models/experiments/label_aware/multilabel_5fold/FacebookAI__roberta-large/binomial_nll/oof_seed_ensemble_metrics.json)
- [LOSO metrics](../../server-results-2026-12-17/Code/BERT_models/experiments/label_aware/loso_situation/FacebookAI__roberta-large/binomial_nll/oof_seed_ensemble_metrics.json)
- [Conventional reference](conventional-roberta.md)
