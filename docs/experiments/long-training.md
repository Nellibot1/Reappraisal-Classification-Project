# Long training: does RoBERTa eventually improve again?

## Idea

Sometimes a model memorizes its training examples before it learns a general pattern. A much later improvement in validation performance is sometimes called grokking. We wanted to check whether continuing training well past the normal stopping point would help reappraisal classification.

We trained RoBERTa Large for 200 epochs (complete passes through the training data) with a constant learning rate after a three-epoch warmup. Early stopping was disabled. The validation score was monitored over time for three training seeds.

## What actually happened?

| Training seed | Best validation-loss epoch | Lowest validation loss | Loss at epoch 200 |
|---|---:|---:|---:|
| 7 | 5 | 0.407 | 0.454 |
| 13 | 5 | 0.397 | 0.448 |
| 42 | 7 | 0.403 | 0.440 |
| Mean | — | 0.402 | 0.448 |

Lower loss is better. As a concrete example, seed 7 reached its best validation loss at epoch 5, but after 195 more epochs its loss was worse by 0.048. None of the three runs found its best validation loss in the final quarter of training.

This is evidence against extending this particular configuration to 200 epochs. It is not proof that grokking can never happen under other settings. Keep validation-based early stopping as the default.

## Evidence

- [Three-seed summary](../../Code/BERT_models/experiments/grokking/roberta_large_constant_200e_warmup3/long_run_summary.csv)
- [Training runner](../../Code/BERT_models/notebooks/training/run_roberta_grokking.py)
