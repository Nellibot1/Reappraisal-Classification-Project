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

## Look at learning versus generalization across epochs

A low loss on training data means the model predicts the examples it has already seen well. A low validation loss means it also predicts unseen examples well. We want both to improve, not just the first one. The table shows actual mean metrics across the three saved training histories (not new runs).

| Epoch | Train loss | Validation loss | Train MAE | Validation MAE |
|---|---:|---:|---:|---:|
| 1 | 0.599 | 0.487 | 0.201 | 0.204 |
| 5 | 0.406 | 0.407 | 0.110 | 0.144 |
| 10 | 0.334 | 0.418 | 0.066 | 0.137 |
| 25 | 0.299 | 0.441 | 0.049 | 0.137 |
| 50 | 0.286 | 0.439 | 0.037 | 0.131 |
| 100 | 0.277 | 0.445 | 0.028 | 0.131 |
| 150 | 0.273 | 0.443 | 0.022 | 0.129 |
| 200 | 0.271 | 0.448 | 0.020 | 0.130 |

Continuing to optimize training examples did not produce the hypothesized later improvement on validation. That is why the normal early-stopping rule is preferable for this training setup.

## Evidence

- [Three-seed summary](../../Code/BERT_models/experiments/grokking/roberta_large_constant_200e_warmup3/long_run_summary.csv)
- [Training runner](../../Code/BERT_models/notebooks/training/run_roberta_grokking.py)
