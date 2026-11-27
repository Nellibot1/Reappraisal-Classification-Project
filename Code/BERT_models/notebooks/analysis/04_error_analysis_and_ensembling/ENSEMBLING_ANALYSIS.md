# Error analysis and ensembling protocol

## What “majority F1” means

The hard reference label is positive only when **more than half of the valid
annotators** marked the strategy as present:

```text
majority_positive = positive_votes > valid_votes / 2
```

With exactly five annotators this is 3/5, so a soft vote fraction of `0.60` or
higher is positive. A fixed `>= 0.60` rule is not exact when vote counts vary.
Ties (for example 2/4) are not a strict majority and are negative. Keep the
original vote fraction as a soft target/secondary metric.

“Majority F1” is F1 computed against those hard majority labels. Use
**majority macro-F1 on validation** as the primary model/checkpoint criterion so
rare strategies count equally. Always report micro-F1, per-label F1, support,
false positives, and false negatives beside it; macro-F1 is noisy for labels
with only a handful of positives.

## Keep the two thresholds separate

1. The target rule above turns annotator votes into the reference label. It is
   fixed before training and never tuned.
2. A model-score cutoff turns a probability/score into a prediction. Tune this
   on validation only, freeze it, and apply it once to test.
3. An ensemble vote cutoff is `k` votes out of `M` members. Strict majority is
   `floor(M / 2) + 1`; optionally select `k` on validation macro-F1 and freeze
   it before test.

Use one score threshold per category. Optimizing each category's validation F1
also optimizes their mean (macro-F1). On a very small validation set, repeat the
whole split/train/tune process across seeds and report mean and standard
deviation; do not tune on pooled test predictions.

## Recommended experiment matrix

For every run save item IDs, split, model family, seed, augmentation condition,
epoch/checkpoint, eight scores, and the exact target vote counts. Then:

1. Select each run's checkpoint by validation majority macro-F1.
2. Tune its per-label score cutoffs on validation and freeze them.
3. Compare BERT runs first: pairwise error phi correlation, double-fault rate,
   prediction disagreement, and per-label versions of all three.
4. Evaluate strict-majority voting and validation-selected `k`-of-`M` voting.
5. Compare normal vs augmented data within the same seed, then aggregate the
   paired deltas across seeds.
6. Plot train and validation majority macro-F1 for every epoch, including well
   after the best checkpoint. Report best epoch, final-minus-best validation
   change, and train-validation gap.
7. Treat late improvement as possible grokking only if it repeats across seeds
   and validation improves after a long plateau while training performance was
   already high. Otherwise call it delayed generalization, not grokking.

## Interpreting ensemble correlation

High error correlation and a high double-fault rate mean the members repeat the
same mistakes, so voting has little headroom. Low correlation can be useful only
when the individual models are reasonably accurate. Add weighted averaging or a
stacking layer only when it improves validation macro-F1 beyond simple voting;
correlation by itself is not evidence that a more complicated combiner helps.

The reusable functions for this protocol are in
`ensemble_validation_analysis.py`.
