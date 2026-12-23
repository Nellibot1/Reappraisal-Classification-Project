# Reduced-label transformer comparison

[Accessible results, worked prediction example and six-label comparisons by individual seed](../../../../docs/experiments/reduced-labels.md).

This experiment tests whether the strongest transformer models perform better
on the well-represented strategies when the two rarest majority labels are not
part of joint training.

## Compared conditions

| Condition | Training outputs | Labels used for the paired score |
|---|---|---|
| `all_8_labels` | `GM, PR, A, EJ, N, UC, V, H` | `GM, PR, EJ, N, UC, V` |
| `retained_6_labels` | `GM, PR, EJ, N, UC, V` | `GM, PR, EJ, N, UC, V` |

`A` (aberration) and `H` (humor) are removed from the reduced model's output
layer, binomial loss, validation threshold tuning, and test metrics. All 606
original examples remain in the experiment. This is intentional: because the
dataset is multilabel, removing every row that contains A or H would also throw
away supervision for the other six labels and would confound label removal with
a smaller training set.

The paired headline metrics always score the same six labels for both
conditions. Do not compare the six-label macro F1 directly with a previously
reported eight-label macro F1.

The runner can also apply the same label-head ablation to either completed
1,005-row all-source augmentation condition. Only training data are augmented;
validation and test remain original and untouched. The uniform condition is the
recommended follow-up because it produced the strongest eight-label macro F1.

## Models and controls

The default architectures are the two strongest general transformer families
in the existing tuning results:

- RoBERTa Large, learning rate `1e-5`, first-token pooling;
- BERT Large, learning rate `1e-5`.

Both use a linear scheduler, binomial negative log-likelihood, at most 30
epochs, and validation-loss early stopping with patience 6. The controlled
seed-42 split is frozen at 424 original training rows, 91 validation rows, and
91 untouched test rows; an augmented condition adds 581 training-only rows.
Training seeds 7, 13, and 42 change initialization, dropout, and batch order
without changing any row's split.

## Run

Validate the datasets and write the manifest without loading a model:

```bash
python Code/BERT_models/notebooks/training/run_reduced_label_comparison.py \
  --dry-run
```

Run a one-epoch GPU smoke test for RoBERTa Large:

```bash
python Code/BERT_models/notebooks/training/run_reduced_label_comparison.py \
  --smoke-test \
  --models roberta_large \
  --training-seeds 7
```

Run the complete paired experiment:

```bash
python Code/BERT_models/notebooks/training/run_reduced_label_comparison.py \
  --models roberta_large bert_large \
  --conditions all_8_labels retained_6_labels \
  --training-seeds 7 13 42
```

Run the requested six-label RoBERTa experiment on the uniform augmented data:

```bash
python Code/BERT_models/notebooks/training/run_reduced_label_comparison.py \
  --training-data uniform \
  --models roberta_large \
  --conditions retained_6_labels \
  --training-seeds 7 13 42
```

This uses 424 original training rows plus 581 accepted paraphrases. To use an
export outside the standard project location, pass `--data-dir PATH`.

Completed runs are skipped safely. Use `--rerun-completed` only when replacing
an existing run is intentional. A full CPU run is blocked by default because
these are large encoders; `--allow-cpu` overrides the guard.

## Outputs

Artifacts are written to:

```text
Code/BERT_models/experiments/reduced_labels/split_seed42/
```

Uniform-augmentation artifacts are kept separately in:

```text
Code/BERT_models/experiments/reduced_labels/uniform_augmented_split_seed42/
```

Each run saves its checkpoint, training history, validation-tuned thresholds,
per-label metrics, test predictions, and metrics JSON. The metrics JSON records
the exact trained and excluded labels. Each model/seed pair also produces a
`*_paired_label_ablation_seed*.csv` table with:

1. the full model rescored on the retained six labels;
2. the reduced model scored on those same labels;
3. `retained_6_minus_all_8`, the paired difference.

`paired_label_ablation_summary.csv` aggregates those rows across completed
seeds. Positive F1/correlation deltas and negative MAE/hamming-loss deltas favor
the reduced model.

