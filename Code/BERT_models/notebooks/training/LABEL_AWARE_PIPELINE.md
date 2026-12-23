# Label-aware reappraisal classifier

[Plain-language comparison with conventional RoBERTa and actual held-out predictions](../../../../docs/experiments/label-aware-roberta.md).

This pipeline asks one explicit strategy question at a time while sharing one
encoder and one scalar head across all eight strategies. Each original response
becomes eight response-definition pairs, and the resulting probabilities are
pivoted back to the usual `GM, PR, A, EJ, N, UC, V, H` columns.

The pipeline uses the short definitions from the original annotation guide and
deliberately excludes its example sentences. It does not generate new text or
new labels.

## Files

- `label_aware_pipeline.py`: data expansion, one-logit model, soft-vote and
  optional hybrid losses, threshold tuning, metrics, and artifact exports.
- `run_label_aware_pipeline.py`: fixed-split, five-fold, and leave-one-situation-
  out orchestration.
- `test_label_aware_pipeline.py`: unit tests for pair construction, soft-vote
  loss, reshaping, and threshold application.

## Validate without training

Run a dry run first. It validates all vote counts, constructs the requested
folds, and writes the protocol manifest and split audits without loading a
tokenizer or model.

```bash
.venv/bin/python Code/BERT_models/notebooks/training/run_label_aware_pipeline.py \
  --protocol fixed_split \
  --dry-run
```

## Recommended first experiment

Keep the existing binomial soft-vote objective so this run isolates the effect
of the label-aware architecture:

```bash
.venv/bin/python Code/BERT_models/notebooks/training/run_label_aware_pipeline.py \
  --protocol multilabel_5fold \
  --loss-mode binomial_nll \
  --training-seeds 7 13
```

Full RoBERTa-large training should be run on a GPU. The output is written under
`Code/BERT_models/experiments/label_aware/` and includes long and wide
predictions, validation-selected thresholds, per-run histories and metrics,
out-of-fold predictions, and seed-ensemble metrics.

## Follow-up loss ablation

Only after the binomial run succeeds, repeat the same folds with the optional
hybrid asymmetric objective:

```bash
.venv/bin/python Code/BERT_models/notebooks/training/run_label_aware_pipeline.py \
  --protocol multilabel_5fold \
  --loss-mode hybrid_asymmetric \
  --hybrid-weight 0.5 \
  --training-seeds 7 13
```

The total objective is the existing binomial soft-vote loss plus a weighted
asymmetric majority-label loss that down-weights abundant easy negatives.

## Unseen-situation evaluation

```bash
.venv/bin/python Code/BERT_models/notebooks/training/run_label_aware_pipeline.py \
  --protocol loso_situation \
  --loss-mode binomial_nll \
  --training-seeds 7 13
```

## Smoke test

Use a locally cached smaller model when possible:

```bash
.venv/bin/python Code/BERT_models/notebooks/training/run_label_aware_pipeline.py \
  --protocol fixed_split \
  --model-name google-bert/bert-base-uncased \
  --training-seeds 7 \
  --smoke-test \
  --allow-cpu
```

