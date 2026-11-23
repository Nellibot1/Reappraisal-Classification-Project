# Fixed-split baseline reruns

`run_fixed_split_baselines.py` corrects the confounding between split seed and
training seed in the original baseline experiment.

## Design

- `--split-seed 42` creates train/validation/test membership exactly once.
- `--training-seeds 7 13 42` changes initialization, dropout, and shuffled batch
  order without changing the split.
- BERT-base, BERT-large, and ModernBERT use the learning rates and early-stopping
  settings from the original baseline runs.
- Each model tunes category-specific decision thresholds on the same validation
  set and writes row-level predictions for both validation and the same
  untouched test set. This permits ensemble selection without inspecting test.
- A split-assignment CSV, SHA-256 split fingerprint, and manifest are saved with
  the run outputs.

## Run it

Start with a dry run from any directory:

```bash
python Code/BERT_models/notebooks/training/run_fixed_split_baselines.py \
  --dry-run
```

Then perform a one-epoch GPU smoke test:

```bash
python Code/BERT_models/notebooks/training/run_fixed_split_baselines.py \
  --smoke-test \
  --training-seeds 7 \
  --models bert_base
```

Launch the complete experiment on a GPU machine:

```bash
python Code/BERT_models/notebooks/training/run_fixed_split_baselines.py \
  --split-seed 42 \
  --training-seeds 7 13 42 \
  --models bert_base bert_large modernbert
```

The previous seed-42 baseline already used this split. To minimize computation,
run only the two missing training seeds and combine them with the existing
seed-42 predictions:

```bash
python Code/BERT_models/notebooks/training/run_fixed_split_baselines.py \
  --split-seed 42 \
  --training-seeds 7 13 \
  --models bert_base bert_large modernbert
```

Run these commands from the project root. On another machine, either keep the
same repository layout or pass `--project-dir /path/to/project` (the environment
variable `REAPPRAISAL_PROJECT_DIR` is also supported).

Outputs are written below:

```text
Code/BERT_models/experiments/fixed_split_baselines/split_seed42/
```

Completed runs are skipped by default. Use `--rerun-completed` only when an
intentional retraining should overwrite/recreate an existing configuration.

## Interpretation

Once all nine runs finish, same-model seed-to-seed error correlation can be
computed across all 91 identical test items. Cross-model comparisons and voting
will also be clean because every prediction is based on the same test rows.

Do not choose ensemble members, vote cutoffs, or probability thresholds from
the test results. Use validation predictions for those choices, freeze the
ensemble, and evaluate it once on the test set.
