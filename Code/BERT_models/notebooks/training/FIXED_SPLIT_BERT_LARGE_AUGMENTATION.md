# Fixed-split BERT-large augmentation experiment

[Targeted A/H augmentation: original generation prompt, per-label counts, example synthetic rows and experiment findings](../../../../docs/experiments/rare-label-augmentation.md).

This runner trains BERT-large on the controlled A/H-augmented training set for
training seeds 7 and 13. It reuses the unchanged seed-42 validation and test
sets and the exact hyperparameters used by the completed original-data
BERT-large runs.

## Server setup

Copy these two files to the server training directory:

```bash
scp \
  "/Users/janniella/Desktop/Reappraisal Classification/Code/BERT_models/notebooks/training/run_fixed_split_bert_large_augmentation.py" \
  jheimig@freja:/data/nfs/projects/reappraisal_class/Code/BERT_models/notebooks/training/

scp \
  "/Users/janniella/Desktop/Reappraisal Classification/Code/BERT_models/notebooks/training/run_fixed_split_baselines.py" \
  jheimig@freja:/data/nfs/projects/reappraisal_class/Code/BERT_models/notebooks/training/
```

The second copy ensures the shared fixed-split helpers are current.

## Dry run

On Freja:

```bash
cd /data/nfs/projects/reappraisal_class
source .venv/bin/activate
export HF_HOME=/data/nfs/projects/reappraisal_class/.hf_cache

python -u Code/BERT_models/notebooks/training/run_fixed_split_bert_large_augmentation.py \
  --project-dir /data/nfs/projects/reappraisal_class \
  --training-seeds 7 13 \
  --dry-run
```

The split fingerprint must be:

```text
0bf71b949f7b9aaa96b3d083bc2e9da84b35e13c669ffd9b714b2bb65ecace42
```

## Smoke test

```bash
python -u Code/BERT_models/notebooks/training/run_fixed_split_bert_large_augmentation.py \
  --project-dir /data/nfs/projects/reappraisal_class \
  --training-seeds 7 \
  --smoke-test
```

## Full paired experiment

Run inside `tmux`:

```bash
python -u Code/BERT_models/notebooks/training/run_fixed_split_bert_large_augmentation.py \
  --project-dir /data/nfs/projects/reappraisal_class \
  --training-seeds 7 13 \
  2>&1 | tee Code/BERT_models/experiments/fixed_split_augmentation/bert_large_augmented_seeds7_13.log
```

Outputs are written to:

```text
Code/BERT_models/experiments/fixed_split_augmentation/split_seed42/
```

The paired comparison CSV contains original, augmented, and
`augmented_minus_original` rows for every seed. Validation and test prediction
files are retained for threshold, error-correlation, and ensemble analysis.
