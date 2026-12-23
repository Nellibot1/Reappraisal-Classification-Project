# Balance-aware all-source paraphrase augmentation

[Detailed experiment results, exact generation/evaluation prompts, actual selected and rejected candidates, and per-label augmentation counts](../../docs/experiments/uniform-all-source-augmentation.md). Also see the [earlier A/H-only experiment](../../docs/experiments/rare-label-augmentation.md).

This pipeline extends the completed A/H-only experiment while leaving its
notebook and outputs unchanged. It creates two budget-matched synthetic
training conditions:

- **uniform**: every training source receives at least one paraphrase and the
  remaining budget is distributed uniformly;
- **balanced**: every source receives the same minimum, while the remaining
  budget is assigned using inverse-support soft-label rarity.

Both conditions contain exactly the same number of synthetic rows. Differences
therefore test allocation rather than total dataset size.

## Security

Never paste or save an API key in source code, a notebook, a manifest, or a CSV.
The runner reads the key only from the process environment:

```bash
export OPENROUTER_API_KEY='your-rotated-key'
```

The key is never written to an artifact. Because a key previously pasted into
chat should be considered exposed, rotate it before a full run.

## 1. Plan without API calls

```bash
.venv/bin/python Code/paraphrasing/balanced_augmentation.py plan
```

The default fixed split has 424 training sources. The default budget is one
paraphrase per source plus 37%, producing 581 synthetics in both conditions.
The plan writes quotas, split assignments, label-impact audits, and candidate
requests under `Code/paraphrasing/outputs/balanced_all_sources/`.

Useful controls:

```bash
--synthetic-budget 581
--minimum-per-source 1
--maximum-per-source 4
--candidate-buffer 1
--rarity-power 1.0
```

Use `--source-scope all` only when building a reusable pool for cross-validation
or leave-one-situation-out evaluation. In that mode all 606 sources receive a
pool target equal to `--maximum-per-source`; fold builders must still include
only candidates whose source is in the fold's training partition.

## 2. Small API smoke test

The OpenRouter-compatible model is configurable. Defaults can be overridden
without changing code:

```bash
export OPENROUTER_GENERATION_MODEL='openai/gpt-4.1-mini'
export OPENROUTER_EVALUATOR_MODEL='openai/gpt-4.1-mini'

.venv/bin/python Code/paraphrasing/balanced_augmentation.py generate \
  --max-requests 5

.venv/bin/python Code/paraphrasing/balanced_augmentation.py evaluate \
  --max-evaluations 5
```

Generation and evaluation checkpoint after every request. Repeating either
command resumes pending work rather than paying for completed requests again.

## 3. Complete generation and evaluation

```bash
.venv/bin/python Code/paraphrasing/balanced_augmentation.py generate
.venv/bin/python Code/paraphrasing/balanced_augmentation.py evaluate
.venv/bin/python Code/paraphrasing/balanced_augmentation.py export
```

Export fails if any source lacks its required number of accepted, mutually
diverse paraphrases. Inspect `unresolved_sources.csv`, then append another
candidate round for only those unresolved sources:

```bash
.venv/bin/python Code/paraphrasing/balanced_augmentation.py extend \
  --round-number 2 --additional-candidates-per-source 2
.venv/bin/python Code/paraphrasing/balanced_augmentation.py generate
.venv/bin/python Code/paraphrasing/balanced_augmentation.py evaluate
.venv/bin/python Code/paraphrasing/balanced_augmentation.py export
```

Extension prompts include exact word-count bounds and the source's already
selected paraphrases. This targets short-source length failures and asks for a
different construction without relaxing factual, tonal, or label preservation.

If an evaluator demonstrably imports a conflicting stance from the situation
instead of reading the original reappraisal literally, invalidate only that
source's cached judgments and retain the replaced rows in the reevaluation audit:

```bash
.venv/bin/python Code/paraphrasing/balanced_augmentation.py evaluate \
  --reevaluate-source-keys 64
```

Adjust quality or diversity rules only if the change was predeclared and is
reported. Do not use `--allow-incomplete` for a final experiment.

Per-label evaluation distinguishes preservation from annotation agreement.
Both `preserved_present` and `preserved_absent` satisfy the preservation gate;
whether those states reproduce the human majority labels is retained separately
as `per_label_annotation_agreement` for auditing and does not determine candidate
eligibility.

The successful export contains:

- `train_original.csv`
- `train_uniform.csv`
- `train_balanced.csv`
- `validation_unchanged.csv`
- `test_untouched.csv`
- `selected_paraphrase_pool.csv`
- quality, allocation, and provenance audits

Every synthetic row exactly copies all eight soft targets and vote-count fields
from its source. Validation and test rows are never augmented.

## 4. Train the controlled comparison

Validate the datasets without loading a model:

```bash
.venv/bin/python \
  Code/BERT_models/notebooks/training/run_balanced_augmentation_comparison.py \
  --dry-run
```

Then run the paired RoBERTa-large experiment on a GPU:

```bash
.venv/bin/python \
  Code/BERT_models/notebooks/training/run_balanced_augmentation_comparison.py \
  --training-seeds 7 13 42
```

The runner reports soft-label metrics, majority macro F1, and per-label average
precision/precision/recall/F1 for all eight strategies. Uniform and balanced
conditions are rejected unless their synthetic budgets match exactly.

## 5. Robustness stage

Only after the fixed-split comparison is complete should the candidate pool be
extended to all 606 sources. In every cross-validation or LOSO fold:

1. calculate quotas using that fold's original training rows only;
2. select candidates only for sources in the fold's training set;
3. exclude sources in inner validation and outer test;
4. tune thresholds using original validation rows only;
5. evaluate only on untouched original test rows.

This rule is necessary because the earlier A/H experiment showed that a small
fixed-split improvement did not transfer to unseen situations.
