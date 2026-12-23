# Jev zero-shot baseline

[Detailed experiment walkthrough, exact eight-question JSON request, actual API answers and validation thresholds](../../docs/experiments/jev-zero-shot.md).

This baseline sends each `(situation, reappraisal)` item to TypeSafe Jev through
OpenRouter's Decisions API. The eight strategy labels are independent `noul`
(yes-probability) questions, so their outputs do not have to sum to one.

The default model is pinned to `typesafe/jev-1.14`. The dated model ID returned
by OpenRouter is saved with every response. The frozen seed-42 split is reused:
validation probabilities select one majority-label threshold per strategy, and
the thresholds are then applied once to the untouched test set.

## Validate without an API key

From the project root:

```bash
python Code/Jev/run_jev_baseline.py --dry-run
python -m unittest Code/Jev/test_jev_baseline.py
```

The dry run loads all 606 items, validates the 424/91/91 split, and prints one
complete OpenRouter request without sending it.

## Run later with an OpenRouter key

Keep the key out of notebooks and files:

```bash
export OPENROUTER_API_KEY="your-key"
```

First make one call from each requested split:

```bash
python Code/Jev/run_jev_baseline.py --smoke-test
```

Then score the complete validation and test sets. Successful rows are cached
immediately, so rerunning the same command resumes rather than paying twice:

```bash
python Code/Jev/run_jev_baseline.py
```

To inspect an existing cache without making API calls:

```bash
python Code/Jev/run_jev_baseline.py --evaluate-only
```

Final metrics are intentionally withheld until all 91 validation and 91 test
items are present. The full run produces:

- `jev_raw_responses.jsonl`: resumable raw-response cache;
- `jev_run_manifest.json`: model, split, and question-template hashes;
- `jev_validation_thresholds.csv`: validation-selected thresholds;
- `jev_test_predictions.csv`: row-level test predictions;
- `jev_per_label_metrics.csv`: soft-label, binary, and calibration metrics;
- `jev_reliability_bins.csv`: data for reliability diagrams;
- `jev_summary.json`: aggregate metrics, model versions, usage, and latency.

## Useful options

```bash
# Only populate validation first
python Code/Jev/run_jev_baseline.py --splits validation

# Limit a development run without changing the persistent cache format
python Code/Jev/run_jev_baseline.py --max-rows 5

# Reproduce an experiment with an older fixed decision-model version
python Code/Jev/run_jev_baseline.py --model typesafe/jev-1.13
```

Do not use the moving `~typesafe/jev-latest` alias for a publication run unless
the resolved dated model is checked and the entire experiment is completed with
one build.

## Full-dataset five-fold, LOSO, and BERT ensemble analysis

After the fixed-split run, score the 424 rows that were previously the training
split. This does **not** train Jev; it completes one zero-shot prediction table
for all 606 items:

```bash
python Code/Jev/run_jev_baseline.py --splits train
```

Then reuse those scores under the repository's existing five-fold and
leave-one-situation-out assignments:

```bash
python Code/Jev/analyze_jev_protocols.py
```

For every outer fold, the analysis selects Jev thresholds using only that
fold's inner validation rows. It also compares Jev with the original-data BERT
Large two-seed OOF ensemble, reports their error correlation, and evaluates a
probability blend. The blend's Jev weight and thresholds are selected only on
the same inner validation rows before evaluation on the untouched outer test
fold.

Outputs are written under:

```text
Code/Jev/outputs/full_protocol_analysis/
  analysis_summary.json
  multilabel_5fold/
  loso_situation/
```

Because Jev is zero-shot, its raw 606 probabilities are identical across the
two protocols. Protocol differences arise from the leakage-safe validation
thresholds and, for the ensemble, the fold-specific BERT predictions and blend
selection.

## Conventional RoBERTa + Jev ensemble

After all three conventional RoBERTa seeds are complete for five-fold and LOSO,
the prepared launcher audits every required artifact and builds a separate
RoBERTa-Jev analysis:

```bash
cd /data/nfs/projects/reappraisal_class
bash Code/Jev/run_roberta_jev_ensemble.sh
```

The audit requires exactly seeds `7`, `13`, and `42`, full 606-row OOF coverage,
matching fold assignments, and matching per-fold validation keys. For each
outer fold, the Jev weight and majority-label thresholds are chosen only on
that fold's validation rows and then applied to its untouched test rows.
Nothing is retrained and no GPU is needed.

Outputs are written under:

```text
Code/Jev/outputs/roberta_jev_analysis/
  analysis_summary.json
  multilabel_5fold/
  loso_situation/
```

To audit without writing results, run:

```bash
python Code/Jev/analyze_roberta_jev_protocols.py --dry-run
```

