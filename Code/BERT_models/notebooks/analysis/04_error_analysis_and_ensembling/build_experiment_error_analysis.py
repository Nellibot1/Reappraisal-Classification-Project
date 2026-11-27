"""Build the cross-experiment error-analysis and ensembling notebook.

Keeping the notebook source in small named cells makes the generated report
straightforward to update without hand-editing notebook JSON.
"""

from pathlib import Path

import nbformat as nbf


HERE = Path(__file__).resolve().parent
OUTPUT = HERE / "Experiment_Error_Analysis_and_Ensembling.ipynb"


def md(text: str):
    return nbf.v4.new_markdown_cell(text.strip())


def code(text: str):
    return nbf.v4.new_code_cell(text.strip())


cells = [
    md(
        r"""
# Cross-experiment error analysis and ensembling

This notebook turns the saved BERT, ModernBERT, and RoBERTa artifacts into an understandable diagnostic report. It is designed to answer four questions:

1. **What does majority F1 mean, and which thresholds were used?**
2. **Which categories and examples do the models get wrong?**
3. **Do different models make the same mistakes, or could an ensemble help?**
4. **What do the existing training histories and augmentation runs already tell us?**

The default run is read-only and does **not** train a model or overwrite an experiment artifact.

## Scientific guardrail

The saved row-level prediction files are test predictions. They are useful for understanding completed experiments, but they must not be used to choose a new model, ensemble, or threshold and then be reported as an unbiased test result. The optional validation-inference section reconstructs validation predictions from saved checkpoints. Once those files exist, this notebook tunes an ensemble on validation and evaluates it once on test.

Throughout the notebook:

- **descriptive/exploratory** means we are inspecting saved test results;
- **selection/confirmatory** means a choice is made on validation and then frozen before test evaluation.
"""
    ),
    md(
        r"""
## 1. Setup and analysis choices

The six default runs share the seed-42 test split: three encoder families, the tuned RoBERTa run, and the paired original-versus-augmented RoBERTa runs. Change `RUN_PATHS` if a different controlled comparison is needed.

`RUN_VALIDATION_INFERENCE` is deliberately `False`. Turning it on loads large checkpoints and pretrained encoders, so it should normally be run on a machine with enough memory (preferably a GPU). It performs inference only—no optimizer or training loop is created.
"""
    ),
    code(
        r"""
from pathlib import Path
from itertools import combinations
import json
import math
import os
import re
import warnings

os.environ.setdefault("MPLCONFIGDIR", "/tmp/reappraisal-matplotlib-cache")

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from IPython.display import display, Markdown
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)

pd.set_option("display.max_columns", 100)
pd.set_option("display.max_colwidth", 120)
sns.set_theme(style="whitegrid", context="notebook")

LABELS = ["GM", "PR", "A", "EJ", "N", "UC", "V", "H"]
LABEL_NAMES = {
    "GM": "growth mindset",
    "PR": "positive repurposing",
    "A": "aberration",
    "EJ": "external justification",
    "N": "normalizing",
    "UC": "unwarranted conclusions",
    "V": "validation",
    "H": "humor",
}
SCHEME = "majority"
THRESHOLD_GRID = np.arange(0.05, 0.96, 0.05)


def find_project_root(start: Path | None = None) -> Path:
    # Find the repository root whether the notebook starts there or in its own folder.
    start = (start or Path.cwd()).resolve()
    for candidate in [start, *start.parents]:
        if (candidate / "data" / "annotate-lime.csv").exists():
            return candidate
    raise FileNotFoundError("Could not find data/annotate-lime.csv above the current directory.")


PROJECT_ROOT = find_project_root()
EXPERIMENTS = PROJECT_ROOT / "Code" / "BERT_models" / "experiments"
ANALYSIS_DIR = (
    PROJECT_ROOT
    / "Code"
    / "BERT_models"
    / "notebooks"
    / "analysis"
    / "04_error_analysis_and_ensembling"
)
DERIVED_VALIDATION_DIR = ANALYSIS_DIR / "derived_validation_predictions"

RUN_PATHS = {
    "BERT base": EXPERIMENTS / "baseline/bert_base_uncased/seed42/bert_base_uncased_random_seed42_test_predictions.csv",
    "BERT large": EXPERIMENTS / "baseline/bert_large_uncased/seed42/bert_large_uncased_random_seed42_test_predictions.csv",
    "ModernBERT": EXPERIMENTS / "baseline/modernbert_base/seed42/modernbert_base_random_seed42_test_predictions.csv",
    "RoBERTa large": EXPERIMENTS / "lr_epoch_tuning/roberta_large_lr_1e_05_random_seed42_test_predictions.csv",
    "RoBERTa original": EXPERIMENTS / "augmentation/final_ah_one_per_source/roberta_large_original_lr_1e_05_paired_seed42_test_predictions.csv",
    "RoBERTa A/H augmented": EXPERIMENTS / "augmentation/final_ah_one_per_source/roberta_large_augmented_ah_lr_1e_05_paired_seed42_test_predictions.csv",
}
RUN_PATHS = {name: path for name, path in RUN_PATHS.items() if path.exists()}

FOCUS_MODEL = "RoBERTa original"
FOCUS_LABEL = "A"
TOP_N_EXAMPLES = 8
RUN_VALIDATION_INFERENCE = False
SAVE_DERIVED_TABLES = False

print("Project root:", PROJECT_ROOT)
print("Available selected runs:", len(RUN_PATHS))
if len(RUN_PATHS) < 2:
    raise RuntimeError("At least two prediction files are required for the comparison.")
"""
    ),
    md(
        r"""
## 2. What artifacts are available?

Each trained run may have several complementary artifacts:

- `test_predictions.csv`: row-level text, true scores, predicted probabilities, and thresholded decisions;
- `threshold_tuning.csv`: the prediction threshold chosen on validation for each category;
- `soft_metrics.csv`: per-category continuous-score errors and correlations;
- `training_history.csv`: train and validation loss by epoch;
- `metrics.json`: configuration and aggregate results;
- `best_model.pt`: the best validation-loss checkpoint.

The inventory below counts artifacts, excluding smoke tests. A missing validation-prediction count is expected: the original training notebooks computed validation probabilities but did not save them row by row.
"""
    ),
    code(
        r"""
def artifact_paths(pattern: str) -> list[Path]:
    return sorted(p for p in EXPERIMENTS.rglob(pattern) if "smoke_test" not in p.parts)


inventory = pd.DataFrame(
    [
        ("row-level test predictions", len(artifact_paths("*_test_predictions.csv"))),
        ("row-level validation predictions", len(artifact_paths("*_validation_predictions.csv"))),
        ("threshold tables", len(artifact_paths("*_threshold_tuning.csv"))),
        ("soft-metric tables", len(artifact_paths("*_soft_metrics.csv"))),
        ("training histories", len(artifact_paths("*_training_history.csv"))),
        ("best classifier checkpoints", len(artifact_paths("*_best_model.pt"))),
    ],
    columns=["artifact", "count"],
)
display(inventory)


def companion_path(prediction_path: Path, suffix: str) -> Path:
    stem = prediction_path.name.removesuffix("_test_predictions.csv")
    return prediction_path.with_name(stem + suffix)


registry_rows = []
for name, path in RUN_PATHS.items():
    frame = pd.read_csv(path, usecols=["key"])
    registry_rows.append(
        {
            "run": name,
            "rows": len(frame),
            "unique_keys": frame["key"].nunique(),
            "threshold_table": companion_path(path, "_threshold_tuning.csv").exists(),
            "training_history": companion_path(path, "_training_history.csv").exists(),
            "checkpoint": companion_path(path, "_best_model.pt").exists(),
            "path": str(path.relative_to(PROJECT_ROOT)),
        }
    )
registry = pd.DataFrame(registry_rows)
display(registry)
"""
    ),
    md(
        r"""
## 3. Majority labels and validation-selected thresholds

There are two different thresholds, and confusing them changes the interpretation of the reported F1:

1. **Ground-truth majority rule.** A category is present when `positive_votes > valid_votes / 2`. With five valid annotators, this requires 3/5 votes, so the smallest positive soft score is 0.6. With six annotators it requires 4/6, because 3/6 is only a tie.
2. **Model decision threshold.** A probability becomes a positive prediction when it is at least a category-specific threshold. The training code searches 0.05 through 0.95 on validation and maximizes that category's F1. The selected threshold is then frozen for test.

The current code uses one threshold per category and run—not one universal “majority F1 threshold.” Because the grid is searched in ascending order and updates only for a strictly better F1, tied optima keep the lower threshold. This slightly favors recall in ties.
"""
    ),
    code(
        r"""
vote_rule = pd.DataFrame(
    [
        {
            "valid_votes": n,
            "minimum_positive_votes": math.floor(n / 2) + 1,
            "minimum_observable_soft_score": (math.floor(n / 2) + 1) / n,
        }
        for n in range(3, 8)
    ]
)
display(vote_rule.style.format({"minimum_observable_soft_score": "{:.3f}"}))

threshold_rows = []
for run_name, prediction_path in RUN_PATHS.items():
    path = companion_path(prediction_path, "_threshold_tuning.csv")
    if not path.exists():
        continue
    table = pd.read_csv(path)
    table = table.loc[table["scheme"].eq(SCHEME)].copy()
    table.insert(0, "run", run_name)
    threshold_rows.append(table)

thresholds_long = pd.concat(threshold_rows, ignore_index=True)
threshold_pivot = thresholds_long.pivot(index="run", columns="label", values="threshold").reindex(columns=LABELS)
validation_f1_pivot = thresholds_long.pivot(index="run", columns="label", values="validation_f1").reindex(columns=LABELS)

display(Markdown("**Validation-selected probability thresholds**"))
display(threshold_pivot.style.format("{:.2f}").background_gradient(cmap="viridis", axis=None))
display(Markdown("**F1 attained on validation while selecting those thresholds**"))
display(validation_f1_pivot.style.format("{:.3f}").background_gradient(cmap="Blues", axis=None))
"""
    ),
    md(
        r"""
### Reading the threshold table

Large variation across categories is not automatically a problem: different output heads can have different calibration. Large variation across seeds for the same category is more concerning because it can indicate that the validation sample is too small, especially for rare positives. Always show the number of positives beside F1.
"""
    ),
    md(
        r"""
## 4. Row-level error table

The next cell reshapes the wide prediction files into one row per example, category, and model. This makes false positives and false negatives easy to count and inspect.

- **False positive (FP):** the model predicts the category, but it does not meet the majority annotation rule.
- **False negative (FN):** the category meets the majority rule, but the model misses it.
- **Soft absolute error:** the absolute difference between predicted probability and the observed annotator proportion. This retains more information than the binary decision.
"""
    ),
    code(
        r"""
def load_prediction_runs(paths: dict[str, Path]) -> dict[str, pd.DataFrame]:
    runs = {}
    for name, path in paths.items():
        frame = pd.read_csv(path)
        required = {"key", "SITUATION", "REAPPRAISAL"}
        for label in LABELS:
            required |= {
                f"{label}_true_score",
                f"{label}_score",
                f"{label}_{SCHEME}_true_binary",
                f"{label}_{SCHEME}_pred_binary",
            }
        missing = required - set(frame.columns)
        if missing:
            raise ValueError(f"{name} is missing {sorted(missing)}")
        runs[name] = frame.sort_values("key").reset_index(drop=True)
    return runs


def predictions_to_long(runs: dict[str, pd.DataFrame]) -> pd.DataFrame:
    pieces = []
    for run_name, frame in runs.items():
        for label in LABELS:
            part = frame[
                ["key", "SITUATION", "REAPPRAISAL", f"{label}_true_score", f"{label}_score",
                 f"{label}_{SCHEME}_true_binary", f"{label}_{SCHEME}_pred_binary"]
            ].copy()
            part.columns = ["key", "SITUATION", "REAPPRAISAL", "true_score", "score", "y_true", "y_pred"]
            part.insert(0, "run", run_name)
            part.insert(1, "label", label)
            part["strategy"] = LABEL_NAMES[label]
            part["soft_absolute_error"] = (part["score"] - part["true_score"]).abs()
            part["error"] = part["y_true"].ne(part["y_pred"]).astype(int)
            part["error_type"] = np.select(
                [
                    part["y_true"].eq(1) & part["y_pred"].eq(1),
                    part["y_true"].eq(0) & part["y_pred"].eq(0),
                    part["y_true"].eq(0) & part["y_pred"].eq(1),
                    part["y_true"].eq(1) & part["y_pred"].eq(0),
                ],
                ["TP", "TN", "FP", "FN"],
                default="?",
            )
            pieces.append(part)
    return pd.concat(pieces, ignore_index=True)


runs = load_prediction_runs(RUN_PATHS)
reference_keys = set(next(iter(runs.values()))["key"])
alignment = pd.DataFrame(
    {
        "run": list(runs),
        "same_key_set_as_first_run": [set(frame["key"]) == reference_keys for frame in runs.values()],
        "n_keys": [frame["key"].nunique() for frame in runs.values()],
    }
)
display(alignment)
if not alignment["same_key_set_as_first_run"].all():
    raise ValueError("Selected runs do not share the same evaluation examples; use a controlled common split.")

long_predictions = predictions_to_long(runs)
display(long_predictions.head())
"""
    ),
    md(
        r"""
## 5. Per-category performance and class size

Macro-F1 gives every category the same weight, but it does not show whether one category has only two positive examples. The table therefore reports support, confusion counts, precision, recall, F1, average precision, and continuous-score MAE together.

Average precision uses the unthresholded scores. It is useful for asking whether positives tend to rank above negatives, even when the selected cutoff is imperfect.
"""
    ),
    code(
        r"""
def metric_row(group: pd.DataFrame) -> pd.Series:
    y_true = group["y_true"].to_numpy(dtype=int)
    y_pred = group["y_pred"].to_numpy(dtype=int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    ap = average_precision_score(y_true, group["score"]) if np.unique(y_true).size == 2 else np.nan
    return pd.Series(
        {
            "n": len(group),
            "positive_support": int(y_true.sum()),
            "predicted_positive": int(y_pred.sum()),
            "TP": int(tp),
            "FP": int(fp),
            "FN": int(fn),
            "TN": int(tn),
            "precision": precision_score(y_true, y_pred, zero_division=0),
            "recall": recall_score(y_true, y_pred, zero_division=0),
            "f1": f1_score(y_true, y_pred, zero_division=0),
            "average_precision": ap,
            "soft_mae": np.mean(np.abs(group["score"] - group["true_score"])),
        }
    )


per_label_metrics = (
    long_predictions.groupby(["run", "label"], sort=False)
    .apply(metric_row, include_groups=False)
    .reset_index()
)
per_label_metrics["label"] = pd.Categorical(per_label_metrics["label"], categories=LABELS, ordered=True)
per_label_metrics = per_label_metrics.sort_values(["run", "label"])

macro_summary = (
    per_label_metrics.groupby("run", sort=False)
    .agg(
        macro_f1=("f1", "mean"),
        mean_average_precision=("average_precision", "mean"),
        macro_soft_mae=("soft_mae", "mean"),
        total_FP=("FP", "sum"),
        total_FN=("FN", "sum"),
    )
    .sort_values("macro_f1", ascending=False)
)
display(Markdown("**Overall descriptive test summary**"))
display(macro_summary.style.format({"macro_f1": "{:.3f}", "mean_average_precision": "{:.3f}", "macro_soft_mae": "{:.3f}"}))

f1_matrix = per_label_metrics.pivot(index="run", columns="label", values="f1").reindex(columns=LABELS)
support_matrix = per_label_metrics.pivot(index="run", columns="label", values="positive_support").reindex(columns=LABELS)

fig, axes = plt.subplots(1, 2, figsize=(15, max(4, 0.55 * len(runs) + 2)))
sns.heatmap(f1_matrix, annot=True, fmt=".2f", vmin=0, vmax=1, cmap="Blues", ax=axes[0])
axes[0].set_title("Majority F1 by model and category")
sns.heatmap(support_matrix, annot=True, fmt=".0f", cmap="YlOrBr", ax=axes[1], cbar=False)
axes[1].set_title("Number of majority-positive test examples")
for ax in axes:
    ax.set_xlabel("Category")
    ax.set_ylabel("")
plt.tight_layout()
plt.show()

display(per_label_metrics.loc[per_label_metrics["run"].eq(FOCUS_MODEL)].reset_index(drop=True))
"""
    ),
    md(
        r"""
## 6. Read the mistakes themselves

Aggregate scores cannot reveal whether mistakes share a linguistic or conceptual pattern. This view shows the most confident false positives and false negatives for a chosen model and category.

For false positives, high predicted scores are shown first. For false negatives, low predicted scores are shown first. Change `FOCUS_MODEL`, `FOCUS_LABEL`, and `TOP_N_EXAMPLES` in the setup cell to explore other cases.
"""
    ),
    code(
        r"""
def show_error_examples(model: str, label: str, n: int = 8) -> None:
    subset = long_predictions.loc[
        long_predictions["run"].eq(model) & long_predictions["label"].eq(label)
    ].copy()
    columns = ["key", "error_type", "true_score", "score", "SITUATION", "REAPPRAISAL"]
    false_positives = subset.loc[subset["error_type"].eq("FP")].sort_values("score", ascending=False).head(n)
    false_negatives = subset.loc[subset["error_type"].eq("FN")].sort_values("score", ascending=True).head(n)
    display(Markdown(f"### {model} — {label}: {LABEL_NAMES[label]}"))
    display(Markdown(f"**False positives ({len(false_positives)} shown)**"))
    display(false_positives[columns].style.format({"true_score": "{:.2f}", "score": "{:.3f}"}))
    display(Markdown(f"**False negatives ({len(false_negatives)} shown)**"))
    display(false_negatives[columns].style.format({"true_score": "{:.2f}", "score": "{:.3f}"}))


show_error_examples(FOCUS_MODEL, FOCUS_LABEL, TOP_N_EXAMPLES)
"""
    ),
    md(
        r"""
## 7. Do the models make correlated errors?

Prediction correlation and error correlation answer different questions:

- **Score correlation:** do two models assign similar probabilities?
- **Error correlation (phi):** are they wrong on the same example-category decisions?
- **Error Jaccard:** among decisions where at least one model is wrong, what fraction are wrong for both?
- **Disagreement rate:** how often do their final binary predictions differ?

For an ensemble, strong individual performance plus lower error overlap is generally desirable. Strongly correlated errors leave voting with little to correct. Correlations are computed only after checking that the same keys are aligned.
"""
    ),
    code(
        r"""
def safe_corr(a: np.ndarray, b: np.ndarray) -> float:
    if np.std(a) == 0 or np.std(b) == 0:
        return np.nan
    return float(np.corrcoef(a, b)[0, 1])


def aligned_pair(a: pd.DataFrame, b: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    common = sorted(set(a["key"]) & set(b["key"]))
    if len(common) != len(a) or len(common) != len(b):
        raise ValueError("Pairwise diagnostics require identical key sets.")
    return a.set_index("key").loc[common], b.set_index("key").loc[common]


pair_rows = []
pair_label_rows = []
for name_a, name_b in combinations(runs, 2):
    a, b = aligned_pair(runs[name_a], runs[name_b])
    score_correlations = []
    error_a, error_b, pred_a, pred_b = [], [], [], []
    for label in LABELS:
        score_correlations.append(a[f"{label}_score"].corr(b[f"{label}_score"]))
        ya = a[f"{label}_{SCHEME}_pred_binary"].to_numpy(dtype=int)
        yb = b[f"{label}_{SCHEME}_pred_binary"].to_numpy(dtype=int)
        truth = a[f"{label}_{SCHEME}_true_binary"].to_numpy(dtype=int)
        label_error_a = (ya != truth).astype(int)
        label_error_b = (yb != truth).astype(int)
        label_either_wrong = np.logical_or(label_error_a == 1, label_error_b == 1).sum()
        label_both_wrong = np.logical_and(label_error_a == 1, label_error_b == 1).sum()
        pair_label_rows.append(
            {
                "model_a": name_a,
                "model_b": name_b,
                "label": label,
                "score_correlation": score_correlations[-1],
                "error_phi": safe_corr(label_error_a, label_error_b),
                "error_jaccard": label_both_wrong / label_either_wrong if label_either_wrong else np.nan,
                "disagreement_rate": np.mean(ya != yb),
                "both_wrong": int(label_both_wrong),
                "either_wrong": int(label_either_wrong),
            }
        )
        error_a.extend(ya != truth)
        error_b.extend(yb != truth)
        pred_a.extend(ya)
        pred_b.extend(yb)
    error_a = np.asarray(error_a, dtype=int)
    error_b = np.asarray(error_b, dtype=int)
    pred_a = np.asarray(pred_a, dtype=int)
    pred_b = np.asarray(pred_b, dtype=int)
    both_wrong = np.logical_and(error_a == 1, error_b == 1).sum()
    either_wrong = np.logical_or(error_a == 1, error_b == 1).sum()
    pair_rows.append(
        {
            "model_a": name_a,
            "model_b": name_b,
            "mean_score_correlation": np.nanmean(score_correlations),
            "error_phi": safe_corr(error_a, error_b),
            "error_jaccard": both_wrong / either_wrong if either_wrong else np.nan,
            "disagreement_rate": np.mean(pred_a != pred_b),
            "both_wrong": int(both_wrong),
            "either_wrong": int(either_wrong),
        }
    )

pairwise = pd.DataFrame(pair_rows).sort_values("error_phi")
pairwise_by_label = pd.DataFrame(pair_label_rows)
display(pairwise.style.format({
    "mean_score_correlation": "{:.3f}",
    "error_phi": "{:.3f}",
    "error_jaccard": "{:.3f}",
    "disagreement_rate": "{:.3f}",
}))

display(Markdown("**Per-category error overlap**"))
display(
    pairwise_by_label.pivot_table(index=["model_a", "model_b"], columns="label", values="error_phi")
    .reindex(columns=LABELS)
    .style.format("{:.3f}").background_gradient(cmap="rocket_r", axis=None)
)


def symmetric_matrix(table: pd.DataFrame, value: str) -> pd.DataFrame:
    names = list(runs)
    matrix = pd.DataFrame(np.eye(len(names)), index=names, columns=names)
    for row in table.itertuples(index=False):
        matrix.loc[row.model_a, row.model_b] = getattr(row, value)
        matrix.loc[row.model_b, row.model_a] = getattr(row, value)
    return matrix


fig, axes = plt.subplots(1, 2, figsize=(15, 6))
sns.heatmap(symmetric_matrix(pairwise, "mean_score_correlation"), annot=True, fmt=".2f", vmin=0, vmax=1, cmap="mako", ax=axes[0])
axes[0].set_title("Mean probability-score correlation")
sns.heatmap(symmetric_matrix(pairwise, "error_phi"), annot=True, fmt=".2f", vmin=0, vmax=1, cmap="rocket_r", ax=axes[1])
axes[1].set_title("Correlation of binary error indicators")
plt.tight_layout()
plt.show()
"""
    ),
    md(
        r"""
## 8. Original versus augmented training

These are paired experiments: within each seed, original and augmented models use the same validation and test examples. Positive deltas mean the augmented model is higher; for MAE and RMSE, however, negative deltas are improvements because lower is better.

Three seeds are useful for detecting obvious instability, but they are not enough for a precise uncertainty estimate. The A and H binary test supports should be read alongside their F1 values because they are particularly small.
"""
    ),
    code(
        r"""
augmentation_dir = EXPERIMENTS / "augmentation" / "final_ah_one_per_source"
augmentation_tables = []
for seed in (7, 13, 42):
    path = augmentation_dir / f"roberta_large_augmentation_comparison_seed{seed}.csv"
    if not path.exists():
        continue
    frame = pd.read_csv(path, index_col=0)
    delta = frame.loc["augmented_minus_original"].copy()
    delta["seed"] = seed
    augmentation_tables.append(delta)

augmentation_deltas = pd.DataFrame(augmentation_tables).set_index("seed").sort_index()
key_delta_columns = [
    "macro_mae", "macro_rmse", "mean_pearson", "majority_tuned_macro_f1",
    "A_average_precision", "A_f1", "H_average_precision", "H_f1",
]
display(Markdown("**Augmented minus original, by seed**"))
display(augmentation_deltas[key_delta_columns].style.format("{:+.3f}").background_gradient(cmap="RdBu", axis=0))

augmentation_aggregate = augmentation_deltas[key_delta_columns].agg(["mean", "std", "min", "max"]).T
display(Markdown("**Across-seed summary of the paired differences**"))
display(augmentation_aggregate.style.format("{:+.3f}"))

plot_data = augmentation_deltas.reset_index().melt(
    id_vars="seed",
    value_vars=["mean_pearson", "majority_tuned_macro_f1", "A_f1", "H_f1"],
    var_name="metric",
    value_name="augmented_minus_original",
)
g = sns.catplot(data=plot_data, x="seed", y="augmented_minus_original", col="metric", col_wrap=2, kind="bar", sharey=False, height=3.2)
for ax in g.axes.flat:
    ax.axhline(0, color="black", linewidth=1)
g.fig.suptitle("Paired augmentation effects; direction varies by metric and seed", y=1.03)
plt.show()
"""
    ),
    md(
        r"""
## 9. Training histories and overfitting

The selected checkpoint minimizes aggregate validation loss. A common overfitting signature is continued improvement in training loss while validation loss rises after its best epoch.

The saved histories are sufficient to study this aggregate pattern. They are **not** sufficient to reconstruct per-category trajectories because per-category validation predictions were not saved at every epoch and most runs retained only the best checkpoint.
"""
    ),
    code(
        r"""
history_rows = []
history_frames = {}
for path in artifact_paths("*_training_history.csv"):
    frame = pd.read_csv(path)
    required = {"epoch", "train_loss", "val_loss"}
    if frame.empty or not required.issubset(frame.columns):
        continue
    run_name = path.name.removesuffix("_training_history.csv")
    frame = frame.copy()
    frame["run"] = run_name
    best_idx = frame["val_loss"].astype(float).idxmin()
    best_epoch = int(frame.loc[best_idx, "epoch"])
    final_epoch = int(frame["epoch"].max())
    history_rows.append(
        {
            "run": run_name,
            "epochs_observed": len(frame),
            "best_epoch": best_epoch,
            "final_epoch": final_epoch,
            "epochs_after_best": final_epoch - best_epoch,
            "best_val_loss": float(frame.loc[best_idx, "val_loss"]),
            "final_val_loss": float(frame.iloc[-1]["val_loss"]),
            "final_minus_best_val_loss": float(frame.iloc[-1]["val_loss"] - frame.loc[best_idx, "val_loss"]),
            "final_train_loss": float(frame.iloc[-1]["train_loss"]),
            "path": str(path.relative_to(PROJECT_ROOT)),
        }
    )
    history_frames[run_name] = frame

history_summary = pd.DataFrame(history_rows).sort_values(["epochs_after_best", "final_minus_best_val_loss"], ascending=False)
display(
    history_summary.head(20).style.format(
        {"best_val_loss": "{:.4f}", "final_val_loss": "{:.4f}", "final_minus_best_val_loss": "{:+.4f}", "final_train_loss": "{:.4f}"}
    )
)
print(
    f"{(history_summary['epochs_after_best'] > 0).sum()} of {len(history_summary)} supervised histories "
    "contain at least one epoch after the best validation epoch."
)

selected_history_names = [
    companion_path(path, "_training_history.csv").name.removesuffix("_training_history.csv")
    for path in RUN_PATHS.values()
    if companion_path(path, "_training_history.csv").exists()
]
fig, axes = plt.subplots(math.ceil(len(selected_history_names) / 2), 2, figsize=(14, 3.6 * math.ceil(len(selected_history_names) / 2)), squeeze=False)
for ax, run_name in zip(axes.flat, selected_history_names):
    frame = history_frames[run_name]
    ax.plot(frame["epoch"], frame["train_loss"], marker="o", label="train")
    ax.plot(frame["epoch"], frame["val_loss"], marker="o", label="validation")
    best_epoch = int(frame.loc[frame["val_loss"].idxmin(), "epoch"])
    ax.axvline(best_epoch, color="black", linestyle="--", linewidth=1, label=f"best epoch {best_epoch}")
    ax.set_title(run_name, fontsize=9)
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Loss")
    ax.legend(fontsize=8)
for ax in axes.flat[len(selected_history_names):]:
    ax.axis("off")
plt.tight_layout()
plt.show()
"""
    ),
    md(
        r"""
## 10. Exploratory ensembles from saved test predictions

Two simple ensembles are shown:

- **Hard vote:** majority vote over each model's already-thresholded decision. Each member therefore retains its own validation-selected category thresholds.
- **Soft average:** average the probability scores, then compare them with the mean of the members' validation-selected thresholds.

The soft-average cutoff is a transparent heuristic, not a properly tuned ensemble threshold. These test results are descriptive only and must not be used to select the reported final ensemble. The following section implements the correct validation-first procedure.
"""
    ),
    code(
        r"""
ENSEMBLE_MEMBERS = [name for name in ["BERT base", "BERT large", "ModernBERT", "RoBERTa large"] if name in runs]
if len(ENSEMBLE_MEMBERS) < 2:
    ENSEMBLE_MEMBERS = list(runs)[:2]


def aligned_truth_and_scores(selected_runs: dict[str, pd.DataFrame]):
    keys = sorted(reference_keys)
    reference = next(iter(selected_runs.values())).set_index("key").loc[keys]
    truth = np.column_stack([reference[f"{label}_{SCHEME}_true_binary"].to_numpy(dtype=int) for label in LABELS])
    true_scores = np.column_stack([reference[f"{label}_true_score"].to_numpy(dtype=float) for label in LABELS])
    score_cube = np.stack(
        [
            np.column_stack([frame.set_index("key").loc[keys, f"{label}_score"].to_numpy(dtype=float) for label in LABELS])
            for frame in selected_runs.values()
        ],
        axis=0,
    )
    pred_cube = np.stack(
        [
            np.column_stack([frame.set_index("key").loc[keys, f"{label}_{SCHEME}_pred_binary"].to_numpy(dtype=int) for label in LABELS])
            for frame in selected_runs.values()
        ],
        axis=0,
    )
    return keys, truth, true_scores, score_cube, pred_cube


def evaluate_matrix(y_true: np.ndarray, y_pred: np.ndarray, scores: np.ndarray | None = None) -> pd.DataFrame:
    rows = []
    for j, label in enumerate(LABELS):
        row = {
            "label": label,
            "support": int(y_true[:, j].sum()),
            "predicted_positive": int(y_pred[:, j].sum()),
            "precision": precision_score(y_true[:, j], y_pred[:, j], zero_division=0),
            "recall": recall_score(y_true[:, j], y_pred[:, j], zero_division=0),
            "f1": f1_score(y_true[:, j], y_pred[:, j], zero_division=0),
        }
        if scores is not None and np.unique(y_true[:, j]).size == 2:
            row["average_precision"] = average_precision_score(y_true[:, j], scores[:, j])
        rows.append(row)
    result = pd.DataFrame(rows)
    result.loc[len(result)] = {
        "label": "MACRO",
        "support": result["support"].sum(),
        "predicted_positive": result["predicted_positive"].sum(),
        "precision": result["precision"].mean(),
        "recall": result["recall"].mean(),
        "f1": result["f1"].mean(),
        "average_precision": result.get("average_precision", pd.Series(dtype=float)).mean(),
    }
    return result


selected = {name: runs[name] for name in ENSEMBLE_MEMBERS}
keys, y_test, soft_truth_test, score_cube, pred_cube = aligned_truth_and_scores(selected)

hard_vote_test = (pred_cube.sum(axis=0) > (len(ENSEMBLE_MEMBERS) / 2)).astype(int)
soft_scores_test = score_cube.mean(axis=0)
member_thresholds = threshold_pivot.loc[ENSEMBLE_MEMBERS, LABELS].to_numpy(dtype=float)
heuristic_thresholds = np.nanmean(member_thresholds, axis=0)
soft_heuristic_test = (soft_scores_test >= heuristic_thresholds).astype(int)

exploratory_ensemble = pd.concat(
    {
        "hard_vote": evaluate_matrix(y_test, hard_vote_test, score_cube.mean(axis=0)),
        "soft_average_with_mean_member_threshold": evaluate_matrix(y_test, soft_heuristic_test, soft_scores_test),
    },
    names=["ensemble", "row"],
).reset_index(level="row", drop=True).reset_index()

display(Markdown(f"**Members:** {', '.join(ENSEMBLE_MEMBERS)}"))
display(Markdown("**Exploratory test results—do not select a final model from this table**"))
display(exploratory_ensemble.style.format({"precision": "{:.3f}", "recall": "{:.3f}", "f1": "{:.3f}", "average_precision": "{:.3f}"}))
"""
    ),
    md(
        r"""
## 11. Correct validation-first ensemble procedure

The functions below implement the confirmatory workflow:

1. average member probabilities on validation;
2. choose one threshold per category using validation F1;
3. freeze those eight thresholds;
4. apply the frozen ensemble and thresholds to test exactly once.

If validation prediction files have not yet been generated, the cell explains what is missing rather than silently tuning on test.
"""
    ),
    code(
        r"""
def validation_prediction_path(test_prediction_path: Path) -> Path:
    name = test_prediction_path.name.replace("_test_predictions.csv", "_validation_predictions.csv")
    return DERIVED_VALIDATION_DIR / name


def tune_per_label_thresholds(y_true: np.ndarray, scores: np.ndarray, grid=THRESHOLD_GRID):
    selected_thresholds = []
    rows = []
    for j, label in enumerate(LABELS):
        if np.unique(y_true[:, j]).size < 2:
            selected_thresholds.append(0.5)
            rows.append({"label": label, "threshold": 0.5, "validation_f1": np.nan, "note": "one validation class"})
            continue
        best_threshold, best_f1 = 0.5, -1.0
        for threshold in grid:
            pred = (scores[:, j] >= threshold).astype(int)
            score = f1_score(y_true[:, j], pred, zero_division=0)
            if score > best_f1:
                best_threshold, best_f1 = float(threshold), float(score)
        selected_thresholds.append(best_threshold)
        rows.append({"label": label, "threshold": best_threshold, "validation_f1": best_f1, "note": ""})
    return np.asarray(selected_thresholds), pd.DataFrame(rows)


validation_paths = {name: validation_prediction_path(RUN_PATHS[name]) for name in ENSEMBLE_MEMBERS}
missing_validation = {name: path for name, path in validation_paths.items() if not path.exists()}

if missing_validation:
    display(Markdown(
        "**Confirmatory ensemble not evaluated.** Validation-row predictions are missing for: "
        + ", ".join(missing_validation)
        + ". Run the optional inference section, then rerun this cell."
    ))
else:
    validation_runs = {name: pd.read_csv(path).sort_values("key").reset_index(drop=True) for name, path in validation_paths.items()}
    validation_keys = set(next(iter(validation_runs.values()))["key"])
    if not all(set(frame["key"]) == validation_keys for frame in validation_runs.values()):
        raise ValueError("Validation prediction files do not share the same keys.")
    ordered_val_keys = sorted(validation_keys)
    reference_val = next(iter(validation_runs.values())).set_index("key").loc[ordered_val_keys]
    y_val = np.column_stack([reference_val[f"{label}_{SCHEME}_true_binary"] for label in LABELS]).astype(int)
    val_score_cube = np.stack(
        [
            np.column_stack([frame.set_index("key").loc[ordered_val_keys, f"{label}_score"] for label in LABELS])
            for frame in validation_runs.values()
        ],
        axis=0,
    )
    mean_val_scores = val_score_cube.mean(axis=0)
    ensemble_thresholds, ensemble_tuning_table = tune_per_label_thresholds(y_val, mean_val_scores)
    frozen_test_predictions = (soft_scores_test >= ensemble_thresholds).astype(int)
    confirmatory_test_table = evaluate_matrix(y_test, frozen_test_predictions, soft_scores_test)
    display(Markdown("**Ensemble thresholds selected on validation**"))
    display(ensemble_tuning_table.style.format({"threshold": "{:.2f}", "validation_f1": "{:.3f}"}))
    display(Markdown("**Test evaluation with frozen validation-selected thresholds**"))
    display(confirmatory_test_table.style.format({"precision": "{:.3f}", "recall": "{:.3f}", "f1": "{:.3f}", "average_precision": "{:.3f}"}))
"""
    ),
    md(
        r"""
## 12. Optional: create validation-row predictions from saved checkpoints

This section is intentionally opt-in. Set `RUN_VALIDATION_INFERENCE = True` in the setup cell, then run this cell. It:

- reconstructs the original seed-42 validation split for baseline/tuning runs;
- uses the explicitly preserved validation CSV for the augmentation runs;
- verifies that reconstructed test keys exactly match the saved test-prediction keys;
- loads each saved best checkpoint and runs validation inference;
- writes derived files only under `notebooks/analysis/04_error_analysis_and_ensembling/derived_validation_predictions/`.

It never trains or modifies a checkpoint. Encoder weights may need to be downloaded if they are not already cached. If split reconstruction does not reproduce the saved test keys exactly, the code stops rather than risk analyzing the wrong validation set.
"""
    ),
    code(
        r"""
if RUN_VALIDATION_INFERENCE:
    import torch
    import torch.nn as nn
    from torch.utils.data import Dataset, DataLoader
    from transformers import AutoModel, AutoTokenizer
    from iterstrat.ml_stratifiers import MultilabelStratifiedShuffleSplit

    REAPPRAISAL_TECHNIQUES = ["[GM]", "[PR]", "[A]", "[EJ]", "[N]", "[UC]", "[V]", "[H]"]

    def load_reappraisal_dataset() -> pd.DataFrame:
        data_dir = PROJECT_ROOT / "data"
        texts = pd.read_csv(data_dir / "annotate-lime.csv")
        soft_labels, vote_counts, positive_votes = pd.DataFrame(), pd.DataFrame(), pd.DataFrame()
        for technique in REAPPRAISAL_TECHNIQUES:
            label = technique.strip("[]")
            annotations = pd.read_csv(data_dir / f"annotations-only-{technique}.csv", sep=";")
            annotations = annotations.apply(pd.to_numeric, errors="coerce")
            positive_votes[f"{label}_positive_votes"] = annotations.sum(axis=0).values
            vote_counts[f"{label}_n_votes"] = annotations.count(axis=0).values
            soft_labels[label] = annotations.mean(axis=0).values
        dataset = pd.concat(
            [
                texts[["key", "SITUATION", "REAPPRAISAL"]].reset_index(drop=True),
                soft_labels.reset_index(drop=True),
                positive_votes.reset_index(drop=True),
                vote_counts.reset_index(drop=True),
            ],
            axis=1,
        )
        dataset["vignette_id"] = pd.factorize(dataset["SITUATION"])[0]
        return dataset

    def majority_matrix(frame: pd.DataFrame) -> np.ndarray:
        positives = frame[[f"{label}_positive_votes" for label in LABELS]].to_numpy()
        totals = frame[[f"{label}_n_votes" for label in LABELS]].to_numpy()
        return (positives > totals / 2).astype(int)

    def split_indices(frame: pd.DataFrame, test_size: float, seed: int):
        splitter = MultilabelStratifiedShuffleSplit(n_splits=1, test_size=test_size, random_state=seed)
        return next(splitter.split(frame, majority_matrix(frame)))

    def reconstruct_seed_split(seed: int):
        dataset = load_reappraisal_dataset()
        train_idx, temp_idx = split_indices(dataset, test_size=0.30, seed=seed)
        train = dataset.iloc[train_idx].reset_index(drop=True)
        temp = dataset.iloc[temp_idx].reset_index(drop=True)
        val_idx, test_idx = split_indices(temp, test_size=0.50, seed=seed)
        return train, temp.iloc[val_idx].reset_index(drop=True), temp.iloc[test_idx].reset_index(drop=True)

    class InferenceDataset(Dataset):
        def __init__(self, frame, tokenizer, max_length):
            self.frame = frame.reset_index(drop=True)
            self.tokenizer = tokenizer
            self.max_length = max_length

        def __len__(self):
            return len(self.frame)

        def __getitem__(self, index):
            row = self.frame.iloc[index]
            encoded = self.tokenizer(
                str(row["SITUATION"]),
                str(row["REAPPRAISAL"]),
                truncation=True,
                padding="max_length",
                max_length=self.max_length,
                return_tensors="pt",
            )
            return {key: value.squeeze(0) for key, value in encoded.items()}

    class EncoderForReappraisalSoftLabels(nn.Module):
        def __init__(self, model_name: str, dropout: float, pooling: str, local_files_only: bool = False):
            super().__init__()
            self.encoder = AutoModel.from_pretrained(model_name, local_files_only=local_files_only)
            self.pooling = pooling
            self.dropout = nn.Dropout(dropout)
            self.regressor = nn.Linear(self.encoder.config.hidden_size, len(LABELS))

        def forward(self, **inputs):
            outputs = self.encoder(**inputs)
            if self.pooling == "first_token":
                pooled = outputs.last_hidden_state[:, 0]
            else:
                pooled = getattr(outputs, "pooler_output", None)
                if pooled is None:
                    pooled = outputs.last_hidden_state[:, 0]
            return self.regressor(self.dropout(pooled))

    def read_run_config(test_path: Path):
        metrics_path = companion_path(test_path, "_metrics.json")
        checkpoint_path = companion_path(test_path, "_best_model.pt")
        if not metrics_path.exists() or not checkpoint_path.exists():
            raise FileNotFoundError(f"Missing metrics or checkpoint for {test_path.name}")
        payload = json.loads(metrics_path.read_text())
        return payload["config"], checkpoint_path

    def validation_frame_for_run(test_path: Path, seed: int) -> pd.DataFrame:
        if "augmentation" in test_path.parts:
            return pd.read_csv(
                PROJECT_ROOT / "Code/paraphrasing/outputs/final_ah_one_per_source/validation_unchanged_seed42.csv"
            )
        _, validation, reconstructed_test = reconstruct_seed_split(seed)
        saved_test_keys = set(pd.read_csv(test_path, usecols=["key"])["key"].astype(str))
        reconstructed_keys = set(reconstructed_test["key"].astype(str))
        if saved_test_keys != reconstructed_keys:
            raise RuntimeError(
                f"Split reconstruction failed for {test_path.name}: saved and reconstructed test keys differ."
            )
        return validation

    def infer_validation(run_name: str, test_path: Path, device: torch.device) -> Path:
        seed_match = re.search(r"seed(\d+)", test_path.name)
        if not seed_match:
            raise ValueError(f"Could not identify seed from {test_path.name}")
        seed = int(seed_match.group(1))
        validation = validation_frame_for_run(test_path, seed)
        config, checkpoint_path = read_run_config(test_path)
        model_name = config["model_name"]
        local_only = bool(config.get("local_files_only", False))
        tokenizer = AutoTokenizer.from_pretrained(model_name, local_files_only=local_only)
        model = EncoderForReappraisalSoftLabels(
            model_name=model_name,
            dropout=float(config["dropout"]),
            pooling=config.get("pooling", "auto"),
            local_files_only=local_only,
        )
        try:
            state = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
        except TypeError:
            state = torch.load(checkpoint_path, map_location="cpu")
        model.load_state_dict(state)
        model.to(device).eval()
        loader = DataLoader(
            InferenceDataset(validation, tokenizer, int(config.get("max_length", 256))),
            batch_size=int(config.get("batch_size", 8)),
            shuffle=False,
        )
        probabilities = []
        with torch.no_grad():
            for batch in loader:
                batch = {key: value.to(device) for key, value in batch.items()}
                probabilities.append(torch.sigmoid(model(**batch)).cpu().numpy())
        probabilities = np.vstack(probabilities)
        output = validation[["key", "SITUATION", "REAPPRAISAL"]].copy()
        truth = majority_matrix(validation)
        for j, label in enumerate(LABELS):
            output[f"{label}_true_score"] = validation[label].to_numpy(dtype=float)
            output[f"{label}_score"] = probabilities[:, j]
            output[f"{label}_{SCHEME}_true_binary"] = truth[:, j]
        DERIVED_VALIDATION_DIR.mkdir(parents=True, exist_ok=True)
        output_path = validation_prediction_path(test_path)
        output.to_csv(output_path, index=False)
        print(f"Saved {run_name}: {output_path.relative_to(PROJECT_ROOT)}")
        return output_path

    if torch.cuda.is_available():
        inference_device = torch.device("cuda")
    elif torch.backends.mps.is_available():
        inference_device = torch.device("mps")
    else:
        inference_device = torch.device("cpu")
    print("Inference device:", inference_device)
    for member in ENSEMBLE_MEMBERS:
        infer_validation(member, RUN_PATHS[member], inference_device)
        if inference_device.type == "cuda":
            torch.cuda.empty_cache()
else:
    print("Validation inference skipped. Set RUN_VALIDATION_INFERENCE = True to create derived validation predictions.")
"""
    ),
    md(
        r"""
## 13. Interpretation checklist

Use these questions when writing up the analysis:

1. **Threshold definition:** Did we state both the annotation-majority rule and the model probability threshold?
2. **Rare categories:** Did we show positive support beside every F1, particularly for A and H?
3. **Error type:** Is a difference driven by fewer false negatives, fewer false positives, or merely a different threshold?
4. **Diversity:** Are ensemble members accurate and making different errors, or are their errors strongly correlated?
5. **Data split:** Were ensemble members compared on exactly the same examples?
6. **Selection leakage:** Were all thresholds and ensemble choices made on validation rather than test?
7. **Across-seed stability:** Does the direction of an effect repeat, or is it driven by one split/initialization?
8. **Overfitting:** Does validation loss worsen while training loss continues to fall after the selected checkpoint?

### What still requires new training?

- Per-category validation error curves at every epoch require a new run that logs per-label metrics each epoch or saves periodic checkpoints.
- A long post-early-stopping or “grokking” study requires a deliberately longer run with early stopping disabled and checkpointing retained. The existing histories are already sufficient to demonstrate ordinary overfitting, so this should be treated as a separate, speculative experiment rather than a prerequisite for the ensemble analysis.
"""
    ),
    code(
        r"""
if SAVE_DERIVED_TABLES:
    output_dir = ANALYSIS_DIR / "derived_tables"
    output_dir.mkdir(parents=True, exist_ok=True)
    registry.to_csv(output_dir / "selected_run_registry.csv", index=False)
    per_label_metrics.to_csv(output_dir / "per_label_test_metrics.csv", index=False)
    pairwise.to_csv(output_dir / "pairwise_model_error_diagnostics.csv", index=False)
    augmentation_deltas.to_csv(output_dir / "augmentation_paired_deltas.csv")
    history_summary.to_csv(output_dir / "training_history_summary.csv", index=False)
    print("Saved derived tables to", output_dir)
else:
    print("Derived-table export skipped. Set SAVE_DERIVED_TABLES = True to save notebook summaries.")
"""
    ),
]


notebook = nbf.v4.new_notebook(
    cells=cells,
    metadata={
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python", "version": "3"},
    },
)
nbf.write(notebook, OUTPUT)
print(f"Wrote {OUTPUT}")
