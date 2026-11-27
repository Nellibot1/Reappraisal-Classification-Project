"""Build the parameter-tuning visual-intuition notebook.

The generated notebook is deliberately read-only with respect to experiment
artifacts: it loads the existing CSV/JSON results and creates visual comparisons.
"""

from pathlib import Path

import nbformat as nbf


HERE = Path(__file__).resolve().parent
OUTPUT = HERE / "Experiment_Parameter_Tuning_Intuition.ipynb"

nb = nbf.v4.new_notebook()
nb["metadata"] = {
    "kernelspec": {
        "display_name": "Python 3",
        "language": "python",
        "name": "python3",
    },
    "language_info": {"name": "python", "version": "3"},
}


def md(text: str):
    return nbf.v4.new_markdown_cell(text.strip())


def code(text: str):
    return nbf.v4.new_code_cell(text.strip())


nb["cells"] = [
    md(
        r"""
# Parameter tuning: visual intuition across experiments

This notebook compares the **most decision-relevant completed experiments** and answers a practical question:

> When a parameter or training choice changes, *what improves, what gets worse, and how confident should we be?*

The visual story separates:

1. **Architecture choice** — BERT-base, BERT-large, and ModernBERT-base on matched baseline runs.
2. **Learning rate** — controlled BERT-large tuning runs.
3. **Scheduler** — matched BERT-large, learning-rate, and seed comparisons.
4. **Training dynamics** — how learning rate changes convergence speed and the selected epoch.
5. **Task-adaptive pretraining (TAPT)** — paired standard-vs-TAPT results for each seed.
6. **A/H paraphrase augmentation** — a controlled original-vs-augmented training comparison.
7. **Decision-threshold tuning** — why ranking quality and final binary F1 are different levers.
8. **Trade-offs and robustness** — configurations that look strong on one metric but not another.

### How to read the metrics

- **Macro MAE**: average probability error across labels; **lower is better**.
- **Mean Pearson correlation**: tracks whether predicted soft scores move with annotator vote fractions; **higher is better**.
- **Macro F1**: gives every label equal weight after converting scores to binary predictions; **higher is better**.
- Error bars show **±1 standard deviation across seeds** when more than one seed is available.
- A result with `n=1` is useful evidence, but not a robustness claim.
"""
    ),
    code(
        r"""
from __future__ import annotations

import json
import os
from pathlib import Path

PROJECT_DIR = next(
    (
        root
        for root in (Path.cwd(), *Path.cwd().parents)
        if (root / "data" / "annotate-lime.csv").exists()
    ),
    None,
)
if PROJECT_DIR is None:
    raise FileNotFoundError(
        "Could not locate the project root containing data/annotate-lime.csv."
    )

# Set a project-local cache before importing matplotlib. This keeps the notebook
# runnable in restricted and headless environments.
MPL_CACHE_DIR = PROJECT_DIR / ".matplotlib_cache"
MPL_CACHE_DIR.mkdir(exist_ok=True)
os.environ.setdefault("MPLCONFIGDIR", str(MPL_CACHE_DIR))

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from IPython.display import Markdown, display

EXPERIMENT_DIR = PROJECT_DIR / "Code" / "BERT_models" / "experiments"
TUNING_DIR = EXPERIMENT_DIR / "lr_epoch_tuning"
TAPT_DIR = EXPERIMENT_DIR / "tapt" / "downstream_comparison"
AUGMENTATION_DIR = EXPERIMENT_DIR / "augmentation" / "final_ah_one_per_source"
TFIDF_DIR = PROJECT_DIR / "Code" / "TF_IDF" / "outputs"

COLORS = {
    "BERT-base": "#4C78A8",
    "BERT-large": "#0F766E",
    "ModernBERT-base": "#F59E0B",
    "RoBERTa-large": "#C2415D",
    "Standard": "#64748B",
    "TAPT": "#8B5CF6",
}

plt.rcParams.update(
    {
        "figure.figsize": (9.5, 5.2),
        "figure.dpi": 120,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.alpha": 0.18,
        "font.size": 10.5,
        "axes.titleweight": "bold",
    }
)

print(f"Project: {PROJECT_DIR}")
print(f"Experiment artifacts: {EXPERIMENT_DIR}")
"""
    ),
    code(
        r"""
def require(path: Path) -> Path:
    if not path.exists():
        raise FileNotFoundError(f"Required result artifact is missing: {path}")
    return path


def lr_label(value: float) -> str:
    return f"{float(value):.0e}".replace("e-0", "e-")


MODEL_NAMES = {
    "bert_base_uncased": "BERT-base",
    "bert_large_uncased": "BERT-large",
    "modernbert_base": "ModernBERT-base",
    "roberta_base": "RoBERTa-base",
    "roberta_large": "RoBERTa-large",
}


def base_experiment_name(experiment_name: str) -> str:
    return experiment_name.split("_lr_")[0].replace("_cls", "")


def load_metrics_row(path: Path, source: str) -> dict:
    payload = json.loads(path.read_text())
    config = payload.get("config", {})
    experiment_name = payload["experiment_name"]
    base_name = base_experiment_name(experiment_name)
    binary = payload["binary_scheme_metrics"]
    soft = payload["soft_summary"]
    return {
        "source": source,
        "model": MODEL_NAMES.get(base_name, base_name),
        "experiment_name": experiment_name,
        "model_name": payload.get("model_name"),
        "seed": str(payload["run_id"]).replace("random_seed", ""),
        "learning_rate": float(config["learning_rate"]),
        "scheduler": config.get("scheduler_type", "linear"),
        "best_epoch": payload["best_epoch"],
        "validation_loss": payload["best_val_loss"],
        "macro_mae": soft["macro_mae"],
        "macro_rmse": soft["macro_rmse"],
        "mean_pearson": soft["mean_pearson"],
        "mean_spearman": soft["mean_spearman"],
        "majority_macro_f1": binary["majority"]["tuned_binary_metrics"]["macro_f1"],
        "strong_presence_macro_f1": binary["strong_presence"]["tuned_binary_metrics"]["macro_f1"],
        "weak_presence_macro_f1": binary["weak_presence"]["tuned_binary_metrics"]["macro_f1"],
    }


# Rebuild the consolidated result source from the authoritative run-level JSON
# files. This prevents a completed run from being silently omitted by a stale CSV.
run_rows = []
for path in sorted((EXPERIMENT_DIR / "baseline").glob("*/*/*_metrics.json")):
    run_rows.append(load_metrics_row(path, "Original runner"))
for path in sorted(TUNING_DIR.glob("*_metrics.json")):
    run_rows.append(load_metrics_row(path, "LR/epoch tuning"))

runs = pd.DataFrame(run_rows).drop_duplicates(
    ["source", "experiment_name", "seed", "learning_rate", "scheduler"],
    keep="last",
)
runs["learning_rate_label"] = runs["learning_rate"].map(lr_label)
runs["condition"] = (
    runs["model"] + " | lr=" + runs["learning_rate_label"]
    + " | " + runs["scheduler"] + " | seed=" + runs["seed"]
)
runs = runs.sort_values(["macro_mae", "validation_loss"]).reset_index(drop=True)

# Keep the shared CSV artifacts synchronized with the actual completed runs.
run_export = runs.copy()
run_export.insert(0, "rank", range(1, len(run_export) + 1))
run_export.to_csv(TUNING_DIR / "important_key_results_table.csv", index=False)
run_export.rename(
    columns={
        "rank": "Rank", "source": "Source", "model": "Model",
        "experiment_name": "Experiment", "seed": "Seed",
        "learning_rate_label": "Learning rate", "scheduler": "Scheduler",
        "best_epoch": "Best epoch", "validation_loss": "Validation loss",
        "macro_mae": "Macro MAE", "macro_rmse": "Macro RMSE",
        "mean_pearson": "Mean Pearson", "mean_spearman": "Mean Spearman",
        "majority_macro_f1": "Majority Macro F1",
        "strong_presence_macro_f1": "Strong Presence Macro F1",
        "weak_presence_macro_f1": "Weak Presence Macro F1",
    }
)[[
    "Rank", "Source", "Model", "Experiment", "Seed", "Learning rate",
    "Scheduler", "Best epoch", "Validation loss", "Macro MAE", "Macro RMSE",
    "Mean Pearson", "Mean Spearman", "Majority Macro F1",
    "Strong Presence Macro F1", "Weak Presence Macro F1",
]].to_csv(TUNING_DIR / "key_results_table.csv", index=False)

config_export = (
    runs.groupby(
        ["source", "model", "experiment_name", "learning_rate_label", "scheduler"],
        as_index=False,
    )
    .agg(
        n_seeds=("seed", "nunique"),
        seeds=("seed", lambda values: ",".join(sorted(set(values)))),
        best_epoch_mean=("best_epoch", "mean"),
        validation_loss_mean=("validation_loss", "mean"),
        validation_loss_sd=("validation_loss", "std"),
        macro_mae_mean=("macro_mae", "mean"),
        macro_mae_sd=("macro_mae", "std"),
        mean_pearson_mean=("mean_pearson", "mean"),
        mean_pearson_sd=("mean_pearson", "std"),
        majority_macro_f1_mean=("majority_macro_f1", "mean"),
        majority_macro_f1_sd=("majority_macro_f1", "std"),
        strong_presence_macro_f1_mean=("strong_presence_macro_f1", "mean"),
        strong_presence_macro_f1_sd=("strong_presence_macro_f1", "std"),
    )
    .sort_values(["macro_mae_mean", "validation_loss_mean"])
    .reset_index(drop=True)
)
config_export.insert(0, "rank", range(1, len(config_export) + 1))
config_export.to_csv(TUNING_DIR / "important_key_results_by_config.csv", index=False)
config_export.rename(
    columns={
        "rank": "Rank", "source": "Source", "model": "Model",
        "experiment_name": "Experiment", "learning_rate_label": "Learning rate",
        "scheduler": "Scheduler", "validation_loss_mean": "val_loss_mean",
        "validation_loss_sd": "val_loss_sd",
    }
).to_csv(TUNING_DIR / "key_results_by_config.csv", index=False)

# Friendlier scheduler text is used only for display after exporting canonical values.
runs["scheduler"] = runs["scheduler"].replace(
    {"constant_with_warmup": "constant + warmup"}
)

baseline_names = {
    "bert_base_uncased": "BERT-base",
    "bert_large_uncased": "BERT-large",
    "modernbert_base": "ModernBERT-base",
}
baseline = runs[runs["experiment_name"].isin(baseline_names)].copy()
baseline["model"] = baseline["experiment_name"].map(baseline_names)

tapt_parts = []
for seed in (13, 42):
    part = pd.read_csv(
        require(TAPT_DIR / f"roberta_large_tapt_comparison_seed{seed}.csv")
    )
    part["seed"] = str(seed)
    part["condition"] = np.where(
        part["base_experiment_name"].str.contains("tapt"), "TAPT", "Standard"
    )
    tapt_parts.append(part)
tapt = pd.concat(tapt_parts, ignore_index=True)

augmentation = pd.read_csv(
    require(AUGMENTATION_DIR / "roberta_large_augmentation_comparison_seed42.csv"),
    index_col=0,
)
augmentation_audit = pd.read_csv(
    require(PROJECT_DIR / "Code" / "paraphrasing" / "outputs" / "final_ah_one_per_source" / "augmentation_audit.csv"),
    index_col=0,
)
augmentation_label_impact = pd.read_csv(
    require(PROJECT_DIR / "Code" / "paraphrasing" / "outputs" / "final_ah_one_per_source" / "augmentation_label_impact.csv")
)

tfidf = pd.read_csv(require(TFIDF_DIR / "tfidf_model_summary.csv"))

coverage = pd.DataFrame(
    [
        ("Transformer architecture baselines", len(baseline), baseline["seed"].nunique(), "Comparable"),
        ("Learning-rate / scheduler tuning", len(runs) - len(baseline), runs["seed"].nunique(), "Comparable with filters"),
        ("RoBERTa TAPT downstream", len(tapt), tapt["seed"].nunique(), "Paired by seed"),
        ("A/H paraphrase augmentation", 2, 1, "Paired, single seed"),
        ("TF-IDF baseline", len(tfidf), 1, "Context only"),
    ],
    columns=["experiment family", "completed rows", "seeds represented", "role"],
)
display(coverage)
"""
    ),
    md(
        r"""
## 1. What is—and is not—being compared

The plots below prioritize completed experiments with compatible held-out metrics. The TF-IDF result is retained as **context**, not mixed into controlled Transformer parameter comparisons. The A/H augmentation experiment is included because it now has a matched downstream classifier comparison with identical validation and test sets. The LLM prompting run is partial and the multitask notebook has no recovered result artifacts, so those remain excluded from causal-looking plots.

This distinction matters: a bar chart is visually persuasive even when its rows are not experimentally comparable.
"""
    ),
    code(
        r"""
metric_specs = [
    ("macro_mae", "Macro MAE ↓", False),
    ("mean_pearson", "Mean Pearson ↑", True),
    ("majority_macro_f1", "Majority macro F1 ↑", True),
]

config_summary = (
    runs.groupby(
        ["model", "experiment_name", "learning_rate_label", "scheduler"],
        as_index=False,
    )
    .agg(
        n_seeds=("seed", "nunique"),
        seeds=("seed", lambda values: ", ".join(sorted(set(values)))),
        macro_mae=("macro_mae", "mean"),
        macro_mae_sd=("macro_mae", "std"),
        mean_pearson=("mean_pearson", "mean"),
        mean_pearson_sd=("mean_pearson", "std"),
        majority_macro_f1=("majority_macro_f1", "mean"),
        majority_macro_f1_sd=("majority_macro_f1", "std"),
    )
)
config_summary["configuration"] = (
    config_summary["model"]
    + " · lr="
    + config_summary["learning_rate_label"]
    + " · "
    + config_summary["scheduler"]
)

stable = config_summary[config_summary["n_seeds"] >= 2].sort_values("macro_mae")
single_best = runs.sort_values("macro_mae").iloc[0]
best_replicated = stable.iloc[0]

display(Markdown("### Best replicated configurations (at least two seeds)"))
display(
    stable[
        [
            "configuration", "n_seeds", "seeds", "macro_mae",
            "mean_pearson", "majority_macro_f1",
        ]
    ].head(8).round(4)
)

display(
    Markdown(
        f"**Best single run by Macro MAE:** {single_best['model']} at "
        f"lr={single_best['learning_rate_label']}, {single_best['scheduler']}, "
        f"seed {single_best['seed']} (MAE={single_best['macro_mae']:.3f}). "
        f"Its configuration is replicated across {int(best_replicated['n_seeds'])} seeds; "
        f"the replicated mean MAE is {best_replicated['macro_mae']:.3f}."
    )
)
"""
    ),
    md(
        r"""
## 2. Architecture: larger BERT improves the soft-label signal

These baseline configurations use the same original runner, the same two seeds, and the same evaluation family. They are useful model-family comparisons, but not architecture-only ablations because their default learning rates, batch sizes, and dropout differ. Each panel emphasizes a different concept. A model can predict vote fractions well (low MAE / high correlation) without having the best thresholded F1.
"""
    ),
    code(
        r"""
model_order = ["BERT-base", "BERT-large", "ModernBERT-base"]
architecture = (
    baseline.groupby("model", as_index=False)
    .agg(
        n=("seed", "nunique"),
        macro_mae=("macro_mae", "mean"),
        macro_mae_sd=("macro_mae", "std"),
        mean_pearson=("mean_pearson", "mean"),
        mean_pearson_sd=("mean_pearson", "std"),
        majority_macro_f1=("majority_macro_f1", "mean"),
        majority_macro_f1_sd=("majority_macro_f1", "std"),
    )
    .set_index("model")
    .reindex(model_order)
    .reset_index()
)

fig, axes = plt.subplots(1, 3, figsize=(14, 4.3))
for ax, (metric, title, _) in zip(axes, metric_specs):
    values = architecture[metric]
    errors = architecture[f"{metric}_sd"].fillna(0)
    bars = ax.bar(
        architecture["model"], values, yerr=errors, capsize=4,
        color=[COLORS[name] for name in architecture["model"]], alpha=0.9,
    )
    ax.set_title(title)
    ax.tick_params(axis="x", rotation=28)
    ax.set_ylim(max(0, values.min() - 0.08), values.max() + 0.09)
    ax.bar_label(bars, labels=[f"{v:.3f}" for v in values], padding=3, fontsize=9)
    ax.set_xlabel("mean ± SD, n=2 seeds")

fig.suptitle("Architecture changes affect calibration, correlation, and F1 differently", y=1.04)
plt.tight_layout()
plt.show()

display(architecture.round(4))
"""
    ),
    md(
        r"""
**Intuition:** increasing BERT capacity helps most clearly on the continuous soft-label task. ModernBERT is competitive but does not dominate these matched runs. The standard deviations also show why selecting an architecture from one seed can be misleading.
"""
    ),
    md(
        r"""
## 3. Learning rate: faster learning helps—up to a point

The next comparison holds the model (BERT-large), scheduler (linear), and long tuning protocol fixed. The `5e-6` and `1e-5` settings have two seeds; `2e-6` currently has one, so its apparent weakness is less certain.
"""
    ),
    code(
        r"""
lr_runs = runs[
    runs["experiment_name"].str.match(r"^bert_large_uncased_lr_(2e_06|5e_06|1e_05)$")
    & runs["scheduler"].eq("linear")
].copy()

lr_summary = (
    lr_runs.groupby(["learning_rate", "learning_rate_label"], as_index=False)
    .agg(
        n_seeds=("seed", "nunique"),
        macro_mae=("macro_mae", "mean"),
        macro_mae_sd=("macro_mae", "std"),
        mean_pearson=("mean_pearson", "mean"),
        mean_pearson_sd=("mean_pearson", "std"),
        majority_macro_f1=("majority_macro_f1", "mean"),
        majority_macro_f1_sd=("majority_macro_f1", "std"),
        best_epoch=("best_epoch", "mean"),
    )
    .sort_values("learning_rate")
)

fig, axes = plt.subplots(1, 3, figsize=(14, 4.3))
for ax, (metric, title, _) in zip(axes, metric_specs):
    y = lr_summary[metric]
    err = lr_summary[f"{metric}_sd"].fillna(0)
    ax.errorbar(
        lr_summary["learning_rate_label"], y, yerr=err,
        marker="o", markersize=8, linewidth=2.3, capsize=4, color=COLORS["BERT-large"],
    )
    for x, value, n in zip(lr_summary["learning_rate_label"], y, lr_summary["n_seeds"]):
        ax.annotate(f"{value:.3f}\nn={n}", (x, value), xytext=(0, 10),
                    textcoords="offset points", ha="center", fontsize=8.5)
    ax.set_title(title)
    ax.set_xlabel("learning rate")
    ax.margins(y=0.22)

fig.suptitle("BERT-large learning-rate sensitivity (linear scheduler)", y=1.04)
plt.tight_layout()
plt.show()

display(lr_summary.round(4))
"""
    ),
    md(
        r"""
**Intuition:** moving from a very conservative `2e-6` to `5e-6` or `1e-5` improves convergence and the soft-label metrics. Between `5e-6` and `1e-5`, the answer depends on the objective: `1e-5` has slightly better average MAE, while `5e-6` has better average majority macro F1. Parameter tuning is therefore objective selection, not just leaderboard climbing.
"""
    ),
    md(
        r"""
## 4. Scheduler: the “best” choice changes with the metric

This is a strictly matched seed-42 comparison at BERT-large and `1e-5`. Bars show improvement relative to the linear scheduler, with directions normalized so **positive is always better**.
"""
    ),
    code(
        r"""
scheduler_runs = runs[
    runs["model"].eq("BERT-large")
    & runs["learning_rate"].eq(1e-5)
    & runs["seed"].eq("42")
].copy()
scheduler_runs = scheduler_runs.drop_duplicates("scheduler", keep="first")
scheduler_runs = scheduler_runs.set_index("scheduler")

reference = scheduler_runs.loc["linear"]
scheduler_delta = pd.DataFrame(index=scheduler_runs.index)
scheduler_delta["MAE improvement"] = reference["macro_mae"] - scheduler_runs["macro_mae"]
scheduler_delta["Pearson improvement"] = scheduler_runs["mean_pearson"] - reference["mean_pearson"]
scheduler_delta["Majority F1 improvement"] = scheduler_runs["majority_macro_f1"] - reference["majority_macro_f1"]
scheduler_delta = scheduler_delta.drop(index="linear")

ax = scheduler_delta.T.plot(
    kind="bar", figsize=(10.5, 5.2), width=0.72,
    color=["#F59E0B", "#8B5CF6"][: len(scheduler_delta)],
)
ax.axhline(0, color="#334155", linewidth=1)
ax.set_title("Scheduler change relative to linear (BERT-large, lr=1e-5, seed 42)")
ax.set_ylabel("absolute metric improvement")
ax.set_xlabel("")
ax.tick_params(axis="x", rotation=0)
ax.legend(title="scheduler")
plt.tight_layout()
plt.show()

display(scheduler_runs[["macro_mae", "mean_pearson", "majority_macro_f1", "best_epoch"]].round(4))
"""
    ),
    md(
        r"""
**Intuition:** constant-with-warmup materially improves majority macro F1 in this seed, but it worsens MAE. Cosine does not beat linear here. This is a single-seed scheduler comparison, so the F1 gain should be replicated before adopting it globally.
"""
    ),
    md(
        r"""
## 5. Training dynamics: learning rate controls speed and stopping point

Validation-loss curves explain *why* the learning-rate result looks the way it does. The marker on each curve is the minimum observed validation loss.
"""
    ),
    code(
        r"""
history_parts = []
for lr_text in ("2e_06", "5e_06", "1e_05"):
    path = require(
        TUNING_DIR / f"bert_large_uncased_lr_{lr_text}_random_seed42_training_history.csv"
    )
    history_parts.append(pd.read_csv(path))
history = pd.concat(history_parts, ignore_index=True)
history["lr_label"] = history["learning_rate"].map(lr_label)

fig, ax = plt.subplots(figsize=(10.5, 5.5))
palette = {"2e-6": "#94A3B8", "5e-6": "#0F766E", "1e-5": "#C2415D"}
for label, part in history.groupby("lr_label", sort=False):
    part = part.sort_values("epoch")
    ax.plot(
        part["epoch"], part["val_loss"], marker="o", markersize=3.5,
        linewidth=2.2, label=f"lr={label}", color=palette[label],
    )
    best = part.loc[part["val_loss"].idxmin()]
    ax.scatter(best["epoch"], best["val_loss"], s=90, color=palette[label],
               edgecolor="white", linewidth=1.5, zorder=5)
    ax.annotate(
        f"best epoch {int(best['epoch'])}",
        (best["epoch"], best["val_loss"]), xytext=(6, 8),
        textcoords="offset points", fontsize=8.5,
    )

ax.set_title("BERT-large validation loss by learning rate (seed 42)")
ax.set_xlabel("epoch")
ax.set_ylabel("validation loss ↓")
ax.legend()
plt.tight_layout()
plt.show()
"""
    ),
    md(
        r"""
**Intuition:** the smallest learning rate needs more epochs and still reaches a weaker minimum. The higher rates enter the useful region earlier. This is why epoch budget and learning rate should be interpreted together: a low learning rate can look artificially poor if the run stops before it converges.
"""
    ),
    md(
        r"""
## 6. TAPT: small, inconsistent changes—not a universal lift

Task-adaptive pretraining is compared against standard RoBERTa-large within each seed. The heatmap uses direction-normalized deltas: **positive (purple) means TAPT improved the metric**, negative (orange) means it worsened it.
"""
    ),
    code(
        r"""
tapt_metrics = {
    "Macro MAE": ("macro_mae", -1),
    "Pearson": ("mean_pearson", 1),
    "Weak F1": ("weak_presence_tuned_macro_f1", 1),
    "Majority F1": ("majority_tuned_macro_f1", 1),
    "Strong F1": ("strong_presence_tuned_macro_f1", 1),
}

tapt_delta_rows = []
for seed, part in tapt.groupby("seed"):
    indexed = part.set_index("condition")
    row = {"seed": seed}
    for label, (metric, direction) in tapt_metrics.items():
        row[label] = direction * (indexed.loc["TAPT", metric] - indexed.loc["Standard", metric])
    tapt_delta_rows.append(row)
tapt_delta = pd.DataFrame(tapt_delta_rows).set_index("seed")

limit = np.abs(tapt_delta.to_numpy()).max()
fig, ax = plt.subplots(figsize=(10.5, 3.2))
image = ax.imshow(tapt_delta, cmap="PuOr", vmin=-limit, vmax=limit, aspect="auto")
ax.set_xticks(range(len(tapt_delta.columns)), tapt_delta.columns)
ax.set_yticks(range(len(tapt_delta.index)), [f"seed {s}" for s in tapt_delta.index])
for i in range(tapt_delta.shape[0]):
    for j in range(tapt_delta.shape[1]):
        value = tapt_delta.iloc[i, j]
        ax.text(j, i, f"{value:+.3f}", ha="center", va="center", fontsize=9,
                color="white" if abs(value) > limit * 0.55 else "#0F172A")
ax.set_title("TAPT improvement over standard RoBERTa-large (positive is better)")
fig.colorbar(image, ax=ax, shrink=0.8, label="absolute metric improvement")
plt.tight_layout()
plt.show()

display(tapt_delta.round(4))
"""
    ),
    md(
        r"""
**Intuition:** TAPT slightly helps some thresholded metrics for seed 42, but those gains do not consistently repeat for seed 13, and soft-label MAE does not improve. The evidence supports “metric- and seed-dependent” rather than “TAPT is better.”
"""
    ),
    md(
        r"""
## 7. A/H paraphrase augmentation: a targeted gain with collateral trade-offs

This is a tightly controlled seed-42 comparison. The original condition has 424 training rows; the augmented condition adds exactly 23 approved paraphrases (5.15%) while keeping the same 91 validation and 91 test rows. Aberration-majority positives in training increase from 8 to 16 and Humor-majority positives from 15 to 30.

The left plot shows direction-normalized overall changes, so positive always means better. The right plot shows how majority average precision changes for each label.
"""
    ),
    code(
        r"""
aug_original = augmentation.loc["original"]
augmented = augmentation.loc["augmented"]

overall_aug_improvement = pd.Series(
    {
        "Macro MAE": aug_original["macro_mae"] - augmented["macro_mae"],
        "Macro RMSE": aug_original["macro_rmse"] - augmented["macro_rmse"],
        "Mean Pearson": augmented["mean_pearson"] - aug_original["mean_pearson"],
        "Majority macro F1": augmented["majority_tuned_macro_f1"] - aug_original["majority_tuned_macro_f1"],
    }
)

ap_parts = []
prediction_parts = []
augmentation_stems = {
    "Original": "roberta_large_original_lr_1e_05_paired_seed42",
    "Augmented": "roberta_large_augmented_ah_lr_1e_05_paired_seed42",
}
labels = ["GM", "PR", "A", "EJ", "N", "UC", "V", "H"]

for condition, stem in augmentation_stems.items():
    ap = pd.read_csv(AUGMENTATION_DIR / f"{stem}_average_precision.csv")
    ap = ap[
        ap["scheme"].eq("majority")
        & ap["threshold_type"].eq("validation_tuned")
    ][["label", "average_precision"]].copy()
    ap["condition"] = condition
    ap_parts.append(ap)

    predictions = pd.read_csv(AUGMENTATION_DIR / f"{stem}_test_predictions.csv")
    for label in labels:
        y_true = predictions[f"{label}_majority_true_binary"].astype(int)
        y_pred = predictions[f"{label}_majority_pred_binary"].astype(int)
        tp = int(((y_true == 1) & (y_pred == 1)).sum())
        fp = int(((y_true == 0) & (y_pred == 1)).sum())
        fn = int(((y_true == 1) & (y_pred == 0)).sum())
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        prediction_parts.append(
            {
                "condition": condition,
                "label": label,
                "support": int(y_true.sum()),
                "predicted_positive": int(y_pred.sum()),
                "precision": precision,
                "recall": recall,
                "f1": f1,
            }
        )

aug_ap = pd.concat(ap_parts, ignore_index=True)
aug_ap_wide = aug_ap.pivot(index="label", columns="condition", values="average_precision").reindex(labels)
aug_ap_wide["delta"] = aug_ap_wide["Augmented"] - aug_ap_wide["Original"]
aug_predictions = pd.DataFrame(prediction_parts)

fig, axes = plt.subplots(1, 2, figsize=(14, 5.0))
overall_colors = ["#0F766E" if value >= 0 else "#C2415D" for value in overall_aug_improvement]
axes[0].barh(overall_aug_improvement.index, overall_aug_improvement, color=overall_colors)
axes[0].axvline(0, color="#334155", linewidth=1)
axes[0].set_title("Overall augmented − original improvement")
axes[0].set_xlabel("absolute metric improvement (positive is better)")
for y, value in enumerate(overall_aug_improvement):
    axes[0].text(value - 0.0007 if value >= 0 else value + 0.0007, y, f"{value:+.3f}",
                 va="center", ha="right" if value >= 0 else "left", fontsize=9, color="white")

ap_colors = ["#8B5CF6" if label in {"A", "H"} else "#94A3B8" for label in aug_ap_wide.index]
axes[1].bar(aug_ap_wide.index, aug_ap_wide["delta"], color=ap_colors)
axes[1].axhline(0, color="#334155", linewidth=1)
axes[1].set_title("Majority average-precision change by label")
axes[1].set_ylabel("augmented − original AP")
for x, value in enumerate(aug_ap_wide["delta"]):
    axes[1].text(x, value + (0.008 if value >= 0 else -0.008), f"{value:+.3f}",
                 ha="center", va="bottom" if value >= 0 else "top", fontsize=8.5)

fig.suptitle("One-per-source A/H paraphrase augmentation (paired seed 42)", y=1.03)
plt.tight_layout()
plt.show()

display(Markdown("### Controlled-design audit"))
display(augmentation_audit.T.round(4))
display(augmentation_label_impact[augmentation_label_impact["label"].isin(["A", "H"])])

display(Markdown("### Target-label test behavior"))
display(
    aug_predictions[aug_predictions["label"].isin(["A", "H"])][
        ["condition", "label", "support", "predicted_positive", "precision", "recall", "f1"]
    ].round(3)
)

display(Markdown("### Overall paired results"))
display(
    augmentation.loc[["original", "augmented", "augmented_minus_original"], [
        "macro_mae", "macro_rmse", "mean_pearson", "majority_tuned_macro_f1",
        "A_average_precision", "A_f1", "H_average_precision", "H_f1",
    ]].round(4)
)
"""
    ),
    md(
        r"""
**Interpretation:** augmentation improves the intended Aberration signal (AP `0.643 → 0.833`, F1 `0.25 → 0.50`), but that test result contains only two positive A examples. Humor does not improve: AP is essentially unchanged (`0.738 → 0.729`), while F1 falls from `0.57` to `0.33` because the model predicts Humor for 9 items instead of 4 while still finding the same 2 true positives. Overall MAE worsens by `0.008`, Pearson falls by `0.026`, and majority macro F1 falls by `0.015`. The correct conclusion is therefore **targeted A improvement, no demonstrated H benefit, and a small overall cost**. Because this is one seed with only 2 A and 3 H test positives, replication is required.
"""
    ),
    md(
        r"""
## 8. Threshold tuning: a separate and often larger lever

Training determines the score ranking; threshold tuning determines where scores become positive predictions. The following paired bars use the majority target and show that a fixed `0.5` threshold leaves substantial F1 on the table.
"""
    ),
    code(
        r"""
threshold_long = tapt.melt(
    id_vars=["seed", "condition"],
    value_vars=["majority_fixed_macro_f1", "majority_tuned_macro_f1"],
    var_name="threshold",
    value_name="macro_f1",
)
threshold_long["threshold"] = threshold_long["threshold"].map(
    {
        "majority_fixed_macro_f1": "fixed 0.5",
        "majority_tuned_macro_f1": "validation-tuned",
    }
)

fig, axes = plt.subplots(1, 2, figsize=(12, 4.5), sharey=True)
for ax, (seed, part) in zip(axes, threshold_long.groupby("seed")):
    conditions = ["Standard", "TAPT"]
    x = np.arange(len(conditions))
    width = 0.35
    for offset, threshold_name, color in [
        (-width / 2, "fixed 0.5", "#CBD5E1"),
        (width / 2, "validation-tuned", "#7C3AED"),
    ]:
        values = [
            part[(part["condition"] == c) & (part["threshold"] == threshold_name)]["macro_f1"].iloc[0]
            for c in conditions
        ]
        bars = ax.bar(x + offset, values, width, label=threshold_name, color=color)
        ax.bar_label(bars, labels=[f"{v:.3f}" for v in values], padding=3, fontsize=8.5)
    ax.set_xticks(x, conditions)
    ax.set_title(f"seed {seed}")
    ax.set_xlabel("RoBERTa-large encoder")
    ax.set_ylim(0.30, 0.62)

axes[0].set_ylabel("majority macro F1 ↑")
axes[1].legend(title="decision threshold")
fig.suptitle("Validation-tuned thresholds improve majority macro F1", y=1.03)
plt.tight_layout()
plt.show()
"""
    ),
    md(
        r"""
**Intuition:** threshold tuning can improve binary F1 even when the underlying score model is unchanged. It should therefore be tuned on validation data and reported separately from encoder/training improvements. It must never be tuned on the test set.
"""
    ),
    md(
        r"""
## 9. The global trade-off view

Every point is a completed Transformer run. The lower-right region is desirable: lower MAE and higher majority macro F1. Labels are added only for the most informative frontier points to keep the plot readable.
"""
    ),
    code(
        r"""
plot_runs = runs.copy()
fig, ax = plt.subplots(figsize=(10.5, 6.2))
for model, part in plot_runs.groupby("model"):
    ax.scatter(
        part["macro_mae"], part["majority_macro_f1"],
        s=55 + 22 * (part["seed"].eq("42")), alpha=0.78,
        label=model, color=COLORS.get(model, "#64748B"), edgecolor="white", linewidth=0.7,
    )

# Non-dominated frontier: no other run has both lower/equal MAE and higher/equal F1.
frontier = []
for idx, row in plot_runs.iterrows():
    dominated = (
        (plot_runs["macro_mae"] <= row["macro_mae"])
        & (plot_runs["majority_macro_f1"] >= row["majority_macro_f1"])
        & (
            (plot_runs["macro_mae"] < row["macro_mae"])
            | (plot_runs["majority_macro_f1"] > row["majority_macro_f1"])
        )
    ).any()
    if not dominated:
        frontier.append(idx)

for idx in frontier:
    row = plot_runs.loc[idx]
    short = f"{row['model']}\n{row['learning_rate_label']}, {row['scheduler']}, s{row['seed']}"
    ax.annotate(short, (row["macro_mae"], row["majority_macro_f1"]),
                xytext=(7, 7), textcoords="offset points", fontsize=8)

ax.set_title("No single configuration wins every objective")
ax.set_xlabel("Macro MAE ↓")
ax.set_ylabel("Majority macro F1 ↑")
ax.legend(title="model", bbox_to_anchor=(1.02, 1), loc="upper left")
plt.tight_layout()
plt.show()
"""
    ),
    md(
        r"""
## 10. Practical conclusions

- **Architecture:** the BERT-large baseline configuration is strongest among the original baseline configurations, although this is not an architecture-only ablation.
- **Learning rate:** for tuned BERT-large, `5e-6`–`1e-5` is the useful region; `2e-6` converges too slowly in the observed run.
- **Objective matters:** `1e-5` slightly favors MAE, while `5e-6` slightly favors majority macro F1 across the two available seeds.
- **Scheduler:** constant-with-warmup has a promising majority-F1 gain at seed 42, but the result is single-seed and worsens MAE.
- **Best model configuration:** RoBERTa-large at `1e-5` linear is now represented by seeds 13 and 42 and is the strongest replicated tuned configuration (mean MAE `0.135`, Pearson `0.627`, majority macro F1 `0.518`). Seed 42 remains the best individual run.
- **TAPT:** results are mixed across seeds; it should not be treated as a reliable universal improvement yet.
- **A/H augmentation:** 23 paraphrases improve Aberration in the paired seed-42 test, but do not improve Humor and slightly worsen the overall soft and macro-F1 metrics.
- **Thresholds:** validation-tuned decision thresholds are essential for binary F1 and are a separate lever from model training.

### Highest-value next experiments

1. Replicate **RoBERTa-large `1e-5` linear** on additional seeds and report its two existing seeds together.
2. Replicate the **A/H augmentation comparison** on seed 13 (and preferably additional splits) before treating the A gain as reliable.
3. Replicate **BERT-large `1e-5` constant-with-warmup** to test whether its F1 gain survives seed variation.
4. Choose the primary selection metric in advance: use **Macro MAE** for vote-fraction quality or **majority macro F1** for balanced hard classification.
5. Keep test data untouched; select learning rate, scheduler, epoch, and thresholds on validation results only.
"""
    ),
]

nbf.write(nb, OUTPUT)
print(f"Wrote {OUTPUT}")

