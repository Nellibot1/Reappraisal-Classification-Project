"""Build the compact experiment-comparison figures used by the root README."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from compare_reduced_labels import compare as compare_reduced_labels


ROOT = Path(__file__).resolve().parents[2]
FIGURE_PATH = ROOT / "docs/experiments/figures/latest-experiment-comparison.png"
EQBENCH_FIGURE_PATH = ROOT / "docs/experiments/figures/eqbench-model-screen.png"


def load_json(path: Path) -> dict:
    with path.open(encoding="utf-8") as handle:
        return json.load(handle)


def fixed_split_roberta() -> dict[str, dict[str, float]]:
    evaluation_dir = ROOT / "server-results-2026-12-15/evaluation"
    file_stems = {
        "Original RoBERTa": "original",
        "Uniform augmentation": "uniform",
        "Balance-aware augmentation": "balanced",
    }
    output: dict[str, dict[str, float]] = {}
    for display_name, condition in file_stems.items():
        runs = [
            load_json(path)
            for path in sorted(
                evaluation_dir.glob(
                    f"roberta_large_{condition}_balanced_study_paired_seed*_metrics.json"
                )
            )
        ]
        if len(runs) != 3:
            raise ValueError(f"Expected three completed training seeds for {condition}")
        output[display_name] = {
            "mae": float(np.mean([run["soft_summary"]["macro_mae"] for run in runs])),
            "f1": float(
                np.mean(
                    [
                        run["binary_scheme_metrics"]["majority"]["tuned_binary_metrics"][
                            "macro_f1"
                        ]
                        for run in runs
                    ]
                )
            ),
        }
    return output


def fixed_split_kimi() -> dict[str, float]:
    summary = pd.read_csv(
        ROOT / "server-results-2026-12-20/llm-prompt-experiments/test_summary.csv"
    )
    row = summary.loc[
        summary["condition"].eq("p3_definitions_one_direct_joint")
    ].iloc[0]
    return {"mae": float(row["macro_mae"]), "f1": float(row["macro_f1"])}


def supervised_metrics(protocol: str, approach: str) -> dict[str, float]:
    paths = {
        ("fivefold", "Conventional RoBERTa"): ROOT
        / "server-results-2026-12-17/Code/BERT_models/experiments/conventional_roberta/multilabel_5fold/FacebookAI__roberta-large/binomial_nll/oof_seed_ensemble_metrics.json",
        ("fivefold", "Label-aware RoBERTa"): ROOT
        / "server-results-2026-12-15/Code/BERT_models/experiments/label_aware/multilabel_5fold/FacebookAI__roberta-large/binomial_nll/oof_seed_ensemble_metrics.json",
        ("loso", "Conventional RoBERTa"): ROOT
        / "server-results-2026-12-20/conventional-roberta-loso/FacebookAI__roberta-large/binomial_nll/oof_seed_ensemble_metrics.json",
        ("loso", "Label-aware RoBERTa"): ROOT
        / "server-results-2026-12-17/Code/BERT_models/experiments/label_aware/loso_situation/FacebookAI__roberta-large/binomial_nll/oof_seed_ensemble_metrics.json",
    }
    metrics = load_json(paths[(protocol, approach)])
    return {
        "mae": metrics["soft"]["macro_mae"],
        "pearson": metrics["soft"]["mean_pearson"],
        "f1": metrics["binary_schemes"]["majority"]["macro_f1"],
    }


def jev_metrics(protocol: str, blend: bool = False) -> dict[str, float]:
    summary = load_json(
        ROOT / "Code/Jev/outputs/full_protocol_analysis/analysis_summary.json"
    )["summaries"]
    key = "multilabel_5fold" if protocol == "fivefold" else "loso_situation"
    assert summary[key]["n_items"] == 606
    values = summary[key]["bert_jev_ensemble" if blend else "jev"]
    return {
        "mae": values["soft"]["macro_mae"],
        "f1": values["majority" if blend else "fold_validation_tuned"]["macro_f1"],
    }


def targeted_augmentation() -> dict[str, float]:
    folder = ROOT / "Code/BERT_models/experiments/augmentation/final_ah_one_per_source"
    rows = pd.concat([
        pd.read_csv(folder / f"roberta_large_augmentation_comparison_seed{seed}.csv", index_col=0)
        for seed in (7, 13, 42)
    ]).loc["augmented"]
    return {"mae": rows["macro_mae"].mean(), "f1": rows["majority_tuned_macro_f1"].mean()}


BLUE, TEAL, GOLD, PURPLE, GRAY = "#456EAA", "#168A88", "#B77A25", "#8058A1", "#8995A3"
plt.rcParams.update({
    "font.size": 11, "axes.titlesize": 12, "axes.labelsize": 11,
    "figure.dpi": 150, "axes.spines.top": False, "axes.spines.right": False,
    "axes.spines.left": False, "axes.spines.bottom": False,
    "text.color": "#182C3E", "axes.labelcolor": "#182C3E",
    "xtick.color": "#425467", "ytick.color": "#182C3E",
})


def panel(ax, names, values, colors, limit, title, *, decimals=3):
    y = np.arange(len(names))
    bars = ax.barh(y, values, height=.64, color=colors)
    ax.set_yticks(y, names)
    ax.invert_yaxis()
    ax.set_xlim(0, limit)
    ax.set_title(title, loc="left", fontweight="bold")
    ax.tick_params(axis="both", length=0)
    ax.grid(axis="x", color="#DCE3EA", linewidth=.8)
    ax.set_axisbelow(True)
    for bar, value in zip(bars, values):
        ax.text(value + limit * .015, bar.get_y() + bar.get_height()/2,
                f"{value:.{decimals}f}", va="center", fontsize=10)


def paired_panel(ax, names, first, second, limit, title, *, decimals=3):
    y = np.arange(len(names))
    ax.barh(y-.18, first, height=.32, color=BLUE)
    ax.barh(y+.18, second, height=.32, color=TEAL)
    ax.set_yticks(y, names)
    ax.invert_yaxis()
    ax.set_xlim(0, limit)
    ax.set_title(title, loc="left", fontweight="bold")
    ax.tick_params(axis="both", length=0)
    ax.grid(axis="x", color="#DCE3EA", linewidth=.8)
    ax.set_axisbelow(True)
    for offset, values in ((-.18, first), (.18, second)):
        for index, value in enumerate(values):
            ax.text(value+limit*.012, index+offset, f"{value:.{decimals}f}",
                    va="center", fontsize=9)


def save(fig, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def build() -> None:
    fixed = fixed_split_roberta()
    fixed["Kimi K3 few-shot"] = fixed_split_kimi()
    fixed["Targeted A/H augmentation"] = targeted_augmentation()
    names = sorted(fixed, key=lambda n: fixed[n]["f1"], reverse=True)
    colors = [PURPLE if n.startswith("Kimi") else GOLD if n.startswith("Targeted") else
              GRAY if n.startswith("Original") else TEAL for n in names]
    protocols = ("fivefold", "loso")
    robust = {
        protocol: {
            "Conventional RoBERTa": supervised_metrics(protocol, "Conventional RoBERTa"),
            "Label-aware RoBERTa": supervised_metrics(protocol, "Label-aware RoBERTa"),
            "Jev zero-shot": jev_metrics(protocol),
            "BERT Large + Jev": jev_metrics(protocol, blend=True),
        }
        for protocol in protocols
    }
    robust_names = sorted(robust["fivefold"], key=lambda n: robust["fivefold"][n]["f1"], reverse=True)
    fig = plt.figure(figsize=(11.5, 9.0), layout="constrained")
    top, bottom = fig.subfigures(2, 1, hspace=.08)
    fig.suptitle("Latest eight-label experiment comparisons", fontsize=17, fontweight="bold")
    top.suptitle("Fixed-split test · 91 original responses", fontsize=13, fontweight="bold")
    axes = top.subplots(1, 2)
    panel(axes[0], names, [fixed[n]["mae"] for n in names], colors, .16, "Macro MAE ↓")
    panel(axes[1], names, [fixed[n]["f1"] for n in names], colors, .70, "Majority macro F1 ↑")
    axes[1].tick_params(labelleft=False)
    bottom.suptitle("Full dataset · 606 original responses · fold-local thresholds", fontsize=13, fontweight="bold")
    axes = bottom.subplots(1, 2)
    for ax, metric, limit, title in zip(axes, ("mae", "f1"), (.29, .67), ("Macro MAE ↓", "Majority macro F1 ↑")):
        paired_panel(ax, robust_names, [robust["fivefold"][n][metric] for n in robust_names],
                     [robust["loso"][n][metric] for n in robust_names], limit, title)
    axes[1].tick_params(labelleft=False)
    from matplotlib.patches import Patch
    axes[1].legend(handles=[Patch(color=BLUE, label="5-fold OOF (known situations)"),
                           Patch(color=TEAL, label="LOSO (unseen situation)")],
                   frameon=False, loc="lower right", bbox_to_anchor=(1, -0.29), fontsize=10)
    save(fig, FIGURE_PATH)


def build_eqbench_screen() -> None:
    screen = pd.read_csv(ROOT / "Code/LLM/downloaded_results/eqbench_validation_20261220_final/validation_summary.csv")
    screen = screen.loc[screen["condition"].eq("screen_eqbench_low")].sort_values("macro_mae")
    audit = pd.read_csv(ROOT / "docs/experiments/results/reasoning-cache-audit/validation_summary.csv")
    few = audit.loc[audit["condition"].isin(["r_minimal", "r_low", "r_high"]) & audit["n_rows"].eq(91)].sort_values("macro_mae")
    assert len(screen) == 6 and screen["n_rows"].eq(91).all()
    palette = {"Claude Opus 5": BLUE, "Claude Fable 5": TEAL, "Kimi K3": PURPLE}
    fig = plt.figure(figsize=(11.5, 9.0), layout="constrained")
    top, bottom = fig.subfigures(2, 1, hspace=.08)
    fig.suptitle("LLM validation results · 91 responses · eight labels", fontsize=17, fontweight="bold")
    for subfig, frame, title, labels in [
        (top, screen, "Common zero-shot prompt", screen["model_name"].tolist()),
        (bottom, few, "Few-shot prompt · one example per label · completed runs only",
         (few["model_name"] + " · " + few["reasoning_effort"]).tolist()),
    ]:
        subfig.suptitle(title, fontweight="bold", fontsize=13)
        axes = subfig.subplots(1, 2)
        colors = [palette.get(n, GRAY) for n in frame["model_name"]]
        panel(axes[0], labels, frame["macro_mae"], colors, .20, "Macro MAE ↓")
        panel(axes[1], labels, frame["macro_f1"], colors, .85, "Majority macro F1 at 0.5 ↑")
        axes[1].tick_params(labelleft=False)
    save(fig, EQBENCH_FIGURE_PATH)


def build_reduced_labels() -> None:
    results = compare_reduced_labels()
    means = results.groupby("condition").mean(numeric_only=True)
    names = ["Original training data", "Uniform augmentation"]
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 3.25), layout="constrained")
    fig.suptitle("Six retained labels · 91 test responses · three-seed means", fontsize=15, fontweight="bold")
    for ax, metric, limit, title, decimals in [
        (axes[0], "macro_mae", .185, "Macro MAE ↓", 4),
        (axes[1], "majority_macro_f1", .77, "Majority macro F1 ↑", 3),
    ]:
        paired_panel(ax, names, [means.loc[f"{c}_8", metric] for c in ("original", "uniform")],
                     [means.loc[f"{c}_6", metric] for c in ("original", "uniform")], limit, title, decimals=decimals)
    axes[1].tick_params(labelleft=False)
    from matplotlib.patches import Patch
    axes[1].legend(handles=[Patch(color=BLUE, label="8 trained outputs"), Patch(color=TEAL, label="6 trained outputs")],
                   frameon=False, loc="lower right", bbox_to_anchor=(1, -.28), fontsize=10, ncol=2)
    save(fig, FIGURE_PATH.with_name("reduced-label-comparison.png"))


def build_deberta() -> None:
    summary = pd.read_csv(ROOT / "Code/BERT_models/downloaded_results/deberta_v3_large_lr_screen_seed42_final/results/deberta_v3_large_validation_summary.csv").sort_values("macro_mae")
    assert len(summary) == 3 and summary["test_rows_evaluated"].eq(0).all()
    names = [f"LR {x:.0e}" for x in summary["learning_rate"]]
    colors = [BLUE, GRAY, GRAY]
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.25), layout="constrained")
    fig.suptitle("DeBERTa-v3-large · validation only · training seed 42", fontsize=15, fontweight="bold")
    panel(axes[0], names, summary["macro_mae"], colors, .17, "Macro MAE ↓", decimals=4)
    panel(axes[1], names, summary["majority_fixed_0_5_macro_f1"], colors, .60, "Majority macro F1 at 0.5 ↑")
    axes[1].tick_params(labelleft=False)
    save(fig, FIGURE_PATH.with_name("deberta-learning-rate.png"))


if __name__ == "__main__":
    build()
    build_eqbench_screen()
    build_reduced_labels()
    build_deberta()
