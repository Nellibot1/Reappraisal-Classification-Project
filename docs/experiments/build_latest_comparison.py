"""Build the compact experiment-comparison figures used by the root README."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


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


def jev_metrics(protocol: str) -> dict[str, float]:
    summary = load_json(
        ROOT / "Code/Jev/outputs/full_protocol_analysis/analysis_summary.json"
    )["summaries"]
    key = "multilabel_5fold" if protocol == "fivefold" else "loso_situation"
    values = summary[key]["jev"]
    return {
        "mae": values["soft"]["macro_mae"],
        "pearson": values["soft"]["mean_pearson"],
        "f1": values["fold_validation_tuned"]["macro_f1"],
    }


def label_bars(ax: plt.Axes, bars, decimals: int = 3) -> None:
    for bar in bars:
        value = bar.get_height()
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            value + 0.006,
            f"{value:.{decimals}f}",
            ha="center",
            va="bottom",
            fontsize=9,
        )


def build() -> None:
    fixed = fixed_split_roberta()
    fixed["Kimi K3 few-shot"] = fixed_split_kimi()

    fixed_names = list(fixed)
    fixed_colors = ["#4C78A8", "#72B7B2", "#F2CF5B", "#E45756"]
    robustness_names = ["Conventional RoBERTa", "Label-aware RoBERTa", "Jev zero-shot"]
    robustness_colors = ["#4C78A8", "#B279A2", "#59A14F"]
    robustness = {
        protocol: {
            "Conventional RoBERTa": supervised_metrics(protocol, "Conventional RoBERTa"),
            "Label-aware RoBERTa": supervised_metrics(protocol, "Label-aware RoBERTa"),
            "Jev zero-shot": jev_metrics(protocol),
        }
        for protocol in ("fivefold", "loso")
    }

    plt.rcParams.update(
        {
            "font.size": 10,
            "axes.titlesize": 12,
            "axes.labelsize": 10,
            "figure.dpi": 150,
        }
    )
    fig, axes = plt.subplots(1, 3, figsize=(15, 5.2), constrained_layout=True)

    mae_values = [fixed[name]["mae"] for name in fixed_names]
    bars = axes[0].bar(range(len(fixed_names)), mae_values, color=fixed_colors)
    axes[0].set_title("Same 91-item test set: soft-label error")
    axes[0].set_ylabel("Macro MAE (lower is better)")
    axes[0].set_ylim(0, 0.16)
    axes[0].set_xticks(range(len(fixed_names)), fixed_names, rotation=28, ha="right")
    label_bars(axes[0], bars)

    f1_values = [fixed[name]["f1"] for name in fixed_names]
    bars = axes[1].bar(range(len(fixed_names)), f1_values, color=fixed_colors)
    axes[1].set_title("Same 91-item test set: majority labels")
    axes[1].set_ylabel("Macro F1 (higher is better)")
    axes[1].set_ylim(0, 0.68)
    axes[1].set_xticks(range(len(fixed_names)), fixed_names, rotation=28, ha="right")
    label_bars(axes[1], bars)

    x = np.arange(2)
    width = 0.24
    protocol_labels = ["5-fold OOF\nknown situations", "LOSO\nunseen situation"]
    for offset, (name, color) in enumerate(zip(robustness_names, robustness_colors)):
        values = [robustness[p][name]["f1"] for p in ("fivefold", "loso")]
        bars = axes[2].bar(x + (offset - 1) * width, values, width, label=name, color=color)
        label_bars(axes[2], bars)
    axes[2].set_title("All 606 items: robustness")
    axes[2].set_ylabel("Majority macro F1 (higher is better)")
    axes[2].set_ylim(0, 0.64)
    axes[2].set_xticks(x, protocol_labels)
    axes[2].legend(frameon=False, fontsize=9, loc="lower left")

    for ax in axes:
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", alpha=0.2)
        ax.set_axisbelow(True)

    fig.suptitle("What the newest experiments add", fontsize=16, fontweight="bold")
    FIGURE_PATH.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIGURE_PATH, bbox_inches="tight")
    plt.close(fig)


def build_eqbench_screen() -> None:
    summary = pd.read_csv(
        ROOT
        / "Code/LLM/downloaded_results/eqbench_validation_20261220_final/validation_summary.csv"
    )
    summary = (
        summary.loc[summary["condition"].eq("screen_eqbench_low")]
        .sort_values("macro_mae")
        .reset_index(drop=True)
    )

    names = summary["model_name"].tolist()
    y = np.arange(len(names))
    colors = [
        "#4C78A8" if name == "Claude Opus 5" else "#E45756" if name == "Kimi K3" else "#9AA0A6"
        for name in names
    ]

    fig, axes = plt.subplots(1, 2, figsize=(12, 5.2), sharey=True, constrained_layout=True)
    mae_bars = axes[0].barh(y, summary["macro_mae"], color=colors)
    axes[0].invert_yaxis()
    axes[0].set_yticks(y, names)
    axes[0].set_xlabel("Macro MAE (lower is better)")
    axes[0].set_title("Primary soft-label error")
    axes[0].set_xlim(0, 0.19)
    for bar, value in zip(mae_bars, summary["macro_mae"]):
        axes[0].text(
            value + 0.002,
            bar.get_y() + bar.get_height() / 2,
            f"{value:.3f}",
            va="center",
            fontsize=9,
        )

    f1_bars = axes[1].barh(y, summary["macro_f1"], color=colors)
    axes[1].set_xlabel("Majority macro F1 at 0.5 (higher is better)")
    axes[1].set_title("Binary classification on validation")
    axes[1].set_xlim(0, 0.78)
    for bar, value in zip(f1_bars, summary["macro_f1"]):
        axes[1].text(
            value + 0.008,
            bar.get_y() + bar.get_height() / 2,
            f"{value:.3f}",
            va="center",
            fontsize=9,
        )

    for ax in axes:
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="x", alpha=0.2)
        ax.set_axisbelow(True)

    fig.suptitle(
        "EQ-Bench shortlist on one identical zero-shot prompt",
        fontsize=15,
        fontweight="bold",
    )
    EQBENCH_FIGURE_PATH.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(EQBENCH_FIGURE_PATH, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    build()
    build_eqbench_screen()
