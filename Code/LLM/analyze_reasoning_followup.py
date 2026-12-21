#!/usr/bin/env python3
"""Compare low and high reasoning for the Opus/Fable validation follow-up."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd


LABELS = ("GM", "PR", "A", "EJ", "N", "UC", "V", "H")
DEFAULT_MODELS = ("claude_opus_5", "claude_fable_5")
CONDITIONS = ("r_low", "r_high")


def parse_args() -> argparse.Namespace:
    project_dir = Path(__file__).resolve().parents[2]
    parser = argparse.ArgumentParser(
        description=(
            "Create a paired validation comparison of low versus high reasoning. "
            "A negative high-minus-low MAE favors high reasoning."
        )
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=project_dir / "Code/LLM/outputs/prompt_experiments_seed42",
    )
    parser.add_argument("--models", nargs="+", default=list(DEFAULT_MODELS))
    parser.add_argument("--bootstrap-samples", type=int, default=50_000)
    parser.add_argument("--bootstrap-seed", type=int, default=42)
    return parser.parse_args()


def row_mae(predictions: pd.DataFrame) -> pd.Series:
    errors = [
        (predictions[f"{label}_score"] - predictions[label]).abs()
        for label in LABELS
    ]
    return pd.concat(errors, axis=1).mean(axis=1)


def paired_bootstrap_interval(
    differences: np.ndarray,
    *,
    samples: int,
    seed: int,
) -> tuple[float, float]:
    if samples <= 0:
        raise ValueError("--bootstrap-samples must be positive.")
    rng = np.random.default_rng(seed)
    indices = rng.integers(0, len(differences), size=(samples, len(differences)))
    bootstrapped = differences[indices].mean(axis=1)
    lower, upper = np.quantile(bootstrapped, [0.025, 0.975])
    return float(lower), float(upper)


def load_predictions(output_dir: Path, model: str, condition: str) -> pd.DataFrame:
    path = output_dir / "validation_predictions" / f"{model}__{condition}.csv"
    if not path.exists():
        raise FileNotFoundError(
            f"Missing complete predictions for {model}/{condition}: {path}"
        )
    table = pd.read_csv(path)
    required = {"key", *LABELS, *(f"{label}_score" for label in LABELS)}
    missing = required - set(table.columns)
    if missing:
        raise ValueError(f"{path} is missing columns: {sorted(missing)}")
    if table["key"].duplicated().any():
        raise ValueError(f"{path} contains duplicate keys.")
    return table


def metric_row(summary: pd.DataFrame, model: str, condition: str) -> pd.Series:
    selected = summary.loc[
        summary["model_key"].eq(model) & summary["condition"].eq(condition)
    ]
    if len(selected) != 1:
        raise ValueError(
            f"Expected one validation summary row for {model}/{condition}; "
            f"found {len(selected)}."
        )
    return selected.iloc[0]


def analyze(args: argparse.Namespace) -> tuple[pd.DataFrame, dict[str, object]]:
    output_dir = args.output_dir.resolve()
    summary_path = output_dir / "validation_summary.csv"
    if not summary_path.exists():
        raise FileNotFoundError(f"Missing validation summary: {summary_path}")
    summary = pd.read_csv(summary_path)

    rows: list[dict[str, object]] = []
    for model_index, model in enumerate(args.models):
        low_summary = metric_row(summary, model, "r_low")
        high_summary = metric_row(summary, model, "r_high")
        low = load_predictions(output_dir, model, "r_low")
        high = load_predictions(output_dir, model, "r_high")

        merged = low[["key"]].merge(
            high[["key"]], on="key", how="outer", indicator=True
        )
        if not merged["_merge"].eq("both").all() or len(low) != len(high):
            raise ValueError(f"Validation keys differ for {model} low versus high.")

        low = low.sort_values("key").reset_index(drop=True)
        high = high.sort_values("key").reset_index(drop=True)
        if not low["key"].equals(high["key"]):
            raise ValueError(f"Validation row order could not be aligned for {model}.")

        differences = (row_mae(high) - row_mae(low)).to_numpy(dtype=float)
        ci_low, ci_high = paired_bootstrap_interval(
            differences,
            samples=args.bootstrap_samples,
            seed=args.bootstrap_seed + model_index,
        )
        mae_delta = float(high_summary["macro_mae"] - low_summary["macro_mae"])
        high_reliably_better = ci_high < 0
        recommendation = (
            "select_high"
            if high_reliably_better
            else "retain_low_no_reliable_mae_improvement"
        )

        row: dict[str, object] = {
            "model_key": model,
            "model_name": low_summary["model_name"],
            "n_validation_rows": len(low),
            "low_macro_mae": low_summary["macro_mae"],
            "high_macro_mae": high_summary["macro_mae"],
            "high_minus_low_macro_mae": mae_delta,
            "mae_delta_ci_2_5": ci_low,
            "mae_delta_ci_97_5": ci_high,
            "low_macro_rmse": low_summary["macro_rmse"],
            "high_macro_rmse": high_summary["macro_rmse"],
            "low_mean_pearson": low_summary["mean_pearson"],
            "high_mean_pearson": high_summary["mean_pearson"],
            "low_mean_brier": low_summary["mean_brier"],
            "high_mean_brier": high_summary["mean_brier"],
            "low_soft_bce": low_summary["soft_bce"],
            "high_soft_bce": high_summary["soft_bce"],
            "low_macro_f1": low_summary["macro_f1"],
            "high_macro_f1": high_summary["macro_f1"],
            "low_median_latency_seconds": low_summary["median_latency_seconds"],
            "high_median_latency_seconds": high_summary["median_latency_seconds"],
            "low_usage_cost": low_summary["usage_cost"],
            "high_usage_cost": high_summary["usage_cost"],
            "recommendation": recommendation,
        }
        rows.append(row)

    result = pd.DataFrame(rows).sort_values("low_macro_mae").reset_index(drop=True)
    metadata: dict[str, object] = {
        "design": "paired low-versus-high reasoning comparison on frozen validation rows",
        "models": list(args.models),
        "conditions": list(CONDITIONS),
        "primary_metric": "macro_mae",
        "delta_definition": "high_minus_low; negative favors high reasoning",
        "selection_rule": (
            "select high only when the paired row-bootstrap 95% interval for "
            "high-minus-low MAE lies entirely below zero; otherwise retain low"
        ),
        "bootstrap_samples": args.bootstrap_samples,
        "bootstrap_seed": args.bootstrap_seed,
        "test_split_used": False,
    }
    return result, metadata


def main() -> int:
    args = parse_args()
    table, metadata = analyze(args)
    output_dir = args.output_dir.resolve()
    csv_path = output_dir / "reasoning_followup_summary.csv"
    json_path = output_dir / "reasoning_followup_analysis.json"
    table.to_csv(csv_path, index=False)
    with json_path.open("w", encoding="utf-8") as handle:
        json.dump(
            {**metadata, "results": table.to_dict(orient="records")},
            handle,
            indent=2,
            ensure_ascii=False,
        )
        handle.write("\n")

    display_columns = [
        "model_name",
        "low_macro_mae",
        "high_macro_mae",
        "high_minus_low_macro_mae",
        "mae_delta_ci_2_5",
        "mae_delta_ci_97_5",
        "recommendation",
    ]
    print(table[display_columns].to_string(index=False))
    print(f"\nWrote {csv_path}")
    print(f"Wrote {json_path}")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (ValueError, FileNotFoundError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        raise SystemExit(2)
