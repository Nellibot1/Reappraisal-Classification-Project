"""Run the paired original-vs-A/H-augmented RoBERTa-large experiment.

The runner reuses the canonical classifier implementation from
``BERT_Soft_Label_LR_Epoch_Tuning.ipynb`` and changes only the training
dataset.  Validation and test data are loaded from the controlled
augmentation export and are therefore identical for both conditions.
"""

from __future__ import annotations

import argparse
import gc
import json
from dataclasses import replace
from pathlib import Path

import pandas as pd

import run_roberta_tapt_comparison as canonical


REQUIRED_TEXT_COLUMNS = {"key", "SITUATION", "REAPPRAISAL"}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Train matched RoBERTa-large classifiers on the original and "
            "final A/H-augmented seed-42 training datasets."
        )
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Training initialization and dataloader seed (default: 42).",
    )
    parser.add_argument(
        "--smoke-test",
        action="store_true",
        help="Run one epoch per condition in a separate smoke-test directory.",
    )
    parser.add_argument(
        "--rerun-completed",
        action="store_true",
        help="Retrain conditions whose completed metrics JSON already exists.",
    )
    parser.add_argument(
        "--allow-cpu",
        action="store_true",
        help="Permit execution without CUDA. Full CPU runs are not recommended.",
    )
    return parser.parse_args()


def load_frame(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f"Required controlled dataset is missing: {path}")
    frame = pd.read_csv(path, dtype={"source_key": str})
    missing = REQUIRED_TEXT_COLUMNS - set(frame.columns)
    if missing:
        raise ValueError(f"{path.name} is missing columns: {sorted(missing)}")
    return frame


def assert_controlled_design(
    original: pd.DataFrame,
    augmented: pd.DataFrame,
    validation: pd.DataFrame,
    test: pd.DataFrame,
) -> None:
    label_columns = [
        *canonical.LABEL_COLS,
        *[f"{label}_positive_votes" for label in canonical.LABEL_COLS],
        *[f"{label}_n_votes" for label in canonical.LABEL_COLS],
    ]
    required = set(label_columns)
    for name, frame in {
        "original": original,
        "augmented": augmented,
        "validation": validation,
        "test": test,
    }.items():
        missing = required - set(frame.columns)
        if missing:
            raise ValueError(f"{name} dataset is missing columns: {sorted(missing)}")

    if len(original) != 424 or len(augmented) != 447:
        raise ValueError(
            "Unexpected controlled training sizes: "
            f"original={len(original)}, augmented={len(augmented)}."
        )
    if len(validation) != 91 or len(test) != 91:
        raise ValueError(
            "Unexpected evaluation sizes: "
            f"validation={len(validation)}, test={len(test)}."
        )
    if "is_augmented" not in augmented:
        raise ValueError("Augmented training data has no is_augmented column.")

    augmented_mask = augmented["is_augmented"].astype(str).str.lower().eq("true")
    if int(augmented_mask.sum()) != 23:
        raise ValueError(
            "Expected exactly 23 synthetic rows; "
            f"found {int(augmented_mask.sum())}."
        )

    augmented_originals = augmented.loc[~augmented_mask].reset_index(drop=True)
    shared_columns = list(original.columns)
    expected_originals = original.reset_index(drop=True)[shared_columns].copy()
    actual_originals = augmented_originals[shared_columns].copy()
    # Synthetic string IDs make pandas infer the augmented key column as text,
    # while the all-original file is inferred as integer.  Compare identifier
    # values canonically rather than rejecting this harmless dtype difference.
    for column in ("key", "source_key", "request_id"):
        if column in shared_columns:
            expected_originals[column] = (
                expected_originals[column].astype("string").fillna("")
            )
            actual_originals[column] = (
                actual_originals[column].astype("string").fillna("")
            )
    if not actual_originals.equals(expected_originals):
        raise ValueError(
            "The original portion of the augmented dataset differs from the "
            "baseline training dataset."
        )

    train_keys = set(original["key"].astype(str))
    validation_keys = set(validation["key"].astype(str))
    test_keys = set(test["key"].astype(str))
    if train_keys & validation_keys or train_keys & test_keys or validation_keys & test_keys:
        raise ValueError("Train, validation, and test source keys are not disjoint.")

    synthetic_sources = set(
        augmented.loc[augmented_mask, "source_key"].dropna().astype(str)
    )
    if not synthetic_sources.issubset(train_keys):
        raise ValueError("At least one synthetic source is outside the training split.")


def load_completed_result(
    config,
    run_id: str,
    output_dir: Path,
    rerun_completed: bool,
):
    if rerun_completed:
        return None
    result = canonical.load_existing_result(config, run_id, output_dir)
    if result is not None:
        print(f"Skipping completed run: {config.experiment_name} | {run_id}")
    return result


def majority_label_metrics(result: dict, labels: tuple[str, ...] = ("A", "H")) -> dict:
    payload = result["binary_scheme_metrics"]["majority"]
    average_precision = {
        row["label"]: row["average_precision"]
        for row in payload["test_average_precision_tuned"]
    }
    report = payload["tuned_classification_report"]
    rows = {}
    for line in report.splitlines():
        pieces = line.split()
        if pieces and pieces[0] in labels and len(pieces) >= 5:
            rows[pieces[0]] = {
                "precision": float(pieces[1]),
                "recall": float(pieces[2]),
                "f1": float(pieces[3]),
                "support": int(pieces[4]),
            }

    metrics = {
        "macro_mae": result["soft_summary"]["macro_mae"],
        "macro_rmse": result["soft_summary"]["macro_rmse"],
        "mean_pearson": result["soft_summary"]["mean_pearson"],
        "majority_tuned_macro_f1": payload["tuned_binary_metrics"]["macro_f1"],
    }
    for label in labels:
        metrics[f"{label}_average_precision"] = average_precision.get(label)
        metrics[f"{label}_precision"] = rows.get(label, {}).get("precision")
        metrics[f"{label}_recall"] = rows.get(label, {}).get("recall")
        metrics[f"{label}_f1"] = rows.get(label, {}).get("f1")
        metrics[f"{label}_support"] = rows.get(label, {}).get("support")
    return metrics


def write_comparison(results: dict[str, dict], output_dir: Path, seed: int) -> Path:
    rows = []
    for condition, result in results.items():
        row = {"condition": condition, "seed": seed}
        row.update(majority_label_metrics(result))
        rows.append(row)
    table = pd.DataFrame(rows).set_index("condition")

    delta = table.loc["augmented"] - table.loc["original"]
    delta["seed"] = seed
    delta.name = "augmented_minus_original"
    comparison = pd.concat([table, delta.to_frame().T])
    path = output_dir / f"roberta_large_augmentation_comparison_seed{seed}.csv"
    comparison.to_csv(path)
    print("\nPaired comparison:")
    print(comparison.to_string())
    print(f"\nComparison table: {path}")
    return path


def main() -> None:
    args = parse_args()
    project_dir = canonical.find_project_dir()
    canonical.load_classifier_definitions(project_dir)

    data_dir = (
        project_dir
        / "Code"
        / "paraphrasing"
        / "outputs"
        / "final_ah_one_per_source"
    )
    original = load_frame(data_dir / "train_original_seed42.csv")
    augmented = load_frame(data_dir / "train_augmented_AH_one_per_source_seed42.csv")
    validation = load_frame(data_dir / "validation_unchanged_seed42.csv")
    test = load_frame(data_dir / "test_untouched_seed42.csv")
    assert_controlled_design(original, augmented, validation, test)

    output_dir = (
        project_dir
        / "Code"
        / "BERT_models"
        / "experiments"
        / "augmentation"
        / "final_ah_one_per_source"
    )
    if args.smoke_test:
        output_dir = output_dir / "smoke_test"
    output_dir.mkdir(parents=True, exist_ok=True)

    device = canonical.get_device()
    if device.type != "cuda" and not args.allow_cpu:
        raise RuntimeError(
            f"CUDA is unavailable (selected device: {device}). "
            "Run on a GPU node or pass --allow-cpu only if intentional."
        )

    epochs = 1 if args.smoke_test else 30
    patience = 1 if args.smoke_test else 6
    base_config = canonical.with_tuning_settings(
        canonical.ROBERTA_LARGE_CONFIG,
        learning_rate=1e-5,
        num_epochs=epochs,
        patience=patience,
        scheduler_type="linear",
    )
    configs = {
        "original": replace(
            base_config,
            experiment_name="roberta_large_original_lr_1e_05",
        ),
        "augmented": replace(
            base_config,
            experiment_name="roberta_large_augmented_ah_lr_1e_05",
        ),
    }
    training_frames = {"original": original, "augmented": augmented}
    run_id = f"paired_seed{args.seed}"

    print(f"Device: {device}")
    print(f"Training seed: {args.seed}")
    print(f"Original / augmented rows: {len(original)} / {len(augmented)}")
    print(f"Validation / test rows: {len(validation)} / {len(test)}")
    print(f"Output directory: {output_dir}")

    results = {}
    for condition in ("original", "augmented"):
        config = configs[condition]
        result = load_completed_result(
            config,
            run_id,
            output_dir,
            args.rerun_completed,
        )
        if result is None:
            canonical.set_seed(args.seed)
            result = canonical.run_single_experiment(
                config,
                training_frames[condition],
                validation,
                test,
                run_id=run_id,
                output_dir=output_dir,
                loss_mode="binomial_nll",
                device=device,
            )
        results[condition] = result
        gc.collect()
        if device.type == "cuda":
            canonical.torch.cuda.empty_cache()

    write_comparison(results, output_dir, args.seed)
    manifest = {
        "seed": args.seed,
        "smoke_test": args.smoke_test,
        "conditions": {
            "original": str(data_dir / "train_original_seed42.csv"),
            "augmented": str(
                data_dir / "train_augmented_AH_one_per_source_seed42.csv"
            ),
        },
        "validation": str(data_dir / "validation_unchanged_seed42.csv"),
        "test": str(data_dir / "test_untouched_seed42.csv"),
        "output_dir": str(output_dir),
    }
    (output_dir / f"augmentation_comparison_manifest_seed{args.seed}.json").write_text(
        json.dumps(manifest, indent=2)
    )


if __name__ == "__main__":
    main()
