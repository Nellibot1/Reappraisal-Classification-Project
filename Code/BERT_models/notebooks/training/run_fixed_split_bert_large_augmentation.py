"""Run a paired BERT-large original-vs-A/H-augmented comparison.

The original BERT-large seed-7/13 runs already exist in
``experiments/fixed_split_baselines/split_seed42``. This runner trains only the
matching augmented condition while keeping validation/test rows, model
hyperparameters, and training seeds identical. It then writes a paired summary.
"""

from __future__ import annotations

import argparse
import gc
import json
import sys
from dataclasses import replace
from pathlib import Path

import pandas as pd


TRAINING_DIR = Path(__file__).resolve().parent
if str(TRAINING_DIR) not in sys.path:
    sys.path.insert(0, str(TRAINING_DIR))

import run_fixed_split_baselines as fixed


EXPECTED_SPLIT_FINGERPRINT = (
    "0bf71b949f7b9aaa96b3d083bc2e9da84b35e13c669ffd9b714b2bb65ecace42"
)
REQUIRED_TEXT_COLUMNS = {"key", "SITUATION", "REAPPRAISAL"}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Train BERT-large on the controlled A/H-augmented training set "
            "and compare it with completed fixed-split original-data runs."
        )
    )
    parser.add_argument(
        "--project-dir",
        type=Path,
        default=fixed.DEFAULT_PROJECT_DIR,
        help=f"Project root (default: {fixed.DEFAULT_PROJECT_DIR}).",
    )
    parser.add_argument(
        "--split-seed",
        type=int,
        default=42,
        help="Frozen split seed. The controlled export currently requires 42.",
    )
    parser.add_argument(
        "--training-seeds",
        type=int,
        nargs="+",
        default=[7, 13],
        help="Training seeds to pair with the completed original-data runs.",
    )
    parser.add_argument(
        "--epochs",
        type=int,
        default=12,
        help="Maximum epochs, matching the fixed-split BERT-large baselines.",
    )
    parser.add_argument(
        "--patience",
        type=int,
        default=3,
        help="Early-stopping patience, matching the fixed-split baselines.",
    )
    parser.add_argument(
        "--smoke-test",
        action="store_true",
        help="Run one augmented epoch in a separate smoke-test directory.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Validate paired datasets and artifacts without loading a model.",
    )
    parser.add_argument(
        "--rerun-completed",
        action="store_true",
        help="Retrain an augmented run whose metrics JSON already exists.",
    )
    parser.add_argument(
        "--allow-cpu",
        action="store_true",
        help="Permit execution without CUDA; full CPU runs are not recommended.",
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


def canonicalize_identifiers(frame: pd.DataFrame) -> pd.DataFrame:
    result = frame.copy()
    for column in ("key", "source_key", "request_id"):
        if column in result:
            result[column] = result[column].astype("string").fillna("")
    return result


def assert_controlled_design(
    canonical,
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

    if (len(original), len(augmented), len(validation), len(test)) != (424, 447, 91, 91):
        raise ValueError(
            "Unexpected controlled dataset sizes: "
            f"original={len(original)}, augmented={len(augmented)}, "
            f"validation={len(validation)}, test={len(test)}."
        )
    if "is_augmented" not in augmented:
        raise ValueError("Augmented training data has no is_augmented column.")

    augmented_mask = augmented["is_augmented"].astype(str).str.lower().eq("true")
    if int(augmented_mask.sum()) != 23:
        raise ValueError(
            f"Expected 23 synthetic A/H rows; found {int(augmented_mask.sum())}."
        )

    shared_columns = list(original.columns)
    expected = canonicalize_identifiers(original.reset_index(drop=True)[shared_columns])
    actual = canonicalize_identifiers(
        augmented.loc[~augmented_mask].reset_index(drop=True)[shared_columns]
    )
    if not actual.equals(expected):
        raise ValueError(
            "The original portion of the augmented dataset differs from the "
            "controlled original training dataset."
        )

    fixed.assert_split_is_frozen(original, validation, test)
    train_keys = set(original["key"].astype(str))
    synthetic_sources = set(
        augmented.loc[augmented_mask, "source_key"].dropna().astype(str)
    )
    if not synthetic_sources.issubset(train_keys):
        raise ValueError("At least one synthetic source is outside the training split.")


def split_assignments(
    original: pd.DataFrame,
    validation: pd.DataFrame,
    test: pd.DataFrame,
) -> pd.DataFrame:
    rows = []
    for name, frame in (
        ("train", original),
        ("validation", validation),
        ("test", test),
    ):
        part = frame[["key", "SITUATION", "REAPPRAISAL"]].copy()
        part.insert(0, "split", name)
        rows.append(part)
    return pd.concat(rows, ignore_index=True)


def extract_summary(result: dict, condition: str, seed: int) -> dict:
    majority = result["binary_scheme_metrics"]["majority"]
    report = majority["tuned_classification_report"]
    class_f1 = {}
    for line in report.splitlines():
        pieces = line.split()
        if pieces and pieces[0] in result["binary_scheme_metrics"]["majority"][
            "thresholds"
        ]:
            class_f1[pieces[0]] = float(pieces[3])

    row = {
        "condition": condition,
        "training_seed": seed,
        "best_epoch": result["best_epoch"],
        "best_val_loss": result["best_val_loss"],
        "macro_mae": result["soft_summary"]["macro_mae"],
        "macro_rmse": result["soft_summary"]["macro_rmse"],
        "mean_pearson": result["soft_summary"]["mean_pearson"],
        "majority_macro_f1": majority["tuned_binary_metrics"]["macro_f1"],
        "majority_micro_f1": majority["tuned_binary_metrics"]["micro_f1"],
    }
    for label, value in class_f1.items():
        row[f"{label}_f1"] = value
    return row


def write_paired_comparison(
    project_dir: Path,
    augmented_results: dict[int, dict],
    output_dir: Path,
    split_seed: int,
) -> Path:
    original_dir = (
        project_dir
        / "Code"
        / "BERT_models"
        / "experiments"
        / "fixed_split_baselines"
        / f"split_seed{split_seed}"
    )
    rows = []
    for seed, augmented_result in sorted(augmented_results.items()):
        original_path = (
            original_dir
            / f"bert_large_uncased_fixedsplit{split_seed}_trainseed{seed}_metrics.json"
        )
        if not original_path.exists():
            raise FileNotFoundError(
                f"Missing paired original-data result for seed {seed}: {original_path}"
            )
        original_result = json.loads(original_path.read_text())
        original_row = extract_summary(original_result, "original", seed)
        augmented_row = extract_summary(augmented_result, "augmented_AH", seed)
        rows.extend([original_row, augmented_row])

        delta = {"condition": "augmented_minus_original", "training_seed": seed}
        for key in original_row:
            if key in {"condition", "training_seed"}:
                continue
            left = original_row.get(key)
            right = augmented_row.get(key)
            if isinstance(left, (int, float)) and isinstance(right, (int, float)):
                delta[key] = right - left
        rows.append(delta)

    comparison = pd.DataFrame(rows)
    path = output_dir / "bert_large_fixed_split_augmentation_paired_comparison.csv"
    comparison.to_csv(path, index=False)
    print("\nPaired original-versus-augmented comparison:")
    print(comparison.to_string(index=False))
    print(f"\nComparison table: {path}")
    return path


def main() -> None:
    args = parse_args()
    project_dir = args.project_dir.expanduser().resolve()
    if args.split_seed != 42:
        raise ValueError(
            "The controlled augmentation export is tied to split seed 42. "
            "Generate a new leakage-safe export before using another split seed."
        )

    canonical = fixed.load_canonical_module(project_dir)
    training_seeds = list(dict.fromkeys(int(seed) for seed in args.training_seeds))
    if not training_seeds:
        raise ValueError("At least one training seed is required.")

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
    assert_controlled_design(canonical, original, augmented, validation, test)

    assignments = split_assignments(original, validation, test)
    fingerprint = fixed.split_fingerprint(assignments)
    if fingerprint != EXPECTED_SPLIT_FINGERPRINT:
        raise ValueError(
            "Controlled augmentation split does not match the fixed baseline: "
            f"expected {EXPECTED_SPLIT_FINGERPRINT}, got {fingerprint}."
        )

    epochs = 1 if args.smoke_test else args.epochs
    patience = 1 if args.smoke_test else args.patience
    original_config = fixed.build_configs(
        canonical, ["bert_large"], epochs, patience
    )[0]
    augmented_config = replace(
        original_config,
        experiment_name="bert_large_uncased_augmented_ah",
    )

    output_dir = (
        project_dir
        / "Code"
        / "BERT_models"
        / "experiments"
        / "fixed_split_augmentation"
        / "split_seed42"
    )
    if args.smoke_test:
        output_dir = output_dir / "smoke_test"
    output_dir.mkdir(parents=True, exist_ok=True)

    manifest = {
        "design": "paired fixed-split BERT-large augmentation",
        "split_seed": 42,
        "training_seeds": training_seeds,
        "split_fingerprint_sha256": fingerprint,
        "original_train_rows": len(original),
        "augmented_train_rows": len(augmented),
        "synthetic_rows": 23,
        "validation_rows": len(validation),
        "test_rows": len(test),
        "original_training_data": str(data_dir / "train_original_seed42.csv"),
        "augmented_training_data": str(
            data_dir / "train_augmented_AH_one_per_source_seed42.csv"
        ),
        "validation_data": str(data_dir / "validation_unchanged_seed42.csv"),
        "test_data": str(data_dir / "test_untouched_seed42.csv"),
        "config": augmented_config.__dict__,
        "output_dir": str(output_dir),
        "smoke_test": bool(args.smoke_test),
    }
    manifest_path = output_dir / "bert_large_augmentation_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2))

    print(f"Project directory: {project_dir}")
    print(f"Output directory: {output_dir}")
    print(f"Training seeds: {training_seeds}")
    print(f"Original / augmented rows: {len(original)} / {len(augmented)}")
    print(f"Validation / test rows: {len(validation)} / {len(test)}")
    print(f"Split fingerprint: {fingerprint}")
    print(f"Model config: {augmented_config}")
    print(f"Manifest: {manifest_path}")

    if args.dry_run:
        print("Dry run complete; no models were loaded or trained.")
        return

    device = canonical.get_device()
    if device.type != "cuda" and not args.allow_cpu:
        raise RuntimeError(
            f"CUDA is unavailable (selected device: {device}). Run on a GPU "
            "node, or pass --allow-cpu only if intentional."
        )
    print(f"Training device: {device}")

    results = {}
    for seed in training_seeds:
        run_id = f"fixedsplit42_trainseed{seed}"
        result = None
        if not args.rerun_completed:
            result = canonical.load_existing_result(
                augmented_config, run_id, output_dir
            )
        if result is not None:
            print(
                f"Skipping completed run: {augmented_config.experiment_name} | "
                f"{run_id}"
            )
        else:
            canonical.set_seed(seed)
            result = canonical.run_single_experiment(
                augmented_config,
                augmented,
                validation,
                test,
                run_id=run_id,
                output_dir=output_dir,
                loss_mode="binomial_nll",
                device=device,
            )
        results[seed] = result

        fixed.export_validation_predictions(
            canonical,
            augmented_config,
            result,
            validation,
            run_id,
            output_dir,
            device,
            overwrite=args.rerun_completed,
        )
        gc.collect()
        if device.type == "cuda":
            canonical.torch.cuda.empty_cache()

    canonical.summarize_runs(
        list(results.values()),
        output_dir=output_dir,
        name="bert_large_fixed_split_augmented_training_seeds",
    )
    if not args.smoke_test:
        write_paired_comparison(
            project_dir,
            results,
            output_dir,
            split_seed=42,
        )


if __name__ == "__main__":
    main()
