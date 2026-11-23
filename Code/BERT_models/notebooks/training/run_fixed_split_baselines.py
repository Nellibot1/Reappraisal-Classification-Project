"""Train BERT baselines across seeds on one frozen data split.

This is the fixed-split counterpart to the project's existing augmentation
runner.  ``split_seed`` controls the train/validation/test membership exactly
once.  ``training_seeds`` control initialization, dropout, and dataloader
shuffling without changing any row's split.

The classifier implementation is loaded from the canonical
``BERT_Soft_Label_LR_Epoch_Tuning.ipynb`` so generated checkpoints, metrics,
threshold tables, and row-level test predictions retain the existing schema.
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import os
import sys
from dataclasses import asdict, replace
from pathlib import Path

import pandas as pd




def discover_default_project_dir() -> Path:
    candidates = []
    configured = os.getenv("REAPPRAISAL_PROJECT_DIR")
    if configured:
        candidates.append(Path(configured).expanduser())
    candidates.extend((Path.cwd(), *Path.cwd().parents))
    script_path = Path(__file__).resolve()
    candidates.extend((script_path.parent, *script_path.parents))
    candidates.append(Path("/Users/janniella/Desktop/Reappraisal Classification"))
    for candidate in candidates:
        if (candidate / "data" / "annotate-lime.csv").exists():
            return candidate.resolve()
    return candidates[-1]


DEFAULT_PROJECT_DIR = discover_default_project_dir()
DEFAULT_TRAINING_SEEDS = (7, 13, 42)
MODEL_CHOICES = ("bert_base", "bert_large", "modernbert")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Train BERT-base, BERT-large, and ModernBERT with multiple "
            "training seeds while keeping one frozen data split."
        )
    )
    parser.add_argument(
        "--project-dir",
        type=Path,
        default=DEFAULT_PROJECT_DIR,
        help=f"Project root (default: {DEFAULT_PROJECT_DIR}).",
    )
    parser.add_argument(
        "--split-seed",
        type=int,
        default=42,
        help="Seed used only for the frozen train/validation/test split.",
    )
    parser.add_argument(
        "--training-seeds",
        type=int,
        nargs="+",
        default=list(DEFAULT_TRAINING_SEEDS),
        help="Seeds used only for initialization/dropout/dataloader order.",
    )
    parser.add_argument(
        "--models",
        nargs="+",
        choices=MODEL_CHOICES,
        default=list(MODEL_CHOICES),
        help="Model families to run.",
    )
    parser.add_argument(
        "--epochs",
        type=int,
        default=12,
        help="Maximum epochs, matching the original baseline runs by default.",
    )
    parser.add_argument(
        "--patience",
        type=int,
        default=3,
        help="Early-stopping patience, matching the original baselines.",
    )
    parser.add_argument(
        "--smoke-test",
        action="store_true",
        help="Run one epoch in a separate smoke-test output directory.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Validate and save the split/manifest without loading a model.",
    )
    parser.add_argument(
        "--rerun-completed",
        action="store_true",
        help="Retrain runs whose completed metrics JSON already exists.",
    )
    parser.add_argument(
        "--allow-cpu",
        action="store_true",
        help="Permit execution without CUDA; full CPU runs are not recommended.",
    )
    parser.add_argument(
        "--skip-validation-predictions",
        action="store_true",
        help=(
            "Do not export validation-row probabilities. Keep the default "
            "exports when validation-selected ensembling will be analyzed."
        ),
    )
    return parser.parse_args()


def load_canonical_module(project_dir: Path):
    training_dir = (
        project_dir / "Code" / "BERT_models" / "notebooks" / "training"
    )
    runner_path = training_dir / "run_roberta_tapt_comparison.py"
    if not runner_path.exists():
        raise FileNotFoundError(f"Missing canonical runner: {runner_path}")
    sys.path.insert(0, str(training_dir))
    try:
        import run_roberta_tapt_comparison as canonical
    finally:
        sys.path.pop(0)
    canonical.load_classifier_definitions(project_dir)
    return canonical


def assert_split_is_frozen(
    train: pd.DataFrame,
    validation: pd.DataFrame,
    test: pd.DataFrame,
) -> None:
    frames = {"train": train, "validation": validation, "test": test}
    for name, frame in frames.items():
        if "key" not in frame:
            raise ValueError(f"{name} split has no key column.")
        if frame["key"].astype(str).duplicated().any():
            raise ValueError(f"{name} split contains duplicate keys.")

    key_sets = {
        name: set(frame["key"].astype(str)) for name, frame in frames.items()
    }
    if key_sets["train"] & key_sets["validation"]:
        raise ValueError("Train and validation keys overlap.")
    if key_sets["train"] & key_sets["test"]:
        raise ValueError("Train and test keys overlap.")
    if key_sets["validation"] & key_sets["test"]:
        raise ValueError("Validation and test keys overlap.")


def split_fingerprint(assignments: pd.DataFrame) -> str:
    canonical_rows = assignments[["key", "split"]].copy()
    canonical_rows["key"] = canonical_rows["key"].astype(str)
    canonical_rows = canonical_rows.sort_values(["split", "key"])
    payload = canonical_rows.to_csv(index=False).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def save_split_artifacts(
    output_dir: Path,
    split_seed: int,
    train: pd.DataFrame,
    validation: pd.DataFrame,
    test: pd.DataFrame,
) -> tuple[Path, str]:
    rows = []
    for split_name, frame in (
        ("train", train),
        ("validation", validation),
        ("test", test),
    ):
        part = frame[["key", "SITUATION", "REAPPRAISAL"]].copy()
        part.insert(0, "split", split_name)
        rows.append(part)
    assignments = pd.concat(rows, ignore_index=True)
    fingerprint = split_fingerprint(assignments)
    path = output_dir / f"split_assignments_seed{split_seed}.csv"
    assignments.to_csv(path, index=False)
    return path, fingerprint


def build_configs(canonical, model_names, epochs: int, patience: int):
    # Match the completed baseline runs rather than introducing a new LR sweep.
    base_configs = {
        "bert_base": (canonical.BERT_BASE_CONFIG, 1e-5),
        "bert_large": (canonical.BERT_LARGE_CONFIG, 5e-6),
        "modernbert": (canonical.MODERNBERT_CONFIG, 1e-5),
    }
    configs = []
    for model_name in model_names:
        base, learning_rate = base_configs[model_name]
        configs.append(
            replace(
                base,
                learning_rate=learning_rate,
                num_epochs=epochs,
                patience=patience,
                scheduler_type="linear",
            )
        )
    return configs


def export_validation_predictions(
    canonical,
    config,
    result: dict,
    validation: pd.DataFrame,
    run_id: str,
    output_dir: Path,
    device,
    overwrite: bool = False,
) -> Path:
    """Run inference from the selected checkpoint and save validation rows.

    The canonical trainer already uses validation to tune each category's
    threshold, but historically only test rows were exported.  Saving these
    probabilities is necessary to choose an ensemble without looking at test.
    """

    prefix = canonical.result_prefix(config, run_id, output_dir)
    path = prefix.with_name(prefix.name + "_validation_predictions.csv")
    if path.exists() and not overwrite:
        print(f"Keeping existing validation predictions: {path.name}")
        return path

    checkpoint_path = Path(result["checkpoint_path"])
    if not checkpoint_path.exists():
        raise FileNotFoundError(
            f"Cannot export validation predictions; missing {checkpoint_path}"
        )

    tokenizer = canonical.AutoTokenizer.from_pretrained(
        config.model_name,
        local_files_only=config.local_files_only,
    )
    loader = canonical.DataLoader(
        canonical.ReappraisalDataset(validation, tokenizer, config.max_length),
        batch_size=config.batch_size,
        shuffle=False,
    )
    model = canonical.EncoderForReappraisalSoftLabels(config).to(device)
    try:
        state = canonical.torch.load(
            checkpoint_path,
            map_location=device,
            weights_only=True,
        )
    except TypeError:
        state = canonical.torch.load(checkpoint_path, map_location=device)
    if isinstance(state, dict) and "model_state_dict" in state:
        state = state["model_state_dict"]
    model.load_state_dict(state)
    probabilities, true_scores = canonical.get_predictions(model, loader, device)
    truth_by_scheme = {
        scheme_name: canonical.binary_target_matrix(validation, scheme_name)
        for scheme_name in canonical.BINARY_TARGET_SCHEMES
    }

    prediction_frame = validation[["key", "SITUATION", "REAPPRAISAL"]].copy()
    for label_index, label in enumerate(canonical.LABEL_COLS):
        prediction_frame[f"{label}_true_score"] = true_scores[:, label_index]
        prediction_frame[f"{label}_score"] = probabilities[:, label_index]
        for scheme_name in canonical.BINARY_TARGET_SCHEMES:
            thresholds = result["binary_scheme_metrics"][scheme_name]["thresholds"]
            prediction_frame[f"{label}_{scheme_name}_true_binary"] = truth_by_scheme[
                scheme_name
            ][
                :, label_index
            ]
            prediction_frame[f"{label}_{scheme_name}_pred_binary"] = (
                probabilities[:, label_index] >= float(thresholds[label])
            ).astype(int)
    prediction_frame.to_csv(path, index=False)
    print(f"Validation predictions: {path}")

    del model, loader, tokenizer
    gc.collect()
    if device.type == "cuda":
        canonical.torch.cuda.empty_cache()
    return path


def main() -> None:
    args = parse_args()
    project_dir = args.project_dir.expanduser().resolve()
    if not (project_dir / "data" / "annotate-lime.csv").exists():
        raise FileNotFoundError(
            f"{project_dir} is not the expected project root: "
            "data/annotate-lime.csv is missing."
        )

    canonical = load_canonical_module(project_dir)
    split_seed = int(args.split_seed)
    training_seeds = list(dict.fromkeys(int(seed) for seed in args.training_seeds))
    if not training_seeds:
        raise ValueError("At least one training seed is required.")

    # The split is created exactly once and is never recomputed inside the
    # training-seed loop.
    train, validation, test = canonical.make_random_split(
        canonical.dataset,
        seed=split_seed,
        split_scheme="majority",
    )
    assert_split_is_frozen(train, validation, test)

    output_dir = (
        project_dir
        / "Code"
        / "BERT_models"
        / "experiments"
        / "fixed_split_baselines"
        / f"split_seed{split_seed}"
    )
    if args.smoke_test:
        output_dir = output_dir / "smoke_test"
    output_dir.mkdir(parents=True, exist_ok=True)

    assignments_path, fingerprint = save_split_artifacts(
        output_dir, split_seed, train, validation, test
    )
    epochs = 1 if args.smoke_test else args.epochs
    patience = 1 if args.smoke_test else args.patience
    configs = build_configs(canonical, args.models, epochs, patience)

    manifest = {
        "design": "fixed split, varied training seed",
        "split_seed": split_seed,
        "training_seeds": training_seeds,
        "split_scheme": "majority",
        "split_sizes": {
            "train": len(train),
            "validation": len(validation),
            "test": len(test),
        },
        "split_assignments": str(assignments_path),
        "split_fingerprint_sha256": fingerprint,
        "models": [asdict(config) for config in configs],
        "smoke_test": bool(args.smoke_test),
        "output_dir": str(output_dir),
    }
    manifest_path = output_dir / "fixed_split_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2))

    print(f"Project directory: {project_dir}")
    print(f"Output directory: {output_dir}")
    print(f"Split seed: {split_seed}")
    print(f"Training seeds: {training_seeds}")
    print(
        "Frozen split sizes: "
        f"train={len(train)}, validation={len(validation)}, test={len(test)}"
    )
    print(f"Split fingerprint: {fingerprint}")
    print(f"Manifest: {manifest_path}")

    if args.dry_run:
        print("Dry run complete; no models were loaded or trained.")
        return

    device = canonical.get_device()
    if device.type != "cuda" and not args.allow_cpu:
        raise RuntimeError(
            f"CUDA is unavailable (selected device: {device}). Run on a GPU "
            "node, or pass --allow-cpu only if the slow run is intentional."
        )
    print(f"Training device: {device}")

    results = []
    for training_seed in training_seeds:
        run_id = f"fixedsplit{split_seed}_trainseed{training_seed}"
        for config in configs:
            existing = None
            if not args.rerun_completed:
                existing = canonical.load_existing_result(
                    config, run_id, output_dir
                )
            if existing is not None:
                print(f"Skipping completed run: {config.experiment_name} | {run_id}")
                result = existing
            else:
                # Reset all stochastic training state without touching the split.
                canonical.set_seed(training_seed)
                result = canonical.run_single_experiment(
                    config,
                    train,
                    validation,
                    test,
                    run_id=run_id,
                    output_dir=output_dir,
                    loss_mode="binomial_nll",
                    device=device,
                )
                result["split_seed"] = split_seed
                result["training_seed"] = training_seed
                result["split_fingerprint_sha256"] = fingerprint

            results.append(result)

            if not args.skip_validation_predictions:
                export_validation_predictions(
                    canonical,
                    config,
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

    summary_name = f"fixed_split{split_seed}_training_seeds"
    summary = canonical.summarize_runs(
        results,
        output_dir=output_dir,
        name=summary_name,
    )
    summary["split_seed"] = split_seed
    seed_by_run_id = {
        f"fixedsplit{split_seed}_trainseed{seed}": seed
        for seed in training_seeds
    }
    summary["training_seed"] = summary["run_id"].map(seed_by_run_id)
    summary_path = output_dir / f"{summary_name}.csv"
    summary.to_csv(summary_path, index=False)

    print("\nCompleted fixed-split runs:")
    display_columns = [
        "experiment_name",
        "training_seed",
        "best_epoch",
        "best_val_loss",
        "macro_mae",
        "mean_pearson",
        "majority_tuned_macro_f1",
    ]
    print(summary[display_columns].to_string(index=False))
    print(f"\nSummary: {summary_path}")


if __name__ == "__main__":
    main()
