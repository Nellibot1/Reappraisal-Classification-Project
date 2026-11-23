"""Run long RoBERTa-large soft-label experiments without early stopping.

This runner deliberately reuses the canonical definitions in
``BERT_Soft_Label_LR_Epoch_Tuning.ipynb`` on the server.  It therefore keeps
the established dataset construction, majority-stratified split, RoBERTa
architecture, binomial-NLL loss, optimizer, and metric implementations.

The test split is never evaluated here.  This program is for inspecting train
and validation trajectories; final test evaluation should happen only after a
checkpoint and decision thresholds have been selected on validation data.
"""

from __future__ import annotations

import argparse
import json
import math
import random
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import f1_score
from torch.utils.data import DataLoader

import run_roberta_tapt_comparison as canonical


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 13])
    parser.add_argument(
        "--scheduler",
        choices=("linear", "constant_with_warmup", "cosine"),
        default="linear",
    )
    parser.add_argument("--learning-rate", type=float, default=1e-5)
    parser.add_argument(
        "--warmup-epochs",
        type=float,
        help=(
            "Optional fixed warmup duration. When omitted, reuse the canonical "
            "10%%-of-total-steps rule. For a 100-epoch constant-LR extension, "
            "use 3 to match the warmup duration of the original 30-epoch run."
        ),
    )
    parser.add_argument(
        "--output-name",
        help="Optional output folder name under experiments/grokking.",
    )
    parser.add_argument(
        "--resume",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Resume matching last checkpoints (default: enabled).",
    )
    parser.add_argument(
        "--allow-cpu",
        action="store_true",
        help="Allow a CPU run. Full runs should use CUDA.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Validate the canonical pipeline, split, and configuration without loading a model.",
    )
    return parser.parse_args()


def atomic_torch_save(payload: dict, path: Path) -> None:
    temporary_path = path.with_suffix(path.suffix + ".tmp")
    torch.save(payload, temporary_path)
    temporary_path.replace(path)


def load_checkpoint(path: Path, device: torch.device) -> dict:
    try:
        return torch.load(path, map_location=device, weights_only=False)
    except TypeError:
        return torch.load(path, map_location=device)


def json_ready(value):
    if isinstance(value, dict):
        return {key: json_ready(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_ready(item) for item in value]
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return None if not np.isfinite(value) else float(value)
    if isinstance(value, Path):
        return str(value)
    return value


def prediction_metrics(frame: pd.DataFrame, probabilities: np.ndarray, labels: np.ndarray) -> dict:
    soft_metrics = canonical.soft_label_metrics(labels, probabilities)
    soft_summary = canonical.macro_soft_summary(soft_metrics)
    majority_targets = canonical.binary_target_matrix(frame, "majority")
    fixed_predictions = (probabilities >= 0.5).astype(int)
    fixed_macro_f1 = f1_score(
        majority_targets,
        fixed_predictions,
        average="macro",
        zero_division=0,
    )

    tuned_thresholds, _ = canonical.tune_thresholds(majority_targets, probabilities)
    threshold_array = np.array(
        [tuned_thresholds[label] for label in canonical.LABEL_COLS],
        dtype=float,
    )
    tuned_predictions = (probabilities >= threshold_array).astype(int)
    tuned_macro_f1 = f1_score(
        majority_targets,
        tuned_predictions,
        average="macro",
        zero_division=0,
    )
    return {
        **soft_summary,
        "majority_macro_f1_0_5": float(fixed_macro_f1),
        "majority_macro_f1_val_tuned": float(tuned_macro_f1),
    }


def build_scheduler(
    optimizer,
    *,
    steps_per_epoch: int,
    epochs: int,
    scheduler_type: str,
    warmup_epochs: float | None,
):
    total_steps = steps_per_epoch * epochs
    if warmup_epochs is None:
        return canonical.build_scheduler(optimizer, total_steps, scheduler_type)

    warmup_steps = int(round(warmup_epochs * steps_per_epoch))
    if warmup_steps < 0 or warmup_steps >= total_steps:
        raise ValueError("--warmup-epochs must be non-negative and shorter than --epochs.")
    if scheduler_type == "linear":
        return canonical.get_linear_schedule_with_warmup(
            optimizer,
            num_warmup_steps=warmup_steps,
            num_training_steps=total_steps,
        )
    if scheduler_type == "cosine":
        return canonical.get_cosine_schedule_with_warmup(
            optimizer,
            num_warmup_steps=warmup_steps,
            num_training_steps=total_steps,
        )
    if scheduler_type == "constant_with_warmup":
        return canonical.get_constant_schedule_with_warmup(
            optimizer,
            num_warmup_steps=warmup_steps,
        )
    raise ValueError(f"Unknown scheduler: {scheduler_type}")


def restore_rng_state(checkpoint: dict, loader_generator: torch.Generator) -> None:
    if "python_rng_state" in checkpoint:
        random.setstate(checkpoint["python_rng_state"])
    if "numpy_rng_state" in checkpoint:
        np.random.set_state(checkpoint["numpy_rng_state"])
    if "torch_rng_state" in checkpoint:
        torch.set_rng_state(checkpoint["torch_rng_state"])
    if torch.cuda.is_available() and checkpoint.get("cuda_rng_state_all") is not None:
        torch.cuda.set_rng_state_all(checkpoint["cuda_rng_state_all"])
    if "loader_generator_state" in checkpoint:
        loader_generator.set_state(checkpoint["loader_generator_state"])


def checkpoint_payload(
    *,
    epoch: int,
    model,
    optimizer,
    scheduler,
    history: list[dict],
    best_val_loss: float,
    best_epoch: int | None,
    run_config: dict,
    loader_generator: torch.Generator,
) -> dict:
    return {
        "epoch": epoch,
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "scheduler_state_dict": scheduler.state_dict(),
        "history": history,
        "best_val_loss": best_val_loss,
        "best_epoch": best_epoch,
        "config": run_config,
        "python_rng_state": random.getstate(),
        "numpy_rng_state": np.random.get_state(),
        "torch_rng_state": torch.get_rng_state(),
        "cuda_rng_state_all": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
        "loader_generator_state": loader_generator.get_state(),
    }


def run_seed(
    *,
    seed: int,
    epochs: int,
    scheduler_type: str,
    learning_rate: float,
    warmup_epochs: float | None,
    output_dir: Path,
    resume: bool,
    device: torch.device,
) -> pd.DataFrame:
    canonical.set_seed(seed)
    train_df, val_df, _ = canonical.make_random_split(
        canonical.dataset,
        seed=seed,
        split_scheme="majority",
    )
    config = canonical.with_tuning_settings(
        canonical.ROBERTA_LARGE_CONFIG,
        learning_rate=learning_rate,
        num_epochs=epochs,
        patience=epochs + 1,
        scheduler_type=scheduler_type,
    )
    run_config = {
        **asdict(config),
        "seed": seed,
        "loss_mode": "binomial_nll",
        "split_scheme": "majority",
        "early_stopping": False,
        "warmup_epochs": warmup_epochs,
    }

    seed_dir = output_dir / f"seed_{seed}"
    seed_dir.mkdir(parents=True, exist_ok=True)
    (seed_dir / "config.json").write_text(
        json.dumps(json_ready(run_config), indent=2) + "\n"
    )

    tokenizer = canonical.AutoTokenizer.from_pretrained(
        config.model_name,
        local_files_only=config.local_files_only,
    )
    loader_generator = torch.Generator().manual_seed(seed)
    train_loader = DataLoader(
        canonical.ReappraisalDataset(train_df, tokenizer, config.max_length),
        batch_size=config.batch_size,
        shuffle=True,
        generator=loader_generator,
    )
    train_eval_loader = DataLoader(
        canonical.ReappraisalDataset(train_df, tokenizer, config.max_length),
        batch_size=config.batch_size,
        shuffle=False,
    )
    val_loader = DataLoader(
        canonical.ReappraisalDataset(val_df, tokenizer, config.max_length),
        batch_size=config.batch_size,
        shuffle=False,
    )

    model = canonical.EncoderForReappraisalSoftLabels(config).to(device)
    optimizer = canonical.build_optimizer(model, learning_rate, config.weight_decay)
    scheduler = build_scheduler(
        optimizer,
        steps_per_epoch=len(train_loader),
        epochs=epochs,
        scheduler_type=scheduler_type,
        warmup_epochs=warmup_epochs,
    )

    last_checkpoint_path = seed_dir / "last_checkpoint.pt"
    best_model_path = seed_dir / "best_model.pt"
    history: list[dict] = []
    best_val_loss = math.inf
    best_epoch = None
    start_epoch = 1

    if resume and last_checkpoint_path.exists():
        checkpoint = load_checkpoint(last_checkpoint_path, device)
        if checkpoint.get("config") != run_config:
            raise RuntimeError(
                f"Checkpoint configuration mismatch in {seed_dir}. "
                "Choose a new --output-name or use --no-resume."
            )
        model.load_state_dict(checkpoint["model_state_dict"])
        optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        scheduler.load_state_dict(checkpoint["scheduler_state_dict"])
        history = checkpoint.get("history", [])
        best_val_loss = float(checkpoint.get("best_val_loss", math.inf))
        best_epoch = checkpoint.get("best_epoch")
        start_epoch = int(checkpoint["epoch"]) + 1
        restore_rng_state(checkpoint, loader_generator)
        print(f"Resuming seed {seed} at epoch {start_epoch}.", flush=True)

    for epoch in range(start_epoch, epochs + 1):
        train_loss = canonical.train_one_epoch(
            model,
            train_loader,
            optimizer,
            scheduler,
            device,
            "binomial_nll",
        )
        val_loss = canonical.evaluate_loss(model, val_loader, device, "binomial_nll")
        train_probabilities, train_labels = canonical.get_predictions(
            model, train_eval_loader, device
        )
        val_probabilities, val_labels = canonical.get_predictions(model, val_loader, device)
        train_metrics = prediction_metrics(train_df, train_probabilities, train_labels)
        val_metrics = prediction_metrics(val_df, val_probabilities, val_labels)

        row = {
            "seed": seed,
            "epoch": epoch,
            "learning_rate": float(optimizer.param_groups[0]["lr"]),
            "train_loss": float(train_loss),
            "val_loss": float(val_loss),
            **{f"train_{key}": value for key, value in train_metrics.items()},
            **{f"val_{key}": value for key, value in val_metrics.items()},
        }
        history.append(row)
        pd.DataFrame(history).to_csv(seed_dir / "training_history.csv", index=False)

        if val_loss < best_val_loss - 1e-4:
            best_val_loss = float(val_loss)
            best_epoch = epoch
            atomic_torch_save(
                {
                    "epoch": epoch,
                    "val_loss": best_val_loss,
                    "model_state_dict": model.state_dict(),
                    "config": run_config,
                },
                best_model_path,
            )

        atomic_torch_save(
            checkpoint_payload(
                epoch=epoch,
                model=model,
                optimizer=optimizer,
                scheduler=scheduler,
                history=history,
                best_val_loss=best_val_loss,
                best_epoch=best_epoch,
                run_config=run_config,
                loader_generator=loader_generator,
            ),
            last_checkpoint_path,
        )
        print(json.dumps(json_ready(row), sort_keys=True), flush=True)

    summary = {
        "seed": seed,
        "epochs_completed": len(history),
        "best_epoch": best_epoch,
        "best_val_loss": best_val_loss,
        "final_val_loss": history[-1]["val_loss"],
        "final_minus_best_val_loss": history[-1]["val_loss"] - best_val_loss,
        "config": run_config,
    }
    (seed_dir / "summary.json").write_text(
        json.dumps(json_ready(summary), indent=2) + "\n"
    )
    tokenizer.save_pretrained(seed_dir / "tokenizer")
    return pd.DataFrame(history)


def summarize_runs(history: pd.DataFrame, epochs: int) -> pd.DataFrame:
    rows = []
    for seed, group in history.groupby("seed"):
        ordered = group.sort_values("epoch").reset_index(drop=True)
        best_idx = ordered["val_loss"].idxmin()
        early_cutoff = max(1, int(math.ceil(epochs * 0.25)))
        early = ordered[ordered["epoch"] <= early_cutoff]
        rows.append(
            {
                "seed": int(seed),
                "best_epoch": int(ordered.loc[best_idx, "epoch"]),
                "best_val_loss": float(ordered.loc[best_idx, "val_loss"]),
                "final_val_loss": float(ordered.iloc[-1]["val_loss"]),
                "final_minus_best_val_loss": float(
                    ordered.iloc[-1]["val_loss"] - ordered.loc[best_idx, "val_loss"]
                ),
                "best_val_majority_macro_f1_val_tuned": float(
                    ordered["val_majority_macro_f1_val_tuned"].max()
                ),
                "late_val_f1_gain_vs_first_quarter": float(
                    ordered["val_majority_macro_f1_val_tuned"].max()
                    - early["val_majority_macro_f1_val_tuned"].max()
                ),
                "best_loss_in_final_quarter": bool(
                    ordered.loc[best_idx, "epoch"] >= math.ceil(epochs * 0.75)
                ),
            }
        )
    return pd.DataFrame(rows)


def main() -> None:
    args = parse_args()
    if args.epochs < 1:
        raise ValueError("--epochs must be at least 1.")
    project_dir = canonical.find_project_dir()
    canonical.load_classifier_definitions(project_dir)
    device = canonical.get_device()
    if device.type != "cuda" and not args.allow_cpu:
        raise RuntimeError(
            f"CUDA is unavailable (selected device: {device}). "
            "Use a GPU or pass --allow-cpu only for a smoke test."
        )

    output_name = args.output_name or (
        f"roberta_large_{args.scheduler}_{args.epochs}epochs_lr_{args.learning_rate:.0e}"
    )
    output_dir = (
        project_dir
        / "Code"
        / "BERT_models"
        / "experiments"
        / "grokking"
        / output_name
    )
    output_dir.mkdir(parents=True, exist_ok=True)
    print(f"Device: {device}")
    print(f"Output directory: {output_dir}")
    print(f"Seeds: {args.seeds}")

    if args.dry_run:
        dry_seed = args.seeds[0]
        dry_train, dry_validation, dry_test = canonical.make_random_split(
            canonical.dataset,
            seed=dry_seed,
            split_scheme="majority",
        )
        dry_config = canonical.with_tuning_settings(
            canonical.ROBERTA_LARGE_CONFIG,
            learning_rate=args.learning_rate,
            num_epochs=args.epochs,
            patience=args.epochs + 1,
            scheduler_type=args.scheduler,
        )
        print("Dry-run configuration:")
        print(json.dumps(json_ready({**asdict(dry_config), "early_stopping": False}), indent=2))
        print(
            f"Split sizes for seed {dry_seed}: "
            f"train={len(dry_train)}, validation={len(dry_validation)}, test={len(dry_test)}"
        )
        print("Dry run complete; no model was loaded and no training was performed.")
        return

    histories = []
    for seed in args.seeds:
        histories.append(
            run_seed(
                seed=seed,
                epochs=args.epochs,
                scheduler_type=args.scheduler,
                learning_rate=args.learning_rate,
                warmup_epochs=args.warmup_epochs,
                output_dir=output_dir,
                resume=args.resume,
                device=device,
            )
        )
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    combined_history = pd.concat(histories, ignore_index=True)
    combined_history.to_csv(output_dir / "training_history_all_seeds.csv", index=False)
    summary = summarize_runs(combined_history, args.epochs)
    summary.to_csv(output_dir / "long_run_summary.csv", index=False)
    print("\nLong-run summary:")
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
