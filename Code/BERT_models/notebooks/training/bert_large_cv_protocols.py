"""Leakage-safe cross-validation protocols for BERT-large reappraisal models.

This module powers two notebook entry points:

* five-fold multilabel-stratified cross-validation with an inner validation
  split; and
* leave-one-situation-out (LOSO) evaluation with an inner validation split.

The actual classifier, training loop, early stopping, threshold tuning, and
artifact schema are loaded from the project's canonical BERT experiment code.
This keeps the new protocols directly comparable with completed experiments.
"""

from __future__ import annotations

import gc
import hashlib
import json
import os
import sys
from dataclasses import asdict, dataclass, replace
from itertools import combinations
from pathlib import Path
from typing import Iterable, Sequence

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score


LABELS = ("GM", "PR", "A", "EJ", "N", "UC", "V", "H")
CONDITIONS = ("original", "augmented_ah")


@dataclass(frozen=True)
class ProtocolSettings:
    protocol: str
    fold_seed: int = 42
    training_seeds: tuple[int, ...] = (7, 13)
    n_splits: int = 5
    inner_validation_fraction: float = 0.1875
    epochs: int = 12
    patience: int = 3
    smoke_test: bool = False
    allow_cpu: bool = False
    rerun_completed: bool = False
    max_folds: int | None = None

    def validate(self) -> None:
        if self.protocol not in {"multilabel_5fold", "loso_situation"}:
            raise ValueError(f"Unsupported protocol: {self.protocol}")
        if self.protocol == "multilabel_5fold" and self.n_splits < 2:
            raise ValueError("n_splits must be at least 2.")
        if not 0 < self.inner_validation_fraction < 0.5:
            raise ValueError("inner_validation_fraction must be between 0 and 0.5.")
        if not self.training_seeds:
            raise ValueError("At least one training seed is required.")
        if self.max_folds is not None and self.max_folds < 1:
            raise ValueError("max_folds must be positive when provided.")


@dataclass
class FoldSpec:
    fold: int
    outer_name: str
    train: pd.DataFrame
    validation: pd.DataFrame
    test: pd.DataFrame


def discover_project_dir() -> Path:
    """Locate the existing Reappraisal Classification project."""

    candidates: list[Path] = []
    configured = os.getenv("REAPPRAISAL_PROJECT_DIR")
    if configured:
        candidates.append(Path(configured).expanduser())
    candidates.extend((Path.cwd(), *Path.cwd().parents))
    module_path = Path(__file__).resolve()
    candidates.extend((module_path.parent, *module_path.parents))
    candidates.extend(
        [
            Path("/Users/janniella/Desktop/Reappraisal Classification"),
            Path("/data/nfs/projects/reappraisal_class"),
        ]
    )
    for candidate in candidates:
        if (candidate / "data" / "annotate-lime.csv").exists():
            return candidate.resolve()
    raise FileNotFoundError(
        "Could not find the project root containing data/annotate-lime.csv. "
        "Set REAPPRAISAL_PROJECT_DIR explicitly."
    )


def load_training_runtime(project_dir: Path):
    """Load the canonical trainer and fixed-split helper from the project."""

    training_dir = project_dir / "Code" / "BERT_models" / "notebooks" / "training"
    helper_path = training_dir / "run_fixed_split_baselines.py"
    if not helper_path.exists():
        raise FileNotFoundError(f"Missing canonical helper: {helper_path}")
    sys.path.insert(0, str(training_dir))
    previous_cwd = Path.cwd()
    try:
        import run_fixed_split_baselines as fixed
        # The canonical notebook deliberately discovers its project from the
        # working directory.  Make that discovery deterministic even when the
        # analysis notebook is launched from another workspace.
        os.chdir(project_dir)
        canonical = fixed.load_canonical_module(project_dir)
    finally:
        os.chdir(previous_cwd)
        sys.path.pop(0)
    return fixed, canonical


def majority_targets(frame: pd.DataFrame) -> np.ndarray:
    """Return exact strict-majority labels from positive and valid vote counts."""

    columns = []
    for label in LABELS:
        positive = pd.to_numeric(frame[f"{label}_positive_votes"], errors="coerce")
        total = pd.to_numeric(frame[f"{label}_n_votes"], errors="coerce")
        if positive.isna().any() or total.isna().any() or (total <= 0).any():
            raise ValueError(f"Invalid vote counts for {label}.")
        columns.append((positive > total / 2).astype(int).to_numpy())
    return np.column_stack(columns)


def _multilabel_splitters():
    try:
        from iterstrat.ml_stratifiers import (
            MultilabelStratifiedKFold,
            MultilabelStratifiedShuffleSplit,
        )
    except ImportError as exc:
        raise ImportError(
            "Install iterative-stratification before running this protocol: "
            "pip install iterative-stratification"
        ) from exc
    return MultilabelStratifiedKFold, MultilabelStratifiedShuffleSplit


def _inner_split(
    development: pd.DataFrame,
    validation_fraction: float,
    random_state: int,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    _, MultilabelStratifiedShuffleSplit = _multilabel_splitters()
    y = majority_targets(development)
    splitter = MultilabelStratifiedShuffleSplit(
        n_splits=1,
        test_size=validation_fraction,
        random_state=random_state,
    )
    train_index, validation_index = next(splitter.split(development, y))
    return (
        development.iloc[train_index].reset_index(drop=True),
        development.iloc[validation_index].reset_index(drop=True),
    )


def make_multilabel_folds(
    dataset: pd.DataFrame,
    settings: ProtocolSettings,
) -> list[FoldSpec]:
    """Create outer multilabel-stratified folds plus an inner validation split."""

    settings.validate()
    MultilabelStratifiedKFold, _ = _multilabel_splitters()
    data = dataset.reset_index(drop=True).copy()
    y = majority_targets(data)
    outer = MultilabelStratifiedKFold(
        n_splits=settings.n_splits,
        shuffle=True,
        random_state=settings.fold_seed,
    )
    folds = []
    for fold_number, (development_index, test_index) in enumerate(
        outer.split(data, y), start=1
    ):
        development = data.iloc[development_index].reset_index(drop=True)
        test = data.iloc[test_index].reset_index(drop=True)
        train, validation = _inner_split(
            development,
            settings.inner_validation_fraction,
            settings.fold_seed + 10_000 + fold_number,
        )
        folds.append(
            FoldSpec(
                fold=fold_number,
                outer_name=f"fold_{fold_number}",
                train=train,
                validation=validation,
                test=test,
            )
        )
    validate_fold_collection(data, folds)
    return folds


def make_loso_folds(
    dataset: pd.DataFrame,
    settings: ProtocolSettings,
    group_col: str = "SITUATION",
) -> list[FoldSpec]:
    """Hold out each situation once and stratify validation within the remainder."""

    settings.validate()
    data = dataset.reset_index(drop=True).copy()
    if group_col not in data:
        raise KeyError(f"Missing LOSO group column: {group_col}")
    groups = sorted(data[group_col].dropna().unique())
    if len(groups) < 3:
        raise ValueError("LOSO requires at least three non-empty groups.")
    folds = []
    for fold_number, held_out in enumerate(groups, start=1):
        test_mask = data[group_col].eq(held_out)
        development = data.loc[~test_mask].reset_index(drop=True)
        test = data.loc[test_mask].reset_index(drop=True)
        train, validation = _inner_split(
            development,
            settings.inner_validation_fraction,
            settings.fold_seed + 20_000 + fold_number,
        )
        folds.append(
            FoldSpec(
                fold=fold_number,
                outer_name=str(held_out),
                train=train,
                validation=validation,
                test=test,
            )
        )
    validate_fold_collection(data, folds)
    return folds


def validate_fold_collection(dataset: pd.DataFrame, folds: Sequence[FoldSpec]) -> None:
    """Prove key separation within folds and exact outer-test coverage."""

    all_keys = set(dataset["key"].astype(str))
    test_keys: list[str] = []
    for spec in folds:
        sets = {
            "train": set(spec.train["key"].astype(str)),
            "validation": set(spec.validation["key"].astype(str)),
            "test": set(spec.test["key"].astype(str)),
        }
        if sets["train"] & sets["validation"]:
            raise ValueError(f"Fold {spec.fold}: train/validation key leakage.")
        if sets["train"] & sets["test"]:
            raise ValueError(f"Fold {spec.fold}: train/test key leakage.")
        if sets["validation"] & sets["test"]:
            raise ValueError(f"Fold {spec.fold}: validation/test key leakage.")
        if set.union(*sets.values()) != all_keys:
            raise ValueError(f"Fold {spec.fold}: split does not cover the dataset.")
        test_keys.extend(sets["test"])
    if len(test_keys) != len(all_keys) or set(test_keys) != all_keys:
        raise ValueError("Outer test folds do not cover every key exactly once.")


def fold_audit(folds: Sequence[FoldSpec]) -> pd.DataFrame:
    rows = []
    for spec in folds:
        for split_name, frame in (
            ("train", spec.train),
            ("validation", spec.validation),
            ("test", spec.test),
        ):
            y = majority_targets(frame)
            row = {
                "fold": spec.fold,
                "outer_name": spec.outer_name,
                "split": split_name,
                "rows": len(frame),
                "situations": frame["SITUATION"].nunique(),
            }
            row.update({f"{label}_positive": int(y[:, i].sum()) for i, label in enumerate(LABELS)})
            rows.append(row)
    return pd.DataFrame(rows)


def load_selected_synthetics(project_dir: Path) -> pd.DataFrame:
    """Load the 23 quality-controlled A/H paraphrases with source provenance."""

    path = (
        project_dir
        / "Code"
        / "paraphrasing"
        / "outputs"
        / "final_ah_one_per_source"
        / "train_augmented_AH_one_per_source_seed42.csv"
    )
    if not path.exists():
        raise FileNotFoundError(f"Missing controlled augmentation file: {path}")
    frame = pd.read_csv(path, dtype={"key": str, "source_key": str})
    if "is_augmented" not in frame or "source_key" not in frame:
        raise ValueError("Augmentation file lacks is_augmented/source_key provenance.")
    mask = frame["is_augmented"].astype(str).str.lower().eq("true")
    selected = frame.loc[mask].reset_index(drop=True)
    if len(selected) != 23:
        raise ValueError(f"Expected 23 selected paraphrases, found {len(selected)}.")
    return selected


def augmented_training_frame(
    original_train: pd.DataFrame,
    validation: pd.DataFrame,
    test: pd.DataFrame,
    selected_synthetics: pd.DataFrame,
) -> pd.DataFrame:
    """Attach only synthetics whose original source is in this fold's train set."""

    train_keys = set(original_train["key"].astype(str))
    validation_keys = set(validation["key"].astype(str))
    test_keys = set(test["key"].astype(str))
    synthetic = selected_synthetics[
        selected_synthetics["source_key"].astype(str).isin(train_keys)
    ].copy()
    sources = set(synthetic["source_key"].astype(str))
    if sources & validation_keys or sources & test_keys:
        raise ValueError("Synthetic source leakage into validation or outer test.")
    original = original_train.copy()
    if "is_augmented" not in original:
        original["is_augmented"] = False
    if "source_key" not in original:
        original["source_key"] = original["key"].astype(str)
    combined = pd.concat([original, synthetic], ignore_index=True, sort=False)
    if combined["key"].astype(str).duplicated().any():
        raise ValueError("Duplicate keys after adding fold-specific synthetics.")
    return combined


def augmentation_audit(
    folds: Sequence[FoldSpec], selected_synthetics: pd.DataFrame
) -> pd.DataFrame:
    rows = []
    source_keys = selected_synthetics["source_key"].astype(str)
    for spec in folds:
        train_keys = set(spec.train["key"].astype(str))
        validation_keys = set(spec.validation["key"].astype(str))
        test_keys = set(spec.test["key"].astype(str))
        rows.append(
            {
                "fold": spec.fold,
                "outer_name": spec.outer_name,
                "synthetics_used": int(source_keys.isin(train_keys).sum()),
                "synthetics_excluded_validation": int(source_keys.isin(validation_keys).sum()),
                "synthetics_excluded_test": int(source_keys.isin(test_keys).sum()),
            }
        )
    return pd.DataFrame(rows)


def fold_fingerprint(folds: Sequence[FoldSpec]) -> str:
    rows = []
    for spec in folds:
        for split_name, frame in (
            ("train", spec.train),
            ("validation", spec.validation),
            ("test", spec.test),
        ):
            rows.extend(
                {
                    "fold": spec.fold,
                    "split": split_name,
                    "key": str(key),
                }
                for key in frame["key"]
            )
    canonical = pd.DataFrame(rows).sort_values(["fold", "split", "key"])
    return hashlib.sha256(canonical.to_csv(index=False).encode("utf-8")).hexdigest()


def save_fold_assignments(output_dir: Path, folds: Sequence[FoldSpec]) -> Path:
    rows = []
    for spec in folds:
        for split_name, frame in (
            ("train", spec.train),
            ("validation", spec.validation),
            ("test", spec.test),
        ):
            part = frame[["key", "SITUATION", "REAPPRAISAL"]].copy()
            part.insert(0, "outer_name", spec.outer_name)
            part.insert(0, "split", split_name)
            part.insert(0, "fold", spec.fold)
            rows.append(part)
    path = output_dir / "fold_assignments.csv"
    pd.concat(rows, ignore_index=True).to_csv(path, index=False)
    return path


def protocol_output_dir(project_dir: Path, settings: ProtocolSettings) -> Path:
    name = "multilabel_5fold" if settings.protocol == "multilabel_5fold" else "loso_situation"
    output = project_dir / "Code" / "BERT_models" / "experiments" / "cross_validation" / name
    if settings.smoke_test:
        output = output / "smoke_test"
    return output


def prepare_protocol(
    project_dir: Path,
    settings: ProtocolSettings,
):
    """Load data, build folds, audit augmentation, and return all runtime objects."""

    fixed, canonical = load_training_runtime(project_dir)
    data = canonical.dataset.reset_index(drop=True).copy()
    folds = (
        make_multilabel_folds(data, settings)
        if settings.protocol == "multilabel_5fold"
        else make_loso_folds(data, settings)
    )
    if settings.max_folds is not None:
        folds = folds[: settings.max_folds]
    synthetics = load_selected_synthetics(project_dir)
    return fixed, canonical, data, folds, synthetics


def run_protocol(
    project_dir: Path,
    settings: ProtocolSettings,
    fixed,
    canonical,
    dataset: pd.DataFrame,
    folds: Sequence[FoldSpec],
    selected_synthetics: pd.DataFrame,
) -> Path:
    """Train original/augmented models for all folds and training seeds."""

    settings.validate()
    output_dir = protocol_output_dir(project_dir, settings)
    output_dir.mkdir(parents=True, exist_ok=True)
    assignments_path = save_fold_assignments(output_dir, folds)
    audit = fold_audit(folds)
    audit.to_csv(output_dir / "fold_class_support.csv", index=False)
    augmentation_audit(folds, selected_synthetics).to_csv(
        output_dir / "fold_augmentation_audit.csv", index=False
    )

    epochs = 1 if settings.smoke_test else settings.epochs
    patience = 1 if settings.smoke_test else settings.patience
    original_config = fixed.build_configs(
        canonical, ["bert_large"], epochs, patience
    )[0]
    original_config = replace(
        original_config,
        experiment_name="bert_large_cv_original",
    )
    augmented_config = replace(
        original_config,
        experiment_name="bert_large_cv_augmented_ah",
    )
    fingerprint = fold_fingerprint(folds)
    manifest = {
        "design": settings.protocol,
        "settings": asdict(settings),
        "dataset_rows": len(dataset),
        "dataset_situations": int(dataset["SITUATION"].nunique()),
        "selected_synthetics_available": len(selected_synthetics),
        "fold_fingerprint_sha256": fingerprint,
        "fold_assignments": str(assignments_path),
        "configs": {
            "original": asdict(original_config),
            "augmented_ah": asdict(augmented_config),
        },
        "augmentation_rule": (
            "Use a selected synthetic row only when source_key belongs to the "
            "current inner-training split; never validation or outer test."
        ),
    }
    (output_dir / "protocol_manifest.json").write_text(json.dumps(manifest, indent=2))

    device = canonical.get_device()
    if device.type != "cuda" and not settings.allow_cpu:
        raise RuntimeError(
            f"CUDA is unavailable (selected device: {device}). Use a GPU node or "
            "set allow_cpu=True intentionally."
        )

    for spec in folds:
        fold_dir = output_dir / f"fold_{spec.fold:02d}"
        fold_dir.mkdir(parents=True, exist_ok=True)
        condition_train = {
            "original": spec.train,
            "augmented_ah": augmented_training_frame(
                spec.train,
                spec.validation,
                spec.test,
                selected_synthetics,
            ),
        }
        configs = {
            "original": original_config,
            "augmented_ah": augmented_config,
        }
        for training_seed in settings.training_seeds:
            run_id = f"fold{spec.fold:02d}_trainseed{training_seed}"
            for condition in CONDITIONS:
                config = configs[condition]
                result = None
                if not settings.rerun_completed:
                    result = canonical.load_existing_result(config, run_id, fold_dir)
                if result is None:
                    canonical.set_seed(training_seed)
                    result = canonical.run_single_experiment(
                        config,
                        condition_train[condition],
                        spec.validation,
                        spec.test,
                        run_id=run_id,
                        output_dir=fold_dir,
                        loss_mode="binomial_nll",
                        device=device,
                    )
                fixed.export_validation_predictions(
                    canonical,
                    config,
                    result,
                    spec.validation,
                    run_id,
                    fold_dir,
                    device,
                    overwrite=settings.rerun_completed,
                )
                gc.collect()
                if device.type == "cuda":
                    canonical.torch.cuda.empty_cache()
    aggregate_protocol_outputs(output_dir, settings, folds)
    return output_dir


def _prediction_path(
    output_dir: Path,
    fold: int,
    condition: str,
    training_seed: int,
    split: str,
) -> Path:
    experiment = (
        "bert_large_cv_original"
        if condition == "original"
        else "bert_large_cv_augmented_ah"
    )
    suffix = "test_predictions.csv" if split == "test" else "validation_predictions.csv"
    return (
        output_dir
        / f"fold_{fold:02d}"
        / f"{experiment}_fold{fold:02d}_trainseed{training_seed}_{suffix}"
    )


def available_protocol_outputs(
    output_dir: Path, settings: ProtocolSettings, folds: Sequence[FoldSpec]
) -> bool:
    return all(
        _prediction_path(output_dir, spec.fold, condition, seed, split).exists()
        for spec in folds
        for condition in CONDITIONS
        for seed in settings.training_seeds
        for split in ("validation", "test")
    )


def _metrics_from_prediction_frame(frame: pd.DataFrame) -> list[dict]:
    y = frame[[f"{label}_majority_true_binary" for label in LABELS]].to_numpy(int)
    p = frame[[f"{label}_majority_pred_binary" for label in LABELS]].to_numpy(int)
    rows = []
    for index, label in enumerate(LABELS):
        truth = y[:, index]
        pred = p[:, index]
        rows.append(
            {
                "label": label,
                "support": int(truth.sum()),
                "false_positives": int(np.sum((truth == 0) & (pred == 1))),
                "false_negatives": int(np.sum((truth == 1) & (pred == 0))),
                "f1": float(f1_score(truth, pred, zero_division=0)),
            }
        )
    rows.append(
        {
            "label": "macro",
            "support": int(y.sum()),
            "false_positives": int(np.sum((y == 0) & (p == 1))),
            "false_negatives": int(np.sum((y == 1) & (p == 0))),
            "f1": float(f1_score(y, p, average="macro", zero_division=0)),
        }
    )
    rows.append(
        {
            "label": "micro",
            "support": int(y.sum()),
            "false_positives": int(np.sum((y == 0) & (p == 1))),
            "false_negatives": int(np.sum((y == 1) & (p == 0))),
            "f1": float(f1_score(y, p, average="micro", zero_division=0)),
        }
    )
    return rows


def _tune_thresholds(y: np.ndarray, scores: np.ndarray) -> np.ndarray:
    grid = np.arange(0.01, 1.0, 0.01)
    thresholds = []
    for label_index in range(y.shape[1]):
        candidates = [
            (
                f1_score(y[:, label_index], scores[:, label_index] >= threshold, zero_division=0),
                float(threshold),
            )
            for threshold in grid
        ]
        best = max(score for score, _ in candidates)
        tied = [threshold for score, threshold in candidates if np.isclose(score, best)]
        thresholds.append(min(tied, key=lambda value: (abs(value - 0.5), value)))
    return np.asarray(thresholds)


def _seed_ensemble_oof(
    output_dir: Path,
    settings: ProtocolSettings,
    folds: Sequence[FoldSpec],
    condition: str,
) -> pd.DataFrame:
    rows = []
    true_cols = [f"{label}_majority_true_binary" for label in LABELS]
    score_cols = [f"{label}_score" for label in LABELS]
    for spec in folds:
        validation_frames = [
            pd.read_csv(
                _prediction_path(
                    output_dir, spec.fold, condition, seed, "validation"
                )
            ).sort_values("key").reset_index(drop=True)
            for seed in settings.training_seeds
        ]
        test_frames = [
            pd.read_csv(
                _prediction_path(output_dir, spec.fold, condition, seed, "test")
            ).sort_values("key").reset_index(drop=True)
            for seed in settings.training_seeds
        ]
        if not all(frame["key"].equals(validation_frames[0]["key"]) for frame in validation_frames):
            raise ValueError(f"Fold {spec.fold}: validation keys differ between seeds.")
        if not all(frame["key"].equals(test_frames[0]["key"]) for frame in test_frames):
            raise ValueError(f"Fold {spec.fold}: test keys differ between seeds.")
        validation_scores = np.mean(
            np.stack([frame[score_cols].to_numpy(float) for frame in validation_frames]),
            axis=0,
        )
        validation_truth = validation_frames[0][true_cols].to_numpy(int)
        thresholds = _tune_thresholds(validation_truth, validation_scores)
        test_scores = np.mean(
            np.stack([frame[score_cols].to_numpy(float) for frame in test_frames]),
            axis=0,
        )
        test_truth = test_frames[0][true_cols].to_numpy(int)
        result = test_frames[0][["key", "SITUATION", "REAPPRAISAL"]].copy()
        result.insert(0, "outer_name", spec.outer_name)
        result.insert(0, "fold", spec.fold)
        result.insert(0, "condition", condition)
        for index, label in enumerate(LABELS):
            result[f"{label}_majority_true_binary"] = test_truth[:, index]
            result[f"{label}_score"] = test_scores[:, index]
            result[f"{label}_majority_pred_binary"] = (
                test_scores[:, index] >= thresholds[index]
            ).astype(int)
            result[f"{label}_ensemble_threshold"] = thresholds[index]
        rows.append(result)
    return pd.concat(rows, ignore_index=True)


def aggregate_protocol_outputs(
    output_dir: Path,
    settings: ProtocolSettings,
    folds: Sequence[FoldSpec],
) -> dict[str, pd.DataFrame]:
    """Build OOF predictions, seed ensembles, metrics, and error correlations."""

    if not available_protocol_outputs(output_dir, settings, folds):
        raise FileNotFoundError("Not all fold/condition/seed predictions are available yet.")
    oof_parts = []
    for spec in folds:
        for condition in CONDITIONS:
            for seed in settings.training_seeds:
                frame = pd.read_csv(
                    _prediction_path(output_dir, spec.fold, condition, seed, "test")
                )
                frame.insert(0, "outer_name", spec.outer_name)
                frame.insert(0, "fold", spec.fold)
                frame.insert(0, "training_seed", seed)
                frame.insert(0, "condition", condition)
                oof_parts.append(frame)
    oof = pd.concat(oof_parts, ignore_index=True)
    expected_keys = set().union(*(set(spec.test["key"].astype(str)) for spec in folds))
    for (condition, seed), group in oof.groupby(["condition", "training_seed"]):
        keys = group["key"].astype(str)
        if len(group) != len(expected_keys) or keys.duplicated().any() or set(keys) != expected_keys:
            raise ValueError(f"Incomplete OOF coverage for {condition}, seed {seed}.")
    oof.to_csv(output_dir / "oof_predictions_by_seed.csv", index=False)

    metric_rows = []
    for (condition, seed), group in oof.groupby(["condition", "training_seed"]):
        for row in _metrics_from_prediction_frame(group):
            metric_rows.append({"condition": condition, "training_seed": seed, **row})
    metrics = pd.DataFrame(metric_rows)
    metrics.to_csv(output_dir / "oof_metrics_by_seed.csv", index=False)

    ensemble_parts = [
        _seed_ensemble_oof(output_dir, settings, folds, condition)
        for condition in CONDITIONS
    ]
    ensemble = pd.concat(ensemble_parts, ignore_index=True)
    ensemble.to_csv(output_dir / "oof_seed_ensemble_predictions.csv", index=False)
    ensemble_metric_rows = []
    for condition, group in ensemble.groupby("condition"):
        for row in _metrics_from_prediction_frame(group):
            ensemble_metric_rows.append({"condition": condition, **row})
    ensemble_metrics = pd.DataFrame(ensemble_metric_rows)
    ensemble_metrics.to_csv(output_dir / "oof_seed_ensemble_metrics.csv", index=False)

    correlations = pairwise_error_correlations(oof)
    correlations.to_csv(output_dir / "oof_pairwise_error_correlations.csv", index=False)
    return {
        "oof": oof,
        "metrics": metrics,
        "ensemble": ensemble,
        "ensemble_metrics": ensemble_metrics,
        "correlations": correlations,
    }


def pairwise_error_correlations(oof: pd.DataFrame) -> pd.DataFrame:
    true_cols = [f"{label}_majority_true_binary" for label in LABELS]
    pred_cols = [f"{label}_majority_pred_binary" for label in LABELS]
    members = []
    for (condition, seed), group in oof.groupby(["condition", "training_seed"]):
        aligned = group.sort_values("key").reset_index(drop=True)
        members.append((condition, int(seed), aligned))
    rows = []
    for (condition_a, seed_a, left), (condition_b, seed_b, right) in combinations(members, 2):
        if not left["key"].astype(str).equals(right["key"].astype(str)):
            raise ValueError("OOF members do not have identical key order.")
        truth = left[true_cols].to_numpy(int)
        left_prediction = left[pred_cols].to_numpy(int)
        right_prediction = right[pred_cols].to_numpy(int)
        left_error = (left_prediction != truth).ravel().astype(int)
        right_error = (right_prediction != truth).ravel().astype(int)
        phi = (
            float(np.corrcoef(left_error, right_error)[0, 1])
            if left_error.std() and right_error.std()
            else np.nan
        )
        rows.append(
            {
                "condition_a": condition_a,
                "seed_a": seed_a,
                "condition_b": condition_b,
                "seed_b": seed_b,
                "error_phi": phi,
                "double_fault": float(np.mean((left_error == 1) & (right_error == 1))),
                "prediction_disagreement": float(np.mean(left_prediction != right_prediction)),
            }
        )
    return pd.DataFrame(rows)


def paired_bootstrap_macro_f1(
    ensemble_oof: pd.DataFrame,
    n_bootstrap: int = 5000,
    random_state: int = 42,
) -> pd.DataFrame:
    """Paired item bootstrap for augmented-minus-original macro-F1."""

    true_cols = [f"{label}_majority_true_binary" for label in LABELS]
    pred_cols = [f"{label}_majority_pred_binary" for label in LABELS]
    original = (
        ensemble_oof[ensemble_oof["condition"] == "original"]
        .sort_values("key")
        .reset_index(drop=True)
    )
    augmented = (
        ensemble_oof[ensemble_oof["condition"] == "augmented_ah"]
        .sort_values("key")
        .reset_index(drop=True)
    )
    if not original["key"].astype(str).equals(augmented["key"].astype(str)):
        raise ValueError("Original and augmented OOF keys do not align.")
    y = original[true_cols].to_numpy(int)
    p_original = original[pred_cols].to_numpy(int)
    p_augmented = augmented[pred_cols].to_numpy(int)
    observed_original = f1_score(y, p_original, average="macro", zero_division=0)
    observed_augmented = f1_score(y, p_augmented, average="macro", zero_division=0)
    rng = np.random.default_rng(random_state)
    differences = np.empty(n_bootstrap)
    for index in range(n_bootstrap):
        sample = rng.integers(0, len(y), size=len(y))
        differences[index] = f1_score(
            y[sample], p_augmented[sample], average="macro", zero_division=0
        ) - f1_score(
            y[sample], p_original[sample], average="macro", zero_division=0
        )
    return pd.DataFrame(
        [
            {
                "original_macro_f1": observed_original,
                "augmented_macro_f1": observed_augmented,
                "augmented_minus_original": observed_augmented - observed_original,
                "ci_2_5": float(np.quantile(differences, 0.025)),
                "ci_97_5": float(np.quantile(differences, 0.975)),
                "bootstrap_probability_augmented_better": float(np.mean(differences > 0)),
                "n_items": len(y),
                "n_bootstrap": n_bootstrap,
            }
        ]
    )

