"""Validation-first analysis utilities for reappraisal classifier ensembles.

The important distinction in this module is between two thresholds:

1. The *target* threshold is a strict human-annotator majority.  When vote
   counts are available this is computed exactly as ``positive > total / 2``.
2. The *prediction* threshold converts a model score into a binary prediction.
   It is selected on validation data only and then frozen for test evaluation.

The functions are deliberately notebook-friendly: inputs and outputs are NumPy
arrays and pandas DataFrames, and no project-specific training framework is
required.
"""

from __future__ import annotations

from itertools import combinations
from typing import Iterable, Mapping, Sequence

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score


DEFAULT_LABELS = ("GM", "PR", "A", "EJ", "N", "UC", "V", "H")


def strict_majority_targets(
    frame: pd.DataFrame,
    labels: Sequence[str] = DEFAULT_LABELS,
) -> pd.DataFrame:
    """Return hard targets using an exact, strict annotator majority.

    Preferred columns are ``{label}_positive_votes`` and ``{label}_n_votes``.
    If they are absent, the soft vote fraction in ``{label}`` is used and a
    strict ``> 0.5`` rule is applied.  Ties are negative.  Missing vote totals
    or soft labels remain missing, rather than silently becoming negative.

    For five annotators, this is equivalent to a vote fraction of at least
    0.60.  It is *not* equivalent when the number of valid votes varies.
    """

    targets: dict[str, pd.Series] = {}
    for label in labels:
        positive_col = f"{label}_positive_votes"
        total_col = f"{label}_n_votes"
        if positive_col in frame and total_col in frame:
            positive = pd.to_numeric(frame[positive_col], errors="coerce")
            total = pd.to_numeric(frame[total_col], errors="coerce")
            valid = positive.notna() & total.notna() & (total > 0)
            target = pd.Series(pd.NA, index=frame.index, dtype="Int64")
            target.loc[valid] = (positive.loc[valid] > total.loc[valid] / 2).astype(int)
        elif label in frame:
            fraction = pd.to_numeric(frame[label], errors="coerce")
            valid = fraction.notna()
            target = pd.Series(pd.NA, index=frame.index, dtype="Int64")
            target.loc[valid] = (fraction.loc[valid] > 0.5).astype(int)
        else:
            raise KeyError(
                f"Missing target data for {label!r}; expected {label!r} or "
                f"{positive_col!r} plus {total_col!r}."
            )
        targets[label] = target
    return pd.DataFrame(targets, index=frame.index)


def _as_binary_array(targets: pd.DataFrame | np.ndarray) -> np.ndarray:
    array = np.asarray(targets)
    if array.ndim != 2:
        raise ValueError(f"Expected a two-dimensional target array, got {array.shape}.")
    if pd.isna(array).any():
        raise ValueError("Targets contain missing values; filter to jointly valid rows first.")
    return array.astype(int)


def multilabel_f1(
    targets: pd.DataFrame | np.ndarray,
    predictions: pd.DataFrame | np.ndarray,
) -> dict[str, float]:
    """Compute the validation/test F1 metrics used throughout the analysis."""

    y_true = _as_binary_array(targets)
    y_pred = _as_binary_array(predictions)
    if y_true.shape != y_pred.shape:
        raise ValueError(f"Target/prediction shapes differ: {y_true.shape} vs {y_pred.shape}.")
    true_positives = np.sum((y_true == 1) & (y_pred == 1), axis=1)
    false_positives = np.sum((y_true == 0) & (y_pred == 1), axis=1)
    false_negatives = np.sum((y_true == 1) & (y_pred == 0), axis=1)
    sample_denominator = 2 * true_positives + false_positives + false_negatives
    sample_f1 = np.divide(
        2 * true_positives,
        sample_denominator,
        out=np.zeros_like(sample_denominator, dtype=float),
        where=sample_denominator != 0,
    )
    return {
        "majority_macro_f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "majority_micro_f1": float(f1_score(y_true, y_pred, average="micro", zero_division=0)),
        "majority_samples_f1": float(sample_f1.mean()),
    }


def tune_score_thresholds(
    validation_targets: pd.DataFrame | np.ndarray,
    validation_scores: pd.DataFrame | np.ndarray,
    labels: Sequence[str] = DEFAULT_LABELS,
    grid: Iterable[float] | None = None,
) -> tuple[dict[str, float], pd.DataFrame]:
    """Select one score cutoff per label on validation majority-F1.

    Optimizing each label F1 independently also optimizes their arithmetic mean,
    macro-F1.  Ties are resolved toward 0.5 to avoid choosing an unnecessarily
    extreme cutoff on a small validation set.
    """

    y_true = _as_binary_array(validation_targets)
    scores = np.asarray(validation_scores, dtype=float)
    if y_true.shape != scores.shape:
        raise ValueError(f"Target/score shapes differ: {y_true.shape} vs {scores.shape}.")
    if scores.shape[1] != len(labels):
        raise ValueError("The number of score columns must match labels.")
    if np.isnan(scores).any():
        raise ValueError("Validation scores contain NaN values.")
    candidates = np.asarray(
        list(grid) if grid is not None else np.linspace(0.0, 1.0, 101),
        dtype=float,
    )
    if candidates.size == 0:
        raise ValueError("Threshold grid must not be empty.")

    thresholds: dict[str, float] = {}
    rows: list[dict[str, float | int | str]] = []
    for column, label in enumerate(labels):
        scored = []
        for threshold in candidates:
            prediction = (scores[:, column] >= threshold).astype(int)
            score = f1_score(y_true[:, column], prediction, zero_division=0)
            scored.append((float(score), float(threshold)))
        best_f1 = max(item[0] for item in scored)
        tied = [threshold for score, threshold in scored if np.isclose(score, best_f1)]
        best_threshold = min(tied, key=lambda value: (abs(value - 0.5), value))
        thresholds[label] = best_threshold
        rows.append(
            {
                "label": label,
                "prediction_threshold": best_threshold,
                "validation_majority_f1": best_f1,
                "validation_positive_items": int(y_true[:, column].sum()),
            }
        )
    return thresholds, pd.DataFrame(rows)


def apply_score_thresholds(
    scores: pd.DataFrame | np.ndarray,
    thresholds: Mapping[str, float],
    labels: Sequence[str] = DEFAULT_LABELS,
) -> np.ndarray:
    """Apply frozen, label-specific prediction cutoffs."""

    score_array = np.asarray(scores, dtype=float)
    threshold_array = np.asarray([thresholds[label] for label in labels], dtype=float)
    if score_array.ndim != 2 or score_array.shape[1] != len(labels):
        raise ValueError(f"Expected scores shaped (items, {len(labels)}), got {score_array.shape}.")
    return (score_array >= threshold_array).astype(int)


def vote_predictions(member_predictions: np.ndarray, min_votes: int) -> np.ndarray:
    """Combine binary member predictions with a k-of-M rule."""

    predictions = np.asarray(member_predictions, dtype=int)
    if predictions.ndim != 3:
        raise ValueError("Expected member predictions shaped (members, items, labels).")
    n_members = predictions.shape[0]
    if not 1 <= min_votes <= n_members:
        raise ValueError(f"min_votes must be between 1 and {n_members}.")
    return (predictions.sum(axis=0) >= min_votes).astype(int)


def strict_majority_vote(member_predictions: np.ndarray) -> np.ndarray:
    """Use floor(M/2)+1 votes; ties are negative for an even-sized ensemble."""

    n_members = np.asarray(member_predictions).shape[0]
    return vote_predictions(member_predictions, min_votes=n_members // 2 + 1)


def tune_vote_threshold(
    validation_targets: pd.DataFrame | np.ndarray,
    validation_member_predictions: np.ndarray,
) -> tuple[int, pd.DataFrame]:
    """Choose k in a k-of-M ensemble by validation majority macro-F1 only."""

    y_true = _as_binary_array(validation_targets)
    members = np.asarray(validation_member_predictions, dtype=int)
    if members.ndim != 3 or members.shape[1:] != y_true.shape:
        raise ValueError(
            "Member predictions must be shaped (members, items, labels) and align with targets."
        )
    rows = []
    for min_votes in range(1, members.shape[0] + 1):
        metrics = multilabel_f1(y_true, vote_predictions(members, min_votes))
        rows.append({"min_votes": min_votes, **metrics})
    table = pd.DataFrame(rows)
    best = table["majority_macro_f1"].max()
    strict = members.shape[0] // 2 + 1
    tied = table.loc[np.isclose(table["majority_macro_f1"], best), "min_votes"].tolist()
    selected = min(tied, key=lambda value: (abs(value - strict), value))
    table["selected_on_validation"] = table["min_votes"].eq(selected)
    return int(selected), table


def prediction_error_table(
    ids: Sequence[object],
    targets: pd.DataFrame | np.ndarray,
    predictions: pd.DataFrame | np.ndarray,
    labels: Sequence[str] = DEFAULT_LABELS,
    scores: pd.DataFrame | np.ndarray | None = None,
) -> pd.DataFrame:
    """Create one row per item/label error for FP/FN inspection."""

    y_true = _as_binary_array(targets)
    y_pred = _as_binary_array(predictions)
    if y_true.shape != y_pred.shape or y_true.shape[0] != len(ids):
        raise ValueError("IDs, targets, and predictions must be aligned.")
    score_array = None if scores is None else np.asarray(scores, dtype=float)
    if score_array is not None and score_array.shape != y_true.shape:
        raise ValueError("Scores must have the same shape as targets.")

    rows = []
    for item_index, label_index in np.argwhere(y_true != y_pred):
        row = {
            "item_id": ids[item_index],
            "label": labels[label_index],
            "error_type": "FP" if y_pred[item_index, label_index] else "FN",
            "true": int(y_true[item_index, label_index]),
            "predicted": int(y_pred[item_index, label_index]),
        }
        if score_array is not None:
            row["score"] = float(score_array[item_index, label_index])
        rows.append(row)
    return pd.DataFrame(rows)


def _safe_binary_correlation(left: np.ndarray, right: np.ndarray) -> float:
    if np.std(left) == 0 or np.std(right) == 0:
        return np.nan
    return float(np.corrcoef(left, right)[0, 1])


def pairwise_error_dependence(
    targets: pd.DataFrame | np.ndarray,
    member_predictions: np.ndarray,
    member_names: Sequence[str] | None = None,
    labels: Sequence[str] = DEFAULT_LABELS,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Measure whether models/runs make the same mistakes.

    Returns an overall pairwise table and a per-label table.  ``error_phi`` is
    the Pearson/phi correlation of binary error indicators; ``double_fault`` is
    the fraction of decisions both members get wrong; and ``disagreement`` is
    the fraction on which their predictions differ.  Lower shared error and
    higher disagreement (without sacrificing individual F1) imply more useful
    ensemble diversity.
    """

    y_true = _as_binary_array(targets)
    members = np.asarray(member_predictions, dtype=int)
    if members.ndim != 3 or members.shape[1:] != y_true.shape:
        raise ValueError("Member predictions do not align with targets.")
    names = list(member_names or [f"member_{index}" for index in range(members.shape[0])])
    if len(names) != members.shape[0]:
        raise ValueError("member_names length does not match the number of members.")

    overall_rows = []
    label_rows = []
    errors = members != y_true[None, :, :]
    for left_index, right_index in combinations(range(members.shape[0]), 2):
        left_error = errors[left_index].ravel().astype(int)
        right_error = errors[right_index].ravel().astype(int)
        overall_rows.append(
            {
                "member_a": names[left_index],
                "member_b": names[right_index],
                "error_phi": _safe_binary_correlation(left_error, right_error),
                "double_fault": float(np.mean((left_error == 1) & (right_error == 1))),
                "prediction_disagreement": float(
                    np.mean(members[left_index] != members[right_index])
                ),
            }
        )
        for label_index, label in enumerate(labels):
            left_label_error = errors[left_index, :, label_index].astype(int)
            right_label_error = errors[right_index, :, label_index].astype(int)
            label_rows.append(
                {
                    "member_a": names[left_index],
                    "member_b": names[right_index],
                    "label": label,
                    "error_phi": _safe_binary_correlation(left_label_error, right_label_error),
                    "double_fault": float(
                        np.mean((left_label_error == 1) & (right_label_error == 1))
                    ),
                    "prediction_disagreement": float(
                        np.mean(
                            members[left_index, :, label_index]
                            != members[right_index, :, label_index]
                        )
                    ),
                }
            )
    return pd.DataFrame(overall_rows), pd.DataFrame(label_rows)


def per_label_error_summary(
    targets: pd.DataFrame | np.ndarray,
    predictions: pd.DataFrame | np.ndarray,
    labels: Sequence[str] = DEFAULT_LABELS,
) -> pd.DataFrame:
    """Summarize support, FP/FN counts, and F1 for every category."""

    y_true = _as_binary_array(targets)
    y_pred = _as_binary_array(predictions)
    if y_true.shape != y_pred.shape:
        raise ValueError("Targets and predictions must have the same shape.")
    rows = []
    for index, label in enumerate(labels):
        true = y_true[:, index]
        pred = y_pred[:, index]
        rows.append(
            {
                "label": label,
                "n_items": len(true),
                "positive_support": int(true.sum()),
                "positive_rate": float(true.mean()),
                "false_positives": int(np.sum((true == 0) & (pred == 1))),
                "false_negatives": int(np.sum((true == 1) & (pred == 0))),
                "f1": float(f1_score(true, pred, zero_division=0)),
            }
        )
    return pd.DataFrame(rows)


def aggregate_runs(
    run_metrics: pd.DataFrame,
    group_cols: Sequence[str] = ("model", "augmentation", "epoch"),
    metric_cols: Sequence[str] = ("majority_macro_f1", "majority_micro_f1"),
) -> pd.DataFrame:
    """Aggregate seeds/runs as mean, SD, minimum, maximum, and run count."""

    missing = [col for col in [*group_cols, *metric_cols] if col not in run_metrics]
    if missing:
        raise KeyError(f"Missing run metric columns: {missing}")
    aggregations = {metric: ["mean", "std", "min", "max"] for metric in metric_cols}
    result = run_metrics.groupby(list(group_cols), dropna=False).agg(aggregations)
    result.columns = [f"{metric}_{stat}" for metric, stat in result.columns]
    result["n_runs"] = run_metrics.groupby(list(group_cols), dropna=False).size()
    return result.reset_index()


def paired_augmentation_comparison(
    run_metrics: pd.DataFrame,
    metric: str = "majority_macro_f1",
    seed_col: str = "seed",
    condition_col: str = "augmentation",
    baseline: str = "none",
    augmented: str = "augmented",
) -> pd.DataFrame:
    """Compare augmented vs normal training within the same seed."""

    needed = [metric, seed_col, condition_col]
    missing = [col for col in needed if col not in run_metrics]
    if missing:
        raise KeyError(f"Missing comparison columns: {missing}")
    paired = run_metrics.pivot_table(
        index=seed_col,
        columns=condition_col,
        values=metric,
        aggfunc="mean",
    )
    if baseline not in paired or augmented not in paired:
        raise KeyError(f"Expected conditions {baseline!r} and {augmented!r}.")
    paired = paired[[baseline, augmented]].dropna().reset_index()
    paired["augmentation_delta"] = paired[augmented] - paired[baseline]
    return paired


def summarize_learning_curves(
    history: pd.DataFrame,
    group_cols: Sequence[str] = ("model", "seed", "augmentation"),
    epoch_col: str = "epoch",
    validation_col: str = "validation_majority_macro_f1",
    train_col: str | None = "train_majority_macro_f1",
) -> pd.DataFrame:
    """Locate best checkpoints and quantify post-best overfitting/delayed gains."""

    required = [*group_cols, epoch_col, validation_col]
    missing = [col for col in required if col not in history]
    if missing:
        raise KeyError(f"Missing learning-curve columns: {missing}")
    rows = []
    for key, group in history.groupby(list(group_cols), dropna=False):
        ordered = group.sort_values(epoch_col)
        best_position = ordered[validation_col].astype(float).idxmax()
        best = ordered.loc[best_position]
        final = ordered.iloc[-1]
        row = dict(zip(group_cols, key if isinstance(key, tuple) else (key,)))
        row.update(
            {
                "best_epoch": int(best[epoch_col]),
                "best_validation_majority_macro_f1": float(best[validation_col]),
                "final_epoch": int(final[epoch_col]),
                "final_validation_majority_macro_f1": float(final[validation_col]),
                "post_best_change": float(final[validation_col] - best[validation_col]),
                "best_in_final_quarter": bool(
                    best[epoch_col]
                    >= ordered[epoch_col].min()
                    + 0.75 * (ordered[epoch_col].max() - ordered[epoch_col].min())
                ),
            }
        )
        if train_col is not None and train_col in ordered:
            row["train_validation_gap_at_best"] = float(best[train_col] - best[validation_col])
            row["train_validation_gap_final"] = float(final[train_col] - final[validation_col])
        rows.append(row)
    return pd.DataFrame(rows)
