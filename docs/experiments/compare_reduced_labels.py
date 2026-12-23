"""Compare four RoBERTa conditions using the same six labels and test rows."""

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score

ROOT = Path(__file__).resolve().parents[2]
LABELS = ["GM", "PR", "EJ", "N", "UC", "V"]
SEEDS = (7, 13, 42)
GROUPS = {
    "original_8": (
        "server-results-2026-12-20/reduced-labels/split_seed42",
        "roberta_large_lr_1e_05_all_8_labels_trainseed{}",
    ),
    "original_6": (
        "server-results-2026-12-20/reduced-labels/split_seed42",
        "roberta_large_lr_1e_05_retained_6_labels_trainseed{}",
    ),
    "uniform_8": (
        "server-results-2026-12-15/evaluation",
        "roberta_large_uniform_balanced_study_paired_seed{}",
    ),
    "uniform_6": (
        "server-results-2026-12-22/reduced-labels/uniform_augmented_split_seed42",
        "roberta_large_lr_1e_05_uniform_retained_6_labels_trainseed{}",
    ),
}


def compare() -> pd.DataFrame:
    rows = []
    reference = None
    for condition, (folder, stem) in GROUPS.items():
        for seed in SEEDS:
            frame = pd.read_csv(
                ROOT / folder / f"{stem.format(seed)}_test_predictions.csv"
            ).set_index("key").sort_index()
            if len(frame) != 91 or not frame.index.is_unique:
                raise ValueError(f"{condition}/{seed}: unexpected test rows")
            truth = frame[[f"{label}_true_score" for label in LABELS]]
            if reference is None:
                reference = truth
            else:
                pd.testing.assert_frame_equal(reference, truth, check_exact=False)
            y = truth.to_numpy()
            scores = frame[[f"{label}_score" for label in LABELS]].to_numpy()
            binary = frame[[f"{label}_majority_true_binary" for label in LABELS]]
            predicted = frame[[f"{label}_majority_pred_binary" for label in LABELS]]
            rows.append({
                "condition": condition,
                "seed": seed,
                "macro_mae": np.abs(y - scores).mean(),
                "macro_rmse": np.sqrt(((y - scores) ** 2).mean(axis=0)).mean(),
                "mean_pearson": np.mean([
                    np.corrcoef(y[:, i], scores[:, i])[0, 1]
                    for i in range(len(LABELS))
                ]),
                "majority_macro_f1": f1_score(binary, predicted, average="macro", zero_division=0),
            })
    return pd.DataFrame(rows)


if __name__ == "__main__":
    results = compare()
    print(results.to_string(index=False))
    print(results.groupby("condition").agg({
        metric: ["mean", "std"] for metric in results.columns[2:]
    }).to_string())
