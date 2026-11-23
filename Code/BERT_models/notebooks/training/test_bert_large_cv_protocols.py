import unittest

import numpy as np
import pandas as pd

from bert_large_cv_protocols import (
    FoldSpec,
    augmented_training_frame,
    majority_targets,
    validate_fold_collection,
)


LABELS = ("GM", "PR", "A", "EJ", "N", "UC", "V", "H")


def sample_frame(keys):
    frame = pd.DataFrame(
        {
            "key": keys,
            "SITUATION": [f"situation_{key % 3}" for key in keys],
            "REAPPRAISAL": [f"response_{key}" for key in keys],
        }
    )
    for label in LABELS:
        frame[f"{label}_positive_votes"] = [3 if key % 2 else 2 for key in keys]
        frame[f"{label}_n_votes"] = 5
        frame[label] = frame[f"{label}_positive_votes"] / 5
    return frame


class CrossValidationProtocolTests(unittest.TestCase):
    def test_majority_is_strict(self):
        frame = sample_frame([1, 2])
        result = majority_targets(frame)
        self.assertTrue(np.all(result[0] == 1))
        self.assertTrue(np.all(result[1] == 0))

    def test_fold_collection_requires_exact_test_coverage(self):
        data = sample_frame(list(range(6)))
        folds = [
            FoldSpec(1, "one", data.iloc[2:4], data.iloc[4:6], data.iloc[0:2]),
            FoldSpec(2, "two", data.iloc[0:2], data.iloc[4:6], data.iloc[2:4]),
            FoldSpec(3, "three", data.iloc[0:2], data.iloc[2:4], data.iloc[4:6]),
        ]
        validate_fold_collection(data, folds)

    def test_augmentation_keeps_only_training_sources(self):
        data = sample_frame(list(range(6)))
        train = data.iloc[0:3].copy()
        validation = data.iloc[3:4].copy()
        test = data.iloc[4:6].copy()
        synthetics = sample_frame([100, 101, 102])
        synthetics["source_key"] = ["0", "3", "4"]
        synthetics["is_augmented"] = True
        combined = augmented_training_frame(train, validation, test, synthetics)
        synthetic_rows = combined[combined["is_augmented"].astype(bool)]
        self.assertEqual(len(synthetic_rows), 1)
        self.assertEqual(str(synthetic_rows.iloc[0]["source_key"]), "0")


if __name__ == "__main__":
    unittest.main()
