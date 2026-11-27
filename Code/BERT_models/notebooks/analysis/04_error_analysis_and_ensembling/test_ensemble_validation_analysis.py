"""Tests for the error-analysis and ensembling utilities."""

import unittest

import numpy as np
import pandas as pd

from ensemble_validation_analysis import (
    pairwise_error_dependence,
    strict_majority_targets,
    strict_majority_vote,
    tune_score_thresholds,
    tune_vote_threshold,
)


class EnsembleValidationAnalysisTests(unittest.TestCase):
    def test_strict_majority_uses_each_items_vote_count(self):
        frame = pd.DataFrame(
            {
                "GM_positive_votes": [3, 2, 2, 1],
                "GM_n_votes": [5, 4, 3, 2],
            }
        )
        result = strict_majority_targets(frame, labels=["GM"])
        self.assertEqual(result["GM"].tolist(), [1, 0, 1, 0])

    def test_soft_fallback_uses_strict_half_not_fixed_point_six(self):
        frame = pd.DataFrame({"GM": [0.51, 0.50, 0.49]})
        result = strict_majority_targets(frame, labels=["GM"])
        self.assertEqual(result["GM"].tolist(), [1, 0, 0])

    def test_threshold_tuning_uses_validation_f1(self):
        targets = np.array([[0], [0], [1], [1]])
        scores = np.array([[0.10], [0.30], [0.40], [0.90]])
        thresholds, details = tune_score_thresholds(
            targets,
            scores,
            labels=["GM"],
            grid=[0.3, 0.4, 0.5],
        )
        self.assertEqual(thresholds["GM"], 0.4)
        self.assertEqual(details.loc[0, "validation_majority_f1"], 1.0)

    def test_strict_majority_vote_for_even_member_count_rejects_tie(self):
        members = np.array([[[1]], [[1]], [[0]], [[0]]])
        self.assertEqual(strict_majority_vote(members).item(), 0)

    def test_vote_threshold_is_selected_on_validation_macro_f1(self):
        targets = np.array([[0], [1], [1]])
        members = np.array(
            [
                [[1], [1], [1]],
                [[0], [1], [0]],
                [[0], [0], [1]],
            ]
        )
        selected, table = tune_vote_threshold(targets, members)
        self.assertEqual(selected, 2)
        self.assertTrue(table.loc[table["min_votes"] == 2, "selected_on_validation"].item())

    def test_error_dependence_detects_identical_errors(self):
        targets = np.array([[0], [0], [1], [1]])
        member = np.array([[0], [1], [1], [0]])
        overall, by_label = pairwise_error_dependence(
            targets,
            np.stack([member, member]),
            member_names=["seed_1", "seed_2"],
            labels=["GM"],
        )
        self.assertAlmostEqual(overall.loc[0, "error_phi"], 1.0)
        self.assertAlmostEqual(overall.loc[0, "prediction_disagreement"], 0.0)
        self.assertAlmostEqual(by_label.loc[0, "double_fault"], 0.5)


if __name__ == "__main__":
    unittest.main()
