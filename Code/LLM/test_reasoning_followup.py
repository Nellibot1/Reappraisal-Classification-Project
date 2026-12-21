import argparse
import sys
import tempfile
import unittest
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))

from analyze_reasoning_followup import LABELS, analyze


class ReasoningFollowupAnalysisTests(unittest.TestCase):
    def setUp(self):
        self.tempdir = tempfile.TemporaryDirectory()
        self.output_dir = Path(self.tempdir.name)
        (self.output_dir / "validation_predictions").mkdir()

        summary_rows = []
        for model in ("claude_opus_5", "claude_fable_5"):
            for condition, mae in (("r_low", 0.20), ("r_high", 0.10)):
                summary_rows.append(
                    {
                        "model_key": model,
                        "model_name": model,
                        "condition": condition,
                        "macro_mae": mae,
                        "macro_rmse": mae + 0.05,
                        "mean_pearson": 0.5,
                        "mean_brier": 0.1,
                        "soft_bce": 0.4,
                        "macro_f1": 0.6,
                        "median_latency_seconds": 1.0,
                        "usage_cost": 0.5,
                    }
                )
        pd.DataFrame(summary_rows).to_csv(
            self.output_dir / "validation_summary.csv", index=False
        )

        for model in ("claude_opus_5", "claude_fable_5"):
            for condition, prediction in (("r_low", 0.4), ("r_high", 0.1)):
                rows = []
                for key in range(10):
                    row = {"key": key}
                    for label in LABELS:
                        row[label] = 0.0
                        row[f"{label}_score"] = prediction
                    rows.append(row)
                pd.DataFrame(rows).to_csv(
                    self.output_dir
                    / "validation_predictions"
                    / f"{model}__{condition}.csv",
                    index=False,
                )

    def tearDown(self):
        self.tempdir.cleanup()

    def test_analysis_selects_high_only_for_reliable_mae_improvement(self):
        args = argparse.Namespace(
            output_dir=self.output_dir,
            models=["claude_opus_5", "claude_fable_5"],
            bootstrap_samples=1_000,
            bootstrap_seed=42,
        )
        table, metadata = analyze(args)

        self.assertEqual(len(table), 2)
        self.assertTrue((table["high_minus_low_macro_mae"] < 0).all())
        self.assertTrue((table["mae_delta_ci_97_5"] < 0).all())
        self.assertTrue((table["recommendation"] == "select_high").all())
        self.assertFalse(metadata["test_split_used"])


if __name__ == "__main__":
    unittest.main()
