from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))

from llm_prompt_experiments import (  # noqa: E402
    LABELS,
    Condition,
    ModelConfig,
    ResponseError,
    append_jsonl,
    build_request,
    build_condition_predictions,
    build_demonstration_pool,
    construct_prompt,
    demonstration_pool_hash,
    evaluate_cache,
    expected_request_count,
    load_jsonl,
    parse_response,
    record_cache_key,
    successful_cache_index,
)


def condition(**overrides) -> Condition:
    values = {
        "key": "test",
        "description": "test condition",
        "phase": "test",
        "include_definitions": True,
        "examples_per_strategy": 0,
        "output_mode": "probability",
        "task_mode": "joint",
        "reasoning_effort": "minimal",
        "temperature": 0.0,
        "n_samples": 1,
    }
    values.update(overrides)
    return Condition.from_mapping(values)


def synthetic_dataset(n_train: int = 40, n_validation: int = 4, n_test: int = 4):
    rows = []
    splits = ("train",) * n_train + ("validation",) * n_validation + ("test",) * n_test
    for index, split in enumerate(splits):
        row = {
            "key": str(index + 1),
            "split": split,
            "SITUATION": f"situation {index}",
            "REAPPRAISAL": f"reappraisal {index}",
        }
        for label_index, label in enumerate(LABELS):
            positive = 5.0 if (index + label_index) % 2 else 0.0
            row[label] = positive / 5.0
            row[f"{label}_positive_votes"] = positive
            row[f"{label}_n_votes"] = 5.0
        rows.append(row)
    return pd.DataFrame(rows)


class PromptExperimentTests(unittest.TestCase):
    def test_probability_and_evidence_parsers(self):
        direct = json.dumps({label: (index + 1) / 10 for index, label in enumerate(LABELS)})
        scores, evidence = parse_response(direct, condition(), None)
        self.assertAlmostEqual(scores["GM"], 0.1)
        self.assertEqual(evidence, {})

        nested_condition = condition(output_mode="probability_with_evidence")
        nested = json.dumps(
            {
                label: {"probability": 0.25, "evidence": f"because {label}"}
                for label in LABELS
            }
        )
        scores, evidence = parse_response(nested, nested_condition, None)
        self.assertEqual(set(scores), set(LABELS))
        self.assertEqual(evidence["H"], "because H")

        wrapped = json.dumps({"response": json.loads(direct)})
        scores, evidence = parse_response(wrapped, condition(), None)
        self.assertAlmostEqual(scores["GM"], 0.1)
        self.assertEqual(evidence, {})

    def test_model_can_omit_unsupported_request_parameters(self):
        model = ModelConfig(
            "m",
            "Model",
            "provider/model",
            {},
            omit_request_parameters=("temperature",),
        )
        request = build_request(model, condition(reasoning_effort="low"), "prompt", 100)
        self.assertNotIn("temperature", request)
        self.assertEqual(request["reasoning"]["effort"], "low")

    def test_binary_parser_requires_zero_or_one(self):
        binary_condition = condition(output_mode="binary")
        valid = json.dumps({label: index % 2 for index, label in enumerate(LABELS)})
        scores, _ = parse_response(valid, binary_condition, None)
        self.assertEqual(set(scores.values()), {0.0, 1.0})
        invalid = json.dumps({label: 0.5 for label in LABELS})
        with self.assertRaises(ResponseError):
            parse_response(invalid, binary_condition, None)

    def test_one_vs_rest_parser(self):
        separate = condition(task_mode="one_vs_rest")
        scores, evidence = parse_response(
            '{"label":"GM","probability":0.72}', separate, "GM"
        )
        self.assertEqual(scores, {"GM": 0.72})
        self.assertEqual(evidence, {})
        with self.assertRaises(ResponseError):
            parse_response('{"label":"PR","probability":0.72}', separate, "GM")

    def test_demonstrations_are_unique_and_nested(self):
        dataset = synthetic_dataset()
        train = dataset[dataset["split"] == "train"]
        pool = build_demonstration_pool(train, 3)
        keys = [entry["key"] for label in LABELS for entry in pool[label]]
        self.assertEqual(len(keys), 24)
        self.assertEqual(len(set(keys)), 24)
        self.assertEqual(pool["GM"][0]["kind"], "positive")
        self.assertEqual(pool["GM"][1]["kind"], "ambiguous")
        self.assertEqual(pool["GM"][2]["kind"], "negative")

        one = condition(examples_per_strategy=1)
        three = condition(key="three", examples_per_strategy=3)
        row = dataset[dataset["split"] == "validation"].iloc[0]
        prompt_one = construct_prompt(row, train, pool, one)
        prompt_three = construct_prompt(row, train, pool, three)
        first_key = pool["GM"][0]["key"]
        first_text = train.loc[train["key"] == first_key, "REAPPRAISAL"].iloc[0]
        self.assertIn(first_text, prompt_one)
        self.assertIn(first_text, prompt_three)
        self.assertEqual(prompt_one.count("DEMONSTRATION FOR"), 8)
        self.assertEqual(prompt_three.count("DEMONSTRATION FOR"), 24)

    def test_prompt_definition_ablation(self):
        dataset = synthetic_dataset()
        train = dataset[dataset["split"] == "train"]
        pool = build_demonstration_pool(train, 1)
        row = dataset[dataset["split"] == "validation"].iloc[0]
        with_definitions = construct_prompt(row, train, pool, condition(), None)
        without_definitions = construct_prompt(
            row,
            train,
            pool,
            condition(key="names", include_definitions=False),
            None,
        )
        self.assertIn("learning opportunity", with_definitions)
        self.assertNotIn("learning opportunity", without_definitions)

    def test_request_counts_and_odd_binary_vote_guard(self):
        self.assertEqual(expected_request_count(10, condition()), 10)
        self.assertEqual(
            expected_request_count(
                10, condition(task_mode="one_vs_rest", n_samples=3)
            ),
            240,
        )
        with self.assertRaises(ValueError):
            condition(output_mode="binary", n_samples=2)

    def test_cache_index_and_probability_aggregation(self):
        dataset = synthetic_dataset(n_validation=1, n_test=1)
        train = dataset[dataset["split"] == "train"]
        pool = build_demonstration_pool(train, 1)
        demo_hash = demonstration_pool_hash(pool)
        cond = condition(n_samples=3, temperature=0.5)
        model = ModelConfig("m", "Model", "provider/model", {})
        prompt_id = cond.prompt_id(demo_hash)
        row = dataset[dataset["split"] == "validation"].iloc[0]
        records = []
        for sample_id, value in enumerate((0.2, 0.4, 0.6)):
            records.append(
                {
                    "requested_model": model.model_id,
                    "prompt_id": prompt_id,
                    "key": row["key"],
                    "target_label": None,
                    "sample_id": sample_id,
                    "scores": {label: value for label in LABELS},
                }
            )
        index = successful_cache_index(records)
        self.assertIn(
            record_cache_key(model.model_id, prompt_id, row["key"], None, 2),
            index,
        )
        predictions, status = build_condition_predictions(
            dataset, records, model, cond, prompt_id, "validation"
        )
        self.assertTrue(status["complete"])
        self.assertAlmostEqual(predictions.iloc[0]["GM_score"], 0.4)
        self.assertAlmostEqual(predictions.iloc[0]["GM_sample_sd"], 0.2)

    def test_evaluation_waits_for_complete_validation_and_test(self):
        dataset = synthetic_dataset(n_validation=2, n_test=2)
        train = dataset[dataset["split"] == "train"]
        pool = build_demonstration_pool(train, 1)
        demo_hash = demonstration_pool_hash(pool)
        cond = condition()
        model = ModelConfig("m", "Model", "provider/model", {})
        prompt_id = cond.prompt_id(demo_hash)
        validation_row = dataset[dataset["split"] == "validation"].iloc[0]
        record = {
            "requested_model": model.model_id,
            "prompt_id": prompt_id,
            "key": validation_row["key"],
            "target_label": None,
            "sample_id": 0,
            "scores": {label: 0.5 for label in LABELS},
        }
        with tempfile.TemporaryDirectory() as directory:
            result = evaluate_cache(
                dataset, [record], [model], [cond], demo_hash, Path(directory)
            )
            self.assertEqual(result["complete_validation_conditions"], 0)
            self.assertEqual(result["complete_test_conditions"], 0)
            self.assertFalse((Path(directory) / "test_summary.csv").exists())

    def test_complete_evaluation_writes_validation_and_test_outputs(self):
        dataset = synthetic_dataset(n_validation=4, n_test=4)
        train = dataset[dataset["split"] == "train"]
        pool = build_demonstration_pool(train, 1)
        demo_hash = demonstration_pool_hash(pool)
        cond = condition()
        model = ModelConfig("m", "Model", "provider/model", {})
        prompt_id = cond.prompt_id(demo_hash)
        records = []
        for _, row in dataset[dataset["split"].isin(["validation", "test"])].iterrows():
            records.append(
                {
                    "requested_model": model.model_id,
                    "resolved_model": "provider/model-build",
                    "prompt_id": prompt_id,
                    "split": row["split"],
                    "key": row["key"],
                    "target_label": None,
                    "sample_id": 0,
                    "scores": {label: float(row[label]) for label in LABELS},
                    "latency_seconds": 0.1,
                    "usage": {"total_tokens": 10},
                }
            )
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory)
            result = evaluate_cache(
                dataset, records, [model], [cond], demo_hash, output
            )
            self.assertEqual(result["complete_validation_conditions"], 1)
            self.assertEqual(result["complete_test_conditions"], 1)
            self.assertTrue((output / "validation_summary.csv").exists())
            self.assertTrue((output / "test_summary.csv").exists())
            self.assertTrue(
                (output / "validation_predictions" / "m__test.csv").exists()
            )

    def test_jsonl_round_trip(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "cache.jsonl"
            append_jsonl(path, {"key": "1", "scores": {"GM": 0.2}})
            self.assertEqual(load_jsonl(path)[0]["key"], "1")


if __name__ == "__main__":
    unittest.main()
