#!/usr/bin/env python3
"""Run staged reappraisal-classification experiments through OpenRouter."""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import Sequence

import pandas as pd

from llm_prompt_experiments import (
    APIError,
    DEFAULT_ENDPOINT,
    LABELS,
    PROMPT_TEMPLATE_VERSION,
    OpenRouterChatClient,
    ResponseError,
    append_jsonl,
    attach_splits,
    build_condition_predictions,
    build_demonstration_pool,
    build_request,
    construct_prompt,
    demonstration_pool_hash,
    discover_project_dir,
    evaluate_cache,
    expected_request_count,
    file_sha256,
    load_jsonl,
    load_plan,
    load_reappraisal_dataset,
    load_split_assignments,
    parse_response,
    record_cache_key,
    save_json,
    successful_cache_index,
    utc_now,
)


PHASES = ("model_screening", "prompt_ablation", "reasoning", "self_consistency")
STAGES = ("dry-run", "smoke", "validation", "test", "evaluate")


def parse_args() -> argparse.Namespace:
    project_dir = discover_project_dir()
    parser = argparse.ArgumentParser(
        description="Run controlled LLM prompt experiments on the frozen seed-42 split."
    )
    parser.add_argument("--project-dir", type=Path, default=project_dir)
    parser.add_argument(
        "--plan",
        type=Path,
        default=project_dir / "Code" / "LLM" / "prompt_experiment_plan.json",
    )
    parser.add_argument(
        "--split-path",
        type=Path,
        default=(
            project_dir
            / "Code"
            / "BERT_models"
            / "experiments"
            / "fixed_split_baselines"
            / "split_seed42"
            / "split_assignments_seed42.csv"
        ),
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=project_dir / "Code" / "LLM" / "outputs" / "prompt_experiments_seed42",
    )
    parser.add_argument("--stage", choices=STAGES, default="dry-run")
    parser.add_argument(
        "--phase",
        choices=(*PHASES, "all"),
        default="model_screening",
    )
    parser.add_argument("--models", nargs="+", help="Model keys from the plan.")
    parser.add_argument("--conditions", nargs="+", help="Condition keys from the plan.")
    parser.add_argument(
        "--allow-test",
        action="store_true",
        help="Required for test calls after complete validation caches exist.",
    )
    parser.add_argument(
        "--max-rows",
        type=int,
        help="Limit rows per model/condition. Smoke defaults to ten validation rows.",
    )
    parser.add_argument("--api-key-env", default="OPENROUTER_API_KEY")
    parser.add_argument("--endpoint", default=DEFAULT_ENDPOINT)
    parser.add_argument("--max-tokens", type=int, default=1200)
    parser.add_argument("--timeout-seconds", type=float, default=180.0)
    parser.add_argument("--max-retries", type=int, default=4)
    parser.add_argument("--retry-base-seconds", type=float, default=1.0)
    parser.add_argument("--request-sleep-seconds", type=float, default=0.25)
    return parser.parse_args()


def select_configs(args, all_models, all_conditions):
    model_keys = set(args.models or [model.key for model in all_models])
    unknown_models = model_keys - {model.key for model in all_models}
    if unknown_models:
        raise ValueError(f"Unknown model keys: {sorted(unknown_models)}")
    models = [model for model in all_models if model.key in model_keys]

    # Explicit condition names are authoritative. This makes the final test
    # command robust even if the caller omits or mistypes the phase grouping.
    phase_conditions = (
        list(all_conditions)
        if args.phase == "all" or args.conditions
        else [condition for condition in all_conditions if condition.phase == args.phase]
    )
    condition_keys = set(args.conditions or [item.key for item in phase_conditions])
    unknown_conditions = condition_keys - {item.key for item in all_conditions}
    if unknown_conditions:
        raise ValueError(f"Unknown condition keys: {sorted(unknown_conditions)}")
    conditions = [item for item in phase_conditions if item.key in condition_keys]
    if not models or not conditions:
        raise ValueError("Selection produced no models or conditions.")
    return models, conditions


def validate_args(args: argparse.Namespace) -> None:
    if args.max_rows is not None and args.max_rows <= 0:
        raise ValueError("--max-rows must be positive.")
    if args.max_tokens <= 0 or args.timeout_seconds <= 0:
        raise ValueError("--max-tokens and --timeout-seconds must be positive.")
    if args.max_retries < 0 or args.request_sleep_seconds < 0:
        raise ValueError("Retry and sleep values cannot be negative.")
    if args.stage == "test":
        if not args.allow_test:
            raise ValueError("Test calls require the explicit --allow-test flag.")
        if not args.models or not args.conditions:
            raise ValueError(
                "Test calls require explicit --models and --conditions selections."
            )


def write_manifest(args, dataset, models, conditions, demo_hash: str) -> None:
    payload = {
        "created_at": utc_now(),
        "prompt_template_version": PROMPT_TEMPLATE_VERSION,
        "plan_path": str(args.plan.resolve()),
        "plan_sha256": file_sha256(args.plan),
        "split_path": str(args.split_path.resolve()),
        "split_sha256": file_sha256(args.split_path),
        "dataset_counts": dataset.groupby("split").size().astype(int).to_dict(),
        "demonstration_pool_sha256": demo_hash,
        "selected_models": [model.__dict__ for model in models],
        "selected_conditions": [condition.__dict__ for condition in conditions],
        "stage": args.stage,
        "phase": args.phase,
        "endpoint": args.endpoint,
    }
    save_json(args.output_dir / "run_manifest.json", payload)


def selected_rows(dataset: pd.DataFrame, split: str, max_rows: int | None) -> pd.DataFrame:
    rows = dataset[dataset["split"] == split].copy()
    if max_rows is not None:
        rows = rows.head(max_rows)
    return rows


def targets_for(condition) -> Sequence[str | None]:
    return LABELS if condition.task_mode == "one_vs_rest" else (None,)


def print_dry_run(
    dataset, train, pool, demo_hash, models, conditions, max_tokens, max_rows
) -> None:
    validation = selected_rows(dataset, "validation", max_rows)
    total = sum(
        expected_request_count(len(validation), condition) * len(models)
        for condition in conditions
    )
    print("Dry run: no API requests were made.")
    print("Selected models:", [model.key for model in models])
    print("Selected conditions:", [condition.key for condition in conditions])
    print("Validation rows per condition:", len(validation))
    print("Maximum uncached requests:", total)
    print("Demonstration pool hash:", demo_hash)

    model = models[0]
    condition = conditions[0]
    row = validation.iloc[0]
    target_label = targets_for(condition)[0]
    prompt = construct_prompt(row, train, pool, condition, target_label)
    request = build_request(model, condition, prompt, max_tokens)
    print("\nFirst request preview:\n")
    print(json.dumps(request, indent=2, ensure_ascii=False))


def require_complete_validation(
    dataset, records, models, conditions, demo_hash: str
) -> None:
    incomplete = []
    for model in models:
        for condition in conditions:
            _, status = build_condition_predictions(
                dataset,
                records,
                model,
                condition,
                condition.prompt_id(demo_hash),
                "validation",
            )
            if not status["complete"]:
                incomplete.append(
                    f"{model.key}/{condition.key}: "
                    f"{status['complete_rows']}/{status['expected_rows']} rows"
                )
    if incomplete:
        raise ValueError(
            "Test scoring is blocked until validation is complete:\n- "
            + "\n- ".join(incomplete)
        )


def run_calls(
    args,
    dataset,
    train,
    pool,
    demo_hash,
    models,
    conditions,
) -> None:
    cache_path = args.output_dir / "raw_responses.jsonl"
    failure_path = args.output_dir / "failures.jsonl"
    records = load_jsonl(cache_path)
    completed = successful_cache_index(records)
    split = "test" if args.stage == "test" else "validation"
    max_rows = args.max_rows
    if args.stage == "smoke" and max_rows is None:
        max_rows = 10
    rows = selected_rows(dataset, split, max_rows)

    api_key = os.getenv(args.api_key_env)
    if not api_key:
        raise ValueError(
            f"Set {args.api_key_env} before making API calls, or use --stage dry-run/evaluate."
        )
    client = OpenRouterChatClient(
        api_key=api_key,
        endpoint=args.endpoint,
        timeout_seconds=args.timeout_seconds,
        max_retries=args.max_retries,
        retry_base_seconds=args.retry_base_seconds,
    )
    try:
        for model in models:
            for condition in conditions:
                prompt_id = condition.prompt_id(demo_hash)
                planned = expected_request_count(len(rows), condition)
                print(
                    f"\n{model.key} | {condition.key} | {split}: "
                    f"up to {planned} requests",
                    flush=True,
                )
                completed_for_condition = 0
                for _, row in rows.iterrows():
                    for sample_id in range(condition.n_samples):
                        for target_label in targets_for(condition):
                            key = record_cache_key(
                                model.model_id,
                                prompt_id,
                                row["key"],
                                target_label,
                                sample_id,
                            )
                            if key in completed:
                                completed_for_condition += 1
                                continue
                            prompt = construct_prompt(
                                row, train, pool, condition, target_label
                            )
                            request = build_request(
                                model, condition, prompt, args.max_tokens
                            )
                            print(
                                f"  key={row['key']} sample={sample_id} "
                                f"label={target_label or 'joint'}",
                                flush=True,
                            )
                            response = None
                            try:
                                response = client.create(request)
                                scores, evidence = parse_response(
                                    response.raw_text, condition, target_label
                                )
                            except (APIError, ResponseError) as exc:
                                append_jsonl(
                                    failure_path,
                                    {
                                        "failed_at": utc_now(),
                                        "key": str(row["key"]),
                                        "split": split,
                                        "requested_model": model.model_id,
                                        "model_key": model.key,
                                        "condition": condition.key,
                                        "prompt_id": prompt_id,
                                        "target_label": target_label,
                                        "sample_id": sample_id,
                                        "error_type": type(exc).__name__,
                                        "error": str(exc),
                                        "raw_response": (
                                            response.raw_response
                                            if response is not None
                                            else None
                                        ),
                                    },
                                )
                                if isinstance(exc, APIError) and exc.status_code in {
                                    400,
                                    401,
                                    402,
                                    403,
                                    404,
                                    422,
                                }:
                                    raise
                                print(f"  failed: {exc}", file=sys.stderr)
                                continue

                            record = {
                                "scored_at": utc_now(),
                                "key": str(row["key"]),
                                "split": split,
                                "requested_model": model.model_id,
                                "model_key": model.key,
                                "resolved_model": response.resolved_model,
                                "condition_recorded": condition.key,
                                "prompt_id": prompt_id,
                                "prompt_template_version": PROMPT_TEMPLATE_VERSION,
                                "target_label": target_label,
                                "sample_id": sample_id,
                                "scores": scores,
                                "evidence": evidence,
                                "finish_reason": response.finish_reason,
                                "usage": response.usage,
                                "latency_seconds": response.latency_seconds,
                                "attempts": response.attempts,
                                "raw_response": response.raw_response,
                            }
                            append_jsonl(cache_path, record)
                            completed[key] = record
                            completed_for_condition += 1
                            if args.request_sleep_seconds:
                                time.sleep(args.request_sleep_seconds)
                print(
                    f"  available after run: {completed_for_condition}/{planned}",
                    flush=True,
                )
    finally:
        client.close()


def main() -> int:
    args = parse_args()
    validate_args(args)
    args.project_dir = args.project_dir.resolve()
    args.plan = args.plan.resolve()
    args.split_path = args.split_path.resolve()
    args.output_dir = args.output_dir.resolve()

    all_models, all_conditions = load_plan(args.plan)
    models, conditions = select_configs(args, all_models, all_conditions)
    dataset = attach_splits(
        load_reappraisal_dataset(args.project_dir / "data"),
        load_split_assignments(args.split_path),
    )
    train = dataset[dataset["split"] == "train"].copy()
    max_examples = max(item.examples_per_strategy for item in all_conditions)
    pool = build_demonstration_pool(train, max_examples)
    demo_hash = demonstration_pool_hash(pool)

    print("Dataset rows:", dataset.groupby("split").size().astype(int).to_dict())
    print("Phase:", args.phase, "Stage:", args.stage)

    dry_run_max = args.max_rows
    if args.stage == "dry-run" and dry_run_max is None:
        dry_run_max = 10
    if args.stage == "dry-run":
        print_dry_run(
            dataset,
            train,
            pool,
            demo_hash,
            models,
            conditions,
            args.max_tokens,
            dry_run_max,
        )
        return 0

    args.output_dir.mkdir(parents=True, exist_ok=True)
    write_manifest(args, dataset, models, conditions, demo_hash)
    cache_path = args.output_dir / "raw_responses.jsonl"

    if args.stage == "test":
        require_complete_validation(
            dataset,
            load_jsonl(cache_path),
            models,
            conditions,
            demo_hash,
        )

    if args.stage in {"smoke", "validation", "test"}:
        run_calls(
            args,
            dataset,
            train,
            pool,
            demo_hash,
            models,
            conditions,
        )

    # Evaluate every planned condition so a single summary tracks progress
    # across phases, including prompt-equivalent conditions that share calls.
    result = evaluate_cache(
        dataset,
        load_jsonl(cache_path),
        all_models,
        all_conditions,
        demo_hash,
        args.output_dir,
    )
    print(json.dumps(result, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (ValueError, FileNotFoundError, APIError, ResponseError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        raise SystemExit(2)
