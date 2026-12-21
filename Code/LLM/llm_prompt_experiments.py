"""Utilities for controlled LLM prompting experiments.

The experiment treats reappraisal annotation as eight-label soft classification.
Prompts may request all labels jointly or one label at a time, with direct
probabilities, hard decisions, or probabilities plus short evidence.  Raw API
responses are cached independently of evaluation so repeated/self-consistent
predictions can be aggregated without paying for the same call twice.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable, Iterable, Mapping, Sequence

import numpy as np
import pandas as pd
import requests
from scipy.stats import pearsonr, spearmanr
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    f1_score,
    hamming_loss,
    mean_absolute_error,
    mean_squared_error,
)


LABELS = ("GM", "PR", "A", "EJ", "N", "UC", "V", "H")
LABEL_NAMES = {
    "GM": "growth mindset",
    "PR": "positive repurposing",
    "A": "aberration",
    "EJ": "external justification",
    "N": "normalizing",
    "UC": "unwarranted conclusions",
    "V": "validation",
    "H": "humor",
}
LABEL_DEFINITIONS = {
    "GM": "understanding the situation as a learning opportunity",
    "PR": "reevaluating the intentions of the other person or people involved",
    "A": "thinking of the situation as an exception rather than the norm",
    "EJ": "understanding that the cause may lie outside a person's control",
    "N": "understanding that the situation is normal and advantageous",
    "UC": "questioning a person's conclusions drawn from the situation",
    "V": "validating a person's perception of the situation",
    "H": "giving the situation a humorous twist",
}

PROMPT_TEMPLATE_VERSION = "reappraisal-prompt-experiments-v1"
DEFAULT_ENDPOINT = "https://openrouter.ai/api/v1/chat/completions"


class ExperimentError(RuntimeError):
    """Base exception for the prompting experiment."""


class APIError(ExperimentError):
    """Raised when an API request fails."""

    def __init__(self, status_code: int | None, message: str):
        self.status_code = status_code
        super().__init__(message)


class ResponseError(ExperimentError):
    """Raised when a model response cannot be interpreted safely."""


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def canonical_key(value: object) -> str:
    if isinstance(value, (int, np.integer)):
        return str(int(value))
    if isinstance(value, (float, np.floating)) and math.isfinite(float(value)):
        if float(value).is_integer():
            return str(int(value))
    text = str(value).strip()
    if text.endswith(".0") and text[:-2].lstrip("-").isdigit():
        return text[:-2]
    return text


def discover_project_dir() -> Path:
    configured = os.getenv("REAPPRAISAL_PROJECT_DIR")
    candidates: list[Path] = []
    if configured:
        candidates.append(Path(configured).expanduser())
    candidates.extend((Path.cwd(), *Path.cwd().parents))
    script_path = Path(__file__).resolve()
    candidates.extend((script_path.parent, *script_path.parents))
    for candidate in candidates:
        if (candidate / "data" / "annotate-lime.csv").exists():
            return candidate.resolve()
    raise FileNotFoundError(
        "Could not locate the project root containing data/annotate-lime.csv."
    )


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def stable_hash(value: object) -> str:
    encoded = json.dumps(
        value, sort_keys=True, ensure_ascii=False, separators=(",", ":")
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def save_json(path: Path, payload: Mapping[str, object]) -> None:
    def clean(value: object) -> object:
        if isinstance(value, Mapping):
            return {str(key): clean(item) for key, item in value.items()}
        if isinstance(value, (list, tuple)):
            return [clean(item) for item in value]
        if isinstance(value, Path):
            return str(value)
        if isinstance(value, (np.integer, np.floating)):
            value = value.item()
        if isinstance(value, float) and not math.isfinite(value):
            return None
        return value

    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(clean(payload), indent=2, ensure_ascii=False, allow_nan=False),
        encoding="utf-8",
    )


def append_jsonl(path: Path, payload: Mapping[str, object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(payload, ensure_ascii=False, sort_keys=True) + "\n")
        handle.flush()
        os.fsync(handle.fileno())


def load_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    records: list[dict] = []
    with path.open(encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSON in {path} line {line_number}.") from exc
            if not isinstance(record, dict):
                raise ValueError(f"Expected an object in {path} line {line_number}.")
            records.append(record)
    return records


def load_reappraisal_dataset(data_dir: Path) -> pd.DataFrame:
    texts = pd.read_csv(data_dir / "annotate-lime.csv")
    required = {"key", "SITUATION", "REAPPRAISAL"}
    missing = required - set(texts.columns)
    if missing:
        raise ValueError(f"Text table is missing columns: {sorted(missing)}")
    result = texts[["key", "SITUATION", "REAPPRAISAL"]].copy()
    result["key"] = result["key"].map(canonical_key)
    if result["key"].duplicated().any():
        raise ValueError("The text table contains duplicate keys.")

    for label in LABELS:
        path = data_dir / f"annotations-only-[{label}].csv"
        annotations = pd.read_csv(path, sep=";").apply(pd.to_numeric, errors="coerce")
        if annotations.shape[1] != len(result):
            raise ValueError(
                f"{path.name} contains {annotations.shape[1]} items; expected {len(result)}."
            )
        positive = annotations.sum(axis=0).to_numpy(dtype=float)
        total = annotations.count(axis=0).to_numpy(dtype=float)
        if np.any(total <= 0) or np.any(positive < 0) or np.any(positive > total):
            raise ValueError(f"Invalid vote counts in {path.name}.")
        result[label] = positive / total
        result[f"{label}_positive_votes"] = positive
        result[f"{label}_n_votes"] = total
    return result.reset_index(drop=True)


def load_split_assignments(path: Path) -> pd.DataFrame:
    assignments = pd.read_csv(path)
    missing = {"key", "split"} - set(assignments.columns)
    if missing:
        raise ValueError(f"Split table is missing columns: {sorted(missing)}")
    assignments = assignments[["key", "split"]].copy()
    assignments["key"] = assignments["key"].map(canonical_key)
    assignments["split"] = assignments["split"].astype(str).str.strip().str.lower()
    if assignments["key"].duplicated().any():
        raise ValueError("Split assignment table contains duplicate keys.")
    unexpected = set(assignments["split"]) - {"train", "validation", "test"}
    if unexpected:
        raise ValueError(f"Unexpected split names: {sorted(unexpected)}")
    return assignments


def attach_splits(dataset: pd.DataFrame, assignments: pd.DataFrame) -> pd.DataFrame:
    merged = dataset.merge(assignments, on="key", how="left", validate="one_to_one")
    if merged["split"].isna().any():
        missing = merged.loc[merged["split"].isna(), "key"].tolist()[:10]
        raise ValueError(f"Dataset keys missing from split assignments: {missing}")
    extra = set(assignments["key"]) - set(dataset["key"])
    if extra:
        raise ValueError(f"Split assignments contain unknown keys: {sorted(extra)[:10]}")
    return merged


def majority_truth(frame: pd.DataFrame, label: str) -> np.ndarray:
    positive = frame[f"{label}_positive_votes"].to_numpy(dtype=float)
    total = frame[f"{label}_n_votes"].to_numpy(dtype=float)
    return (positive > total / 2.0).astype(int)


@dataclass(frozen=True)
class ModelConfig:
    key: str
    name: str
    model_id: str
    extra_request: Mapping[str, object]
    omit_request_parameters: tuple[str, ...] = ()

    @classmethod
    def from_mapping(cls, value: Mapping[str, object]) -> "ModelConfig":
        required = ("key", "name", "model_id")
        missing = [name for name in required if not str(value.get(name, "")).strip()]
        if missing:
            raise ValueError(f"Model configuration is missing: {missing}")
        extra = value.get("extra_request", {})
        if not isinstance(extra, Mapping):
            raise ValueError("model.extra_request must be an object.")
        omitted = value.get("omit_request_parameters", [])
        if not isinstance(omitted, list) or not all(
            isinstance(name, str) and name for name in omitted
        ):
            raise ValueError("model.omit_request_parameters must be a list of names.")
        return cls(
            key=str(value["key"]),
            name=str(value["name"]),
            model_id=str(value["model_id"]),
            extra_request=dict(extra),
            omit_request_parameters=tuple(omitted),
        )


@dataclass(frozen=True)
class Condition:
    key: str
    description: str
    phase: str
    include_definitions: bool
    examples_per_strategy: int
    output_mode: str
    task_mode: str
    reasoning_effort: str
    temperature: float
    n_samples: int

    @classmethod
    def from_mapping(cls, value: Mapping[str, object]) -> "Condition":
        condition = cls(
            key=str(value.get("key", "")),
            description=str(value.get("description", "")),
            phase=str(value.get("phase", "")),
            include_definitions=bool(value.get("include_definitions", True)),
            examples_per_strategy=int(value.get("examples_per_strategy", 0)),
            output_mode=str(value.get("output_mode", "probability")),
            task_mode=str(value.get("task_mode", "joint")),
            reasoning_effort=str(value.get("reasoning_effort", "minimal")),
            temperature=float(value.get("temperature", 0.0)),
            n_samples=int(value.get("n_samples", 1)),
        )
        condition.validate()
        return condition

    def validate(self) -> None:
        if not self.key or not self.description or not self.phase:
            raise ValueError("Every condition needs key, description, and phase.")
        if self.examples_per_strategy < 0:
            raise ValueError(f"{self.key}: examples_per_strategy cannot be negative.")
        if self.output_mode not in {
            "probability",
            "binary",
            "probability_with_evidence",
        }:
            raise ValueError(f"{self.key}: unsupported output_mode {self.output_mode!r}.")
        if self.task_mode not in {"joint", "one_vs_rest"}:
            raise ValueError(f"{self.key}: unsupported task_mode {self.task_mode!r}.")
        if self.reasoning_effort not in {"minimal", "low", "medium", "high"}:
            raise ValueError(
                f"{self.key}: unsupported reasoning_effort {self.reasoning_effort!r}."
            )
        if self.temperature < 0:
            raise ValueError(f"{self.key}: temperature cannot be negative.")
        if self.n_samples <= 0:
            raise ValueError(f"{self.key}: n_samples must be positive.")
        if self.output_mode == "binary" and self.n_samples > 1 and self.n_samples % 2 == 0:
            raise ValueError(f"{self.key}: hard-vote sample counts must be odd.")

    def prompt_id(self, demonstration_hash: str) -> str:
        prompt_factors = {
            "template_version": PROMPT_TEMPLATE_VERSION,
            "demonstration_hash": demonstration_hash,
            "include_definitions": self.include_definitions,
            "examples_per_strategy": self.examples_per_strategy,
            "output_mode": self.output_mode,
            "task_mode": self.task_mode,
            "reasoning_effort": self.reasoning_effort,
            "temperature": self.temperature,
        }
        return stable_hash(prompt_factors)[:20]


def load_plan(path: Path) -> tuple[list[ModelConfig], list[Condition]]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, Mapping):
        raise ValueError("Experiment plan must be a JSON object.")
    models = [ModelConfig.from_mapping(value) for value in payload.get("models", [])]
    conditions = [
        Condition.from_mapping(value) for value in payload.get("conditions", [])
    ]
    if not models or not conditions:
        raise ValueError("Experiment plan must include models and conditions.")
    if len({model.key for model in models}) != len(models):
        raise ValueError("Model keys must be unique.")
    if len({condition.key for condition in conditions}) != len(conditions):
        raise ValueError("Condition keys must be unique.")
    return models, conditions


def _rank_candidates(train: pd.DataFrame, label: str, kind: str) -> pd.DataFrame:
    candidates = train.copy()
    candidates["_key_sort"] = candidates["key"].map(str)
    candidates["_other_sum"] = candidates[[item for item in LABELS if item != label]].sum(
        axis=1
    )
    if kind == "positive":
        return candidates.sort_values(
            [label, "_other_sum", "_key_sort"], ascending=[False, True, True]
        )
    if kind == "ambiguous":
        candidates["_distance"] = (candidates[label] - 0.5).abs()
        return candidates.sort_values(
            ["_distance", "_other_sum", "_key_sort"], ascending=[True, True, True]
        )
    if kind == "negative":
        return candidates.sort_values(
            [label, "_other_sum", "_key_sort"], ascending=[True, True, True]
        )
    raise ValueError(f"Unknown demonstration kind: {kind}")


def build_demonstration_pool(
    train: pd.DataFrame, max_examples_per_strategy: int
) -> dict[str, list[dict[str, str]]]:
    """Select deterministic, unique and nested demonstrations.

    The first demonstration for every strategy is a clear positive.  The next
    two are an ambiguous and a negative example.  Further requested examples
    cycle through these ranking rules while keeping source rows unique.
    """

    if max_examples_per_strategy < 0:
        raise ValueError("max_examples_per_strategy cannot be negative.")
    pool = {label: [] for label in LABELS}
    used: set[str] = set()
    kinds = ("positive", "ambiguous", "negative")
    for round_index in range(max_examples_per_strategy):
        kind = kinds[min(round_index, len(kinds) - 1)]
        for label in LABELS:
            candidates = _rank_candidates(train, label, kind)
            chosen = None
            for _, row in candidates.iterrows():
                key = canonical_key(row["key"])
                if key not in used:
                    chosen = key
                    break
            if chosen is None:
                raise ValueError("Not enough unique training rows for demonstrations.")
            used.add(chosen)
            pool[label].append({"key": chosen, "kind": kind})
    return pool


def demonstration_pool_hash(pool: Mapping[str, Sequence[Mapping[str, str]]]) -> str:
    return stable_hash(pool)


def _strategy_block(include_definitions: bool, target_label: str | None) -> str:
    selected = (target_label,) if target_label else LABELS
    lines = []
    for label in selected:
        if include_definitions:
            lines.append(f"{label}: {LABEL_NAMES[label]} — {LABEL_DEFINITIONS[label]}.")
        else:
            lines.append(f"{label}: {LABEL_NAMES[label]}.")
    return "\n".join(lines)


def _output_instructions(condition: Condition, target_label: str | None) -> str:
    if target_label is None:
        if condition.output_mode == "probability":
            schema = {label: 0.0 for label in LABELS}
            meaning = (
                "Return eight independent probabilities in [0, 1]. Each is the "
                "probability that a trained annotator would mark the strategy present."
            )
        elif condition.output_mode == "binary":
            schema = {label: 0 for label in LABELS}
            meaning = "Return eight independent hard decisions, each exactly 0 or 1."
        else:
            schema = {
                label: {"probability": 0.0, "evidence": "short text evidence"}
                for label in LABELS
            }
            meaning = (
                "Return eight independent probabilities in [0, 1] and one short "
                "evidence statement for each. Do not provide hidden chain-of-thought."
            )
    else:
        if condition.output_mode == "probability":
            schema = {"label": target_label, "probability": 0.0}
            meaning = (
                f"Return the probability in [0, 1] that a trained annotator would "
                f"mark {target_label} as present."
            )
        elif condition.output_mode == "binary":
            schema = {"label": target_label, "present": 0}
            meaning = f"Return a hard decision for {target_label}, exactly 0 or 1."
        else:
            schema = {
                "label": target_label,
                "probability": 0.0,
                "evidence": "short text evidence",
            }
            meaning = (
                f"Return the probability in [0, 1] that {target_label} is present "
                "and one short evidence statement. Do not provide hidden chain-of-thought."
            )
    return (
        f"{meaning}\nThe strategies are not mutually exclusive and probabilities must not "
        f"be forced to sum to 1.\nReturn only valid JSON with this shape:\n"
        f"{json.dumps(schema, ensure_ascii=False)}"
    )


def _demo_output(row: Mapping[str, object], condition: Condition, label: str | None) -> str:
    if label is None:
        if condition.output_mode == "binary":
            value = {
                item: int(
                    float(row[f"{item}_positive_votes"])
                    > float(row[f"{item}_n_votes"]) / 2.0
                )
                for item in LABELS
            }
        else:
            value = {item: round(float(row[item]), 2) for item in LABELS}
    elif condition.output_mode == "binary":
        value = {
            "label": label,
            "present": int(
                float(row[f"{label}_positive_votes"])
                > float(row[f"{label}_n_votes"]) / 2.0
            ),
        }
    else:
        value = {"label": label, "probability": round(float(row[label]), 2)}
    return json.dumps(value, ensure_ascii=False)


def build_demonstration_block(
    train: pd.DataFrame,
    pool: Mapping[str, Sequence[Mapping[str, str]]],
    condition: Condition,
    target_label: str | None,
) -> str:
    count = condition.examples_per_strategy
    if count == 0:
        return ""
    rows_by_key = {canonical_key(row["key"]): row for _, row in train.iterrows()}
    entries: list[tuple[str, Mapping[str, str]]] = []
    if target_label is None:
        for round_index in range(count):
            for label in LABELS:
                entries.append((label, pool[label][round_index]))
    else:
        entries = [(target_label, item) for item in pool[target_label][:count]]

    examples = []
    for selected_label, entry in entries:
        row = rows_by_key[canonical_key(entry["key"])]
        output = _demo_output(
            row, condition, target_label if target_label is not None else None
        )
        examples.append(
            f"DEMONSTRATION FOR {selected_label} ({entry['kind']}):\n"
            f"SITUATION: {row['SITUATION']}\n"
            f"REAPPRAISAL: {row['REAPPRAISAL']}\n"
            f"HUMAN ANNOTATION: {output}"
        )
    return "\n\n".join(examples)


def construct_prompt(
    row: Mapping[str, object],
    train: pd.DataFrame,
    pool: Mapping[str, Sequence[Mapping[str, str]]],
    condition: Condition,
    target_label: str | None = None,
) -> str:
    if condition.task_mode == "joint" and target_label is not None:
        raise ValueError("Joint prompts cannot specify target_label.")
    if condition.task_mode == "one_vs_rest" and target_label not in LABELS:
        raise ValueError("One-vs-rest prompts require a valid target_label.")

    parts = [
        "You are annotating cognitive reappraisals for psychological research. "
        "Judge the reappraisal in relation to the situation. Do not judge whether "
        "the response is good advice.",
        "STRATEGIES:\n" + _strategy_block(condition.include_definitions, target_label),
        _output_instructions(condition, target_label),
    ]
    demonstrations = build_demonstration_block(
        train, pool, condition, target_label
    )
    if demonstrations:
        parts.append(
            "TRAINING-SPLIT DEMONSTRATIONS:\n" + demonstrations
        )
    parts.append(
        "ITEM TO ANNOTATE:\n"
        f"SITUATION: {row['SITUATION']}\n"
        f"REAPPRAISAL: {row['REAPPRAISAL']}\n"
        "Return only the requested JSON object."
    )
    return "\n\n".join(parts)


def build_request(
    model: ModelConfig,
    condition: Condition,
    prompt: str,
    max_tokens: int,
) -> dict[str, object]:
    request: dict[str, object] = {
        "model": model.model_id,
        "messages": [
            {
                "role": "system",
                "content": "You are a careful psychological text annotation assistant.",
            },
            {"role": "user", "content": prompt},
        ],
        "temperature": condition.temperature,
        "max_tokens": max_tokens,
        "response_format": {"type": "json_object"},
        "provider": {"allow_fallbacks": False},
        "reasoning": {"effort": condition.reasoning_effort, "exclude": True},
    }
    request.update(model.extra_request)
    for parameter in model.omit_request_parameters:
        request.pop(parameter, None)
    return request


def _extract_json_object(raw_text: object) -> Mapping[str, object]:
    text = "" if raw_text is None else str(raw_text).strip()
    text = re.sub(
        r"^```(?:json)?\s*|\s*```$", "", text, flags=re.IGNORECASE | re.DOTALL
    ).strip()
    if not text:
        raise ResponseError("The model returned an empty response.")
    try:
        value = json.loads(text)
    except json.JSONDecodeError:
        match = re.search(r"\{.*\}", text, flags=re.DOTALL)
        if not match:
            raise ResponseError(f"Response does not contain a JSON object: {text[:500]!r}")
        try:
            value = json.loads(match.group(0))
        except json.JSONDecodeError as exc:
            raise ResponseError(f"Invalid response JSON: {text[:500]!r}") from exc
    if not isinstance(value, Mapping):
        raise ResponseError("Response JSON must be an object.")
    # Some OpenRouter models honor JSON mode by wrapping the requested object
    # inside a generic top-level `response` field. Accept that harmless wrapper
    # while keeping the downstream schema checks strict.
    if set(value) == {"response"} and isinstance(value["response"], Mapping):
        value = value["response"]
    return value


def _numeric_score(value: object, binary: bool) -> float:
    if isinstance(value, bool):
        score = float(value)
    elif isinstance(value, (int, float)) and math.isfinite(float(value)):
        score = float(value)
    else:
        raise ResponseError(f"Invalid score value: {value!r}")
    if not 0.0 <= score <= 1.0:
        raise ResponseError(f"Score {score!r} is outside [0, 1].")
    if binary and score not in {0.0, 1.0}:
        raise ResponseError(f"Binary output must be exactly 0 or 1, got {score!r}.")
    return score


def parse_response(
    raw_text: object, condition: Condition, target_label: str | None
) -> tuple[dict[str, float], dict[str, str]]:
    value = _extract_json_object(raw_text)
    binary = condition.output_mode == "binary"
    evidence: dict[str, str] = {}
    scores: dict[str, float] = {}

    if target_label is None:
        for label in LABELS:
            if label not in value:
                raise ResponseError(f"Joint response is missing label {label}.")
            item = value[label]
            if isinstance(item, Mapping):
                field = "present" if binary else "probability"
                if field not in item:
                    raise ResponseError(f"Response for {label} is missing {field}.")
                score_value = item[field]
                if "evidence" in item:
                    evidence[label] = str(item["evidence"])
            else:
                score_value = item
            scores[label] = _numeric_score(score_value, binary)
    else:
        if target_label in value:
            item = value[target_label]
            if isinstance(item, Mapping):
                field = "present" if binary else "probability"
                score_value = item.get(field)
                if "evidence" in item:
                    evidence[target_label] = str(item["evidence"])
            else:
                score_value = item
        else:
            field = "present" if binary else "probability"
            if field not in value:
                raise ResponseError(
                    f"One-vs-rest response is missing {field} for {target_label}."
                )
            response_label = value.get("label", target_label)
            if str(response_label) != target_label:
                raise ResponseError(
                    f"Expected label {target_label}, received {response_label!r}."
                )
            score_value = value[field]
            if "evidence" in value:
                evidence[target_label] = str(value["evidence"])
        scores[target_label] = _numeric_score(score_value, binary)
    return scores, evidence


@dataclass(frozen=True)
class ChatResult:
    raw_text: str
    resolved_model: str | None
    finish_reason: str | None
    usage: dict[str, object]
    latency_seconds: float
    attempts: int
    raw_response: dict[str, object]


class OpenRouterChatClient:
    def __init__(
        self,
        api_key: str,
        endpoint: str = DEFAULT_ENDPOINT,
        timeout_seconds: float = 120.0,
        max_retries: int = 4,
        retry_base_seconds: float = 1.0,
        session: requests.Session | None = None,
        sleep: Callable[[float], None] = time.sleep,
    ):
        if not api_key.strip():
            raise ValueError("API key cannot be empty.")
        self.endpoint = endpoint
        self.timeout_seconds = timeout_seconds
        self.max_retries = max_retries
        self.retry_base_seconds = retry_base_seconds
        self.session = session or requests.Session()
        self.sleep = sleep
        self.headers = {
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
            "X-Title": "Reappraisal Prompt Experiments",
        }

    def create(self, payload: Mapping[str, object]) -> ChatResult:
        for attempt in range(1, self.max_retries + 2):
            started = time.perf_counter()
            try:
                response = self.session.post(
                    self.endpoint,
                    headers=self.headers,
                    json=dict(payload),
                    timeout=self.timeout_seconds,
                )
            except requests.RequestException as exc:
                if attempt > self.max_retries:
                    raise APIError(None, f"OpenRouter request failed: {exc}") from exc
                self.sleep(self.retry_base_seconds * (2 ** (attempt - 1)))
                continue

            latency = time.perf_counter() - started
            if 200 <= response.status_code < 300:
                try:
                    data = response.json()
                except ValueError as exc:
                    raise ResponseError("OpenRouter returned invalid JSON.") from exc
                if not isinstance(data, dict):
                    raise ResponseError("OpenRouter response must be an object.")
                choices = data.get("choices")
                if not isinstance(choices, list) or not choices:
                    raise ResponseError("OpenRouter response has no choices.")
                choice = choices[0]
                if not isinstance(choice, Mapping):
                    raise ResponseError("OpenRouter choice is invalid.")
                message = choice.get("message")
                if not isinstance(message, Mapping):
                    raise ResponseError("OpenRouter choice has no message.")
                content = message.get("content", "")
                if isinstance(content, list):
                    content = "".join(
                        str(part.get("text", ""))
                        for part in content
                        if isinstance(part, Mapping)
                    )
                usage = data.get("usage", {})
                if not isinstance(usage, Mapping):
                    usage = {}
                return ChatResult(
                    raw_text=str(content or ""),
                    resolved_model=(str(data["model"]) if data.get("model") else None),
                    finish_reason=(
                        str(choice["finish_reason"])
                        if choice.get("finish_reason") is not None
                        else None
                    ),
                    usage=dict(usage),
                    latency_seconds=latency,
                    attempts=attempt,
                    raw_response=data,
                )

            body = response.text[:2000]
            retryable = response.status_code == 429 or response.status_code >= 500
            error = APIError(
                response.status_code,
                f"OpenRouter returned HTTP {response.status_code}: {body}",
            )
            if not retryable or attempt > self.max_retries:
                raise error
            retry_after = response.headers.get("Retry-After")
            try:
                delay = float(retry_after) if retry_after is not None else None
            except ValueError:
                delay = None
            if delay is None:
                delay = self.retry_base_seconds * (2 ** (attempt - 1))
            self.sleep(max(0.0, delay))
        raise APIError(None, "OpenRouter request failed.")

    def close(self) -> None:
        self.session.close()


def record_cache_key(
    requested_model: str,
    prompt_id: str,
    key: object,
    target_label: str | None,
    sample_id: int,
) -> tuple[str, str, str, str, int]:
    return (
        requested_model,
        prompt_id,
        canonical_key(key),
        target_label or "__joint__",
        int(sample_id),
    )


def successful_cache_index(records: Iterable[Mapping[str, object]]) -> dict[tuple, dict]:
    index: dict[tuple, dict] = {}
    for raw_record in records:
        record = dict(raw_record)
        scores = record.get("scores")
        if not isinstance(scores, Mapping) or not scores:
            continue
        cache_key = record_cache_key(
            str(record.get("requested_model", "")),
            str(record.get("prompt_id", "")),
            record.get("key"),
            (
                str(record["target_label"])
                if record.get("target_label") not in (None, "__joint__")
                else None
            ),
            int(record.get("sample_id", 0)),
        )
        index[cache_key] = record
    return index


def expected_request_count(n_rows: int, condition: Condition) -> int:
    labels_per_item = len(LABELS) if condition.task_mode == "one_vs_rest" else 1
    return int(n_rows * labels_per_item * condition.n_samples)


def build_condition_predictions(
    dataset: pd.DataFrame,
    records: Sequence[Mapping[str, object]],
    model: ModelConfig,
    condition: Condition,
    prompt_id: str,
    split: str,
) -> tuple[pd.DataFrame, dict[str, object]]:
    rows = dataset[dataset["split"] == split].copy()
    index = successful_cache_index(records)
    predictions: list[dict[str, object]] = []
    available_requests = 0

    for _, row in rows.iterrows():
        per_label = {label: [] for label in LABELS}
        complete = True
        for sample_id in range(condition.n_samples):
            if condition.task_mode == "joint":
                cache_key = record_cache_key(
                    model.model_id, prompt_id, row["key"], None, sample_id
                )
                record = index.get(cache_key)
                if record is None:
                    complete = False
                    continue
                available_requests += 1
                scores = record["scores"]
                if any(label not in scores for label in LABELS):
                    complete = False
                    continue
                for label in LABELS:
                    per_label[label].append(float(scores[label]))
            else:
                for label in LABELS:
                    cache_key = record_cache_key(
                        model.model_id, prompt_id, row["key"], label, sample_id
                    )
                    record = index.get(cache_key)
                    if record is None:
                        complete = False
                        continue
                    available_requests += 1
                    scores = record["scores"]
                    if label not in scores:
                        complete = False
                        continue
                    per_label[label].append(float(scores[label]))
        if complete and all(
            len(per_label[label]) == condition.n_samples for label in LABELS
        ):
            prediction: dict[str, object] = {"key": canonical_key(row["key"])}
            for label in LABELS:
                values = np.asarray(per_label[label], dtype=float)
                if condition.output_mode == "binary":
                    prediction[f"{label}_score"] = float(values.mean())
                    prediction[f"{label}_hard_vote"] = int(values.sum() > len(values) / 2)
                else:
                    prediction[f"{label}_score"] = float(values.mean())
                prediction[f"{label}_sample_sd"] = (
                    float(values.std(ddof=1)) if len(values) > 1 else 0.0
                )
            predictions.append(prediction)

    prediction_frame = pd.DataFrame(predictions)
    if not prediction_frame.empty:
        truth_columns = ["key", *LABELS]
        for label in LABELS:
            truth_columns.extend(
                [f"{label}_positive_votes", f"{label}_n_votes"]
            )
        prediction_frame = rows[truth_columns].merge(
            prediction_frame, on="key", how="inner", validate="one_to_one"
        )

    expected_requests = expected_request_count(len(rows), condition)
    status = {
        "model_key": model.key,
        "model_id": model.model_id,
        "condition": condition.key,
        "phase": condition.phase,
        "split": split,
        "expected_rows": int(len(rows)),
        "complete_rows": int(len(prediction_frame)),
        "expected_requests": expected_requests,
        "available_requests": int(available_requests),
        "complete": len(prediction_frame) == len(rows),
    }
    return prediction_frame, status


def safe_correlation(function: Callable, truth: np.ndarray, scores: np.ndarray) -> float:
    if np.std(truth) == 0 or np.std(scores) == 0:
        return float("nan")
    return float(function(truth, scores).statistic)


def tune_majority_thresholds(validation: pd.DataFrame) -> pd.DataFrame:
    grid = np.arange(0.01, 1.0, 0.01)
    rows = []
    for label in LABELS:
        truth = majority_truth(validation, label)
        scores = validation[f"{label}_score"].to_numpy(dtype=float)
        if np.unique(truth).size < 2:
            rows.append(
                {
                    "label": label,
                    "threshold": 0.5,
                    "validation_f1": np.nan,
                    "validation_support": int(truth.sum()),
                    "note": "validation target has one class",
                }
            )
            continue
        candidates = [
            (float(f1_score(truth, scores >= threshold, zero_division=0)), float(threshold))
            for threshold in grid
        ]
        best_f1 = max(value for value, _ in candidates)
        tied = [threshold for value, threshold in candidates if np.isclose(value, best_f1)]
        threshold = min(tied, key=lambda value: (abs(value - 0.5), value))
        rows.append(
            {
                "label": label,
                "threshold": threshold,
                "validation_f1": best_f1,
                "validation_support": int(truth.sum()),
                "note": "",
            }
        )
    return pd.DataFrame(rows)


def evaluate_predictions(
    frame: pd.DataFrame,
    thresholds: Mapping[str, float] | None = None,
) -> tuple[dict[str, float], pd.DataFrame]:
    if frame.empty:
        raise ValueError("Cannot evaluate an empty prediction frame.")
    threshold_map = {label: 0.5 for label in LABELS}
    if thresholds is not None:
        threshold_map.update({label: float(value) for label, value in thresholds.items()})

    truth_matrix = []
    prediction_matrix = []
    per_label = []
    clipped_scores = []
    soft_truth = []
    for label in LABELS:
        true_soft = frame[label].to_numpy(dtype=float)
        truth = majority_truth(frame, label)
        scores = frame[f"{label}_score"].to_numpy(dtype=float)
        prediction = (scores >= threshold_map[label]).astype(int)
        truth_matrix.append(truth)
        prediction_matrix.append(prediction)
        clipped_scores.append(np.clip(scores, 1e-7, 1 - 1e-7))
        soft_truth.append(true_soft)
        per_label.append(
            {
                "label": label,
                "strategy": LABEL_NAMES[label],
                "mae": float(mean_absolute_error(true_soft, scores)),
                "rmse": float(mean_squared_error(true_soft, scores) ** 0.5),
                "pearson": safe_correlation(pearsonr, true_soft, scores),
                "spearman": safe_correlation(spearmanr, true_soft, scores),
                "average_precision": (
                    float(average_precision_score(truth, scores))
                    if np.unique(truth).size == 2
                    else np.nan
                ),
                "brier": float(brier_score_loss(truth, scores)),
                "f1": float(f1_score(truth, prediction, zero_division=0)),
                "support": int(truth.sum()),
                "predicted_positive": int(prediction.sum()),
                "threshold": threshold_map[label],
                "mean_sample_sd": float(frame[f"{label}_sample_sd"].mean()),
            }
        )

    truth_array = np.column_stack(truth_matrix)
    prediction_array = np.column_stack(prediction_matrix)
    score_array = np.column_stack(clipped_scores)
    soft_array = np.column_stack(soft_truth)
    label_frame = pd.DataFrame(per_label)
    soft_bce = float(
        -np.mean(
            soft_array * np.log(score_array)
            + (1.0 - soft_array) * np.log(1.0 - score_array)
        )
    )
    summary = {
        "n_rows": int(len(frame)),
        "macro_mae": float(label_frame["mae"].mean()),
        "macro_rmse": float(label_frame["rmse"].mean()),
        "mean_pearson": float(label_frame["pearson"].mean()),
        "mean_spearman": float(label_frame["spearman"].mean()),
        "mean_average_precision": float(label_frame["average_precision"].mean()),
        "mean_brier": float(label_frame["brier"].mean()),
        "soft_bce": soft_bce,
        "macro_f1": float(
            f1_score(truth_array, prediction_array, average="macro", zero_division=0)
        ),
        "micro_f1": float(
            f1_score(truth_array, prediction_array, average="micro", zero_division=0)
        ),
        "hamming_loss": float(hamming_loss(truth_array, prediction_array)),
        "mean_sample_sd": float(label_frame["mean_sample_sd"].mean()),
    }
    return summary, label_frame


def _operational_summary(
    records: Sequence[Mapping[str, object]],
    model: ModelConfig,
    condition: Condition,
    prompt_id: str,
    split: str,
) -> dict[str, object]:
    selected = [
        record
        for record in records
        if record.get("requested_model") == model.model_id
        and record.get("prompt_id") == prompt_id
        and record.get("split") == split
        and int(record.get("sample_id", 0)) < condition.n_samples
    ]
    usage_totals: dict[str, float] = {}
    for record in selected:
        usage = record.get("usage", {})
        if not isinstance(usage, Mapping):
            continue
        for name, value in usage.items():
            if isinstance(value, (int, float)) and math.isfinite(float(value)):
                usage_totals[name] = usage_totals.get(name, 0.0) + float(value)
    latencies = [
        float(record["latency_seconds"])
        for record in selected
        if isinstance(record.get("latency_seconds"), (int, float))
    ]
    return {
        "cached_requests": len(selected),
        "median_latency_seconds": float(np.median(latencies)) if latencies else np.nan,
        **{f"usage_{key}": value for key, value in usage_totals.items()},
        "resolved_models": sorted(
            {
                str(record["resolved_model"])
                for record in selected
                if record.get("resolved_model")
            }
        ),
    }


def evaluate_cache(
    dataset: pd.DataFrame,
    records: Sequence[Mapping[str, object]],
    models: Sequence[ModelConfig],
    conditions: Sequence[Condition],
    demonstration_hash: str,
    output_dir: Path,
) -> dict[str, object]:
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "validation_predictions").mkdir(parents=True, exist_ok=True)
    (output_dir / "test_predictions").mkdir(parents=True, exist_ok=True)
    progress_rows = []
    validation_summaries = []
    validation_per_label = []
    test_summaries = []
    test_per_label = []
    threshold_rows = []

    for model in models:
        for condition in conditions:
            prompt_id = condition.prompt_id(demonstration_hash)
            validation, val_status = build_condition_predictions(
                dataset, records, model, condition, prompt_id, "validation"
            )
            test, test_status = build_condition_predictions(
                dataset, records, model, condition, prompt_id, "test"
            )
            progress_rows.extend((val_status, test_status))
            validation_operational = _operational_summary(
                records, model, condition, prompt_id, "validation"
            )
            test_operational = _operational_summary(
                records, model, condition, prompt_id, "test"
            )

            stem = f"{model.key}__{condition.key}"
            if val_status["complete"]:
                validation.to_csv(
                    output_dir / "validation_predictions" / f"{stem}.csv",
                    index=False,
                )
                summary, label_metrics = evaluate_predictions(validation)
                validation_summaries.append(
                    {
                        "model_key": model.key,
                        "model_name": model.name,
                        "model_id": model.model_id,
                        "condition": condition.key,
                        "description": condition.description,
                        "phase": condition.phase,
                        "prompt_id": prompt_id,
                        "examples_per_strategy": condition.examples_per_strategy,
                        "total_joint_demonstrations": (
                            condition.examples_per_strategy * len(LABELS)
                            if condition.task_mode == "joint"
                            else condition.examples_per_strategy
                        ),
                        "task_mode": condition.task_mode,
                        "output_mode": condition.output_mode,
                        "reasoning_effort": condition.reasoning_effort,
                        "temperature": condition.temperature,
                        "n_samples": condition.n_samples,
                        **summary,
                        **validation_operational,
                    }
                )
                label_metrics.insert(0, "condition", condition.key)
                label_metrics.insert(0, "model_key", model.key)
                validation_per_label.append(label_metrics)

            if val_status["complete"] and test_status["complete"]:
                if condition.output_mode == "binary":
                    # Odd repeated hard decisions are combined by majority vote.
                    # A 0.5 threshold on their mean is exactly that rule; do not
                    # tune it into a different k-of-n voting rule on validation.
                    threshold_rows_for_condition = []
                    for label in LABELS:
                        truth = majority_truth(validation, label)
                        prediction = (
                            validation[f"{label}_score"].to_numpy(dtype=float) >= 0.5
                        ).astype(int)
                        threshold_rows_for_condition.append(
                            {
                                "label": label,
                                "threshold": 0.5,
                                "validation_f1": float(
                                    f1_score(truth, prediction, zero_division=0)
                                ),
                                "validation_support": int(truth.sum()),
                                "note": "fixed majority vote for hard outputs",
                            }
                        )
                    thresholds = pd.DataFrame(threshold_rows_for_condition)
                else:
                    thresholds = tune_majority_thresholds(validation)
                threshold_map = thresholds.set_index("label")["threshold"].to_dict()
                test.to_csv(
                    output_dir / "test_predictions" / f"{stem}.csv", index=False
                )
                summary, label_metrics = evaluate_predictions(test, threshold_map)
                test_summaries.append(
                    {
                        "model_key": model.key,
                        "model_name": model.name,
                        "model_id": model.model_id,
                        "condition": condition.key,
                        "description": condition.description,
                        "phase": condition.phase,
                        "prompt_id": prompt_id,
                        "threshold_mode": "validation_tuned",
                        **summary,
                        **test_operational,
                    }
                )
                label_metrics.insert(0, "condition", condition.key)
                label_metrics.insert(0, "model_key", model.key)
                test_per_label.append(label_metrics)
                thresholds.insert(0, "condition", condition.key)
                thresholds.insert(0, "model_key", model.key)
                threshold_rows.append(thresholds)

    progress = pd.DataFrame(progress_rows)
    progress.to_csv(output_dir / "progress.csv", index=False)
    if validation_summaries:
        validation_summary = pd.DataFrame(validation_summaries).sort_values(
            ["macro_mae", "mean_brier", "model_key", "condition"]
        )
        validation_summary.to_csv(output_dir / "validation_summary.csv", index=False)
        pd.concat(validation_per_label, ignore_index=True).to_csv(
            output_dir / "validation_per_label.csv", index=False
        )
    if test_summaries:
        pd.DataFrame(test_summaries).sort_values(
            ["macro_mae", "model_key", "condition"]
        ).to_csv(output_dir / "test_summary.csv", index=False)
        pd.concat(test_per_label, ignore_index=True).to_csv(
            output_dir / "test_per_label.csv", index=False
        )
        pd.concat(threshold_rows, ignore_index=True).to_csv(
            output_dir / "validation_thresholds.csv", index=False
        )
    result = {
        "updated_at": utc_now(),
        "complete_validation_conditions": int(
            ((progress["split"] == "validation") & progress["complete"]).sum()
        ),
        "complete_test_conditions": int(
            ((progress["split"] == "test") & progress["complete"]).sum()
        ),
        "progress_path": str(output_dir / "progress.csv"),
    }
    save_json(output_dir / "evaluation_status.json", result)
    return result
