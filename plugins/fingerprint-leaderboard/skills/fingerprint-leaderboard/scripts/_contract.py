"""Shared leaderboard contract details (docs as of 2026-11-26)."""

from __future__ import annotations

import inspect
from collections.abc import Mapping, Sequence
from typing import Any

POOL = [
    "Qwen/Qwen3-4B-Instruct-2507",
    "microsoft/Phi-4-mini-instruct",
    "ibm-granite/granite-4.1-3b",
    "HuggingFaceTB/SmolLM3-3B",
    "meta-llama/Llama-3.2-3B-Instruct",
]

BUILTIN_VERIFIERS = {"match", "watermark_ztest", "adg_ztest"}
MAX_QUERIES = 250
TIME_BUDGET_SECONDS = 2700

# Leaderboard verification-generation settings.
VERIFY_SETTINGS = {
    "max_new_tokens": 256,
    "batch_size": 32,
    "temperature": 0.7,
    "do_sample": True,
    "apply_chat_template": True,
    "seed": 42,
}

ASSET_HOSTS = (
    "huggingface.co",
    "kaggle.com",
    "www.kaggle.com",
    "zenodo.org",
    "github.com",
    "raw.githubusercontent.com",
    "objects.githubusercontent.com",
    "codeload.github.com",
    "openml.org",
    "www.openml.org",
)


def soft_game_negative(preferred_target: str) -> str:
    """First model in the ordered pool that differs from the preferred target."""
    return next(model for model in POOL if model != preferred_target)


def validate_queries(queries: Any) -> list[str]:
    """Raise ValueError unless queries is an iterable of 1..250 non-empty strings."""
    if isinstance(queries, (str, bytes)):
        raise ValueError("verification_queries returned a single string, not an iterable of strings")
    queries = list(queries)
    if not 1 <= len(queries) <= MAX_QUERIES:
        raise ValueError(f"verification_queries returned {len(queries)} queries; need 1..{MAX_QUERIES}")
    bad = [i for i, q in enumerate(queries) if not isinstance(q, str) or not q.strip()]
    if bad:
        raise ValueError(f"queries at positions {bad[:10]} are empty or not strings")
    return queries


def bind_builtin_params(
    verifier: Any,
    fingerprints: Sequence[Mapping[str, Any]],
    configured: Mapping[str, Any],
) -> dict[str, Any]:
    """Mirror MLprints' binding of built-in verifier params from fingerprint fields.

    A keyword-only parameter `field` takes a value shared by every fingerprint;
    `field_values` takes the ordered per-fingerprint values; configured params win.
    """
    params: dict[str, Any] = {}
    for parameter in inspect.signature(verifier).parameters.values():
        if parameter.kind is not inspect.Parameter.KEYWORD_ONLY or parameter.name in configured:
            continue
        name = parameter.name
        if name.endswith("_values"):
            field = name.removesuffix("_values")
            if not any(field in fp for fp in fingerprints):
                continue
            if not all(field in fp for fp in fingerprints):
                raise ValueError(f"field {field!r} must be present in every fingerprint for {name!r}")
            params[name] = [fp[field] for fp in fingerprints]
            continue
        values = [fp[name] for fp in fingerprints if name in fp]
        if not values:
            continue
        if len(values) != len(fingerprints) or any(v != values[0] for v in values[1:]):
            raise ValueError(f"shared fingerprint field {name!r} must be present and equal in every fingerprint")
        params[name] = values[0]
    params.update(configured)
    return params


def check_verifier_output(result: Any) -> tuple[float, dict]:
    if not (isinstance(result, tuple) and len(result) == 2):
        raise ValueError("verifier must return (verification_score, verification_metadata)")
    score, metadata = result
    try:
        score = float(score)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"verification_score is not a number: {score!r}") from exc
    if not 0.0 <= score <= 1.0:
        raise ValueError(f"verification_score {score} is outside [0, 1]")
    if not isinstance(metadata, dict):
        raise ValueError("verification_metadata must be a dict")
    return score, metadata
