"""Deterministic review gate.

Conservative by design: a bad auto-response to an angry enterprise customer
costs far more than a human glancing at a draft.
"""
from __future__ import annotations

import json
from pathlib import Path

from .models import Classification, Draft, ReviewDecision

_DEFAULT_CONFIG = Path(__file__).resolve().parents[2] / "config" / "sensitive_categories.json"


def _load_config(path: str | Path = _DEFAULT_CONFIG) -> dict:
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def evaluate(classification: Classification, draft: Draft,
             faithfulness_issues: list[str] | None = None,
             config: dict | None = None) -> ReviewDecision:
    cfg = config if config is not None else _load_config()
    faithfulness_issues = faithfulness_issues or []
    reasons: list[str] = []

    if draft.confidence == "low":
        reasons.append("draft confidence is low")
    if not draft.answers_the_question:
        reasons.append("draft does not answer the question")
    if classification.sentiment == "frustrated" and classification.priority in {"high", "urgent"}:
        reasons.append("frustrated customer with high/urgent priority")
    if any(classification.category.startswith(p) for p in cfg["sensitive_prefixes"]):
        reasons.append(f"sensitive category: {classification.category}")
    if classification.category_confidence < cfg["category_confidence_threshold"]:
        reasons.append("category confidence below threshold")
    if faithfulness_issues:
        reasons.append("faithfulness check downgraded the draft")

    return ReviewDecision(needs_human_review=bool(reasons), reasons=reasons)
