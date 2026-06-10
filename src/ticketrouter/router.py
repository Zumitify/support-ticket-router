"""Deterministic, auditable routing.

Rules are evaluated top-down, first match wins. Every decision records the
rule id that fired so an ops lead can answer "why did this go here?".
"""
from __future__ import annotations

import json
from pathlib import Path

from .models import Ticket, Classification, RoutingDecision

_DEFAULT_RULES = Path(__file__).resolve().parents[2] / "config" / "routing_rules.json"


def load_rules(path: str | Path = _DEFAULT_RULES) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return json.load(f)["rules"]


def _matches(when: dict, classification: Classification, ticket: Ticket) -> bool:
    if "category_prefix" in when and not classification.category.startswith(when["category_prefix"]):
        return False
    if "priority" in when and classification.priority != when["priority"]:
        return False
    if "plan_tier" in when and ticket.plan_tier != when["plan_tier"]:
        return False
    return True


def route(classification: Classification, ticket: Ticket,
          rules: list[dict] | None = None) -> RoutingDecision:
    rules = rules if rules is not None else load_rules()
    for rule in rules:
        if _matches(rule["when"], classification, ticket):
            conditions = ", ".join(f"{k}={v}" for k, v in rule["when"].items()) or "default"
            return RoutingDecision(
                queue=rule["route"]["queue"],
                sla_hours=rule["route"]["sla_hours"],
                rule_id=rule["id"],
                reason=f"{conditions} -> {rule['route']['queue']} per rule {rule['id']}",
            )
    # Should be unreachable when an empty-when fallback rule exists.
    raise ValueError("No routing rule matched and no fallback rule is configured")
