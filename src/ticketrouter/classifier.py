"""Keyword-based classifier (category, priority, sentiment).

The design doc uses a TF-IDF + linear model with an LLM fallback. To stay
dependency-free and deterministic, this is a transparent keyword classifier
with the same output shape -- a real model is a drop-in replacement.
"""
from __future__ import annotations

from .models import Ticket, Classification

# (category, keywords) evaluated in order; most specific first.
_CATEGORY_RULES: list[tuple[str, tuple[str, ...]]] = [
    ("billing > cancellation", ("cancel", "cancellation", "unsubscribe")),
    ("billing > refund_request", ("refund", "duplicate charge", "charged twice", "double charged")),
    ("billing > general", ("invoice", "billing", "payment", "charge", "card")),
    ("technical > login", ("can't log in", "cannot log in", "password", "locked out", "sign in")),
    ("technical > outage", ("down", "outage", "unavailable", "503", "not working", "error")),
    ("technical > general", ("bug", "broken", "glitch")),
]

_URGENT_KEYWORDS = ("urgent", "asap", "immediately", "down", "outage", "can't access", "cannot access")
_HIGH_KEYWORDS = ("can't log in", "cannot log in", "locked out", "refund", "charged twice")

_FRUSTRATED_KEYWORDS = ("angry", "frustrated", "unacceptable", "ridiculous", "terrible",
                        "worst", "furious", "!!!", "still not", "again")
_POSITIVE_KEYWORDS = ("thank", "thanks", "great", "love", "appreciate", "awesome")


def _count_hits(text: str, keywords: tuple[str, ...]) -> int:
    return sum(1 for kw in keywords if kw in text)


def classify(ticket: Ticket) -> Classification:
    text = f"{ticket.subject}\n{ticket.body}".lower()

    category = "general"
    confidence = 0.4
    for cat, keywords in _CATEGORY_RULES:
        hits = _count_hits(text, keywords)
        if hits:
            category = cat
            # More keyword hits -> higher confidence, capped.
            confidence = min(0.6 + 0.15 * hits, 0.97)
            break

    # Priority: keyword + plan tier, mostly deterministic (it drives SLA).
    if _count_hits(text, _URGENT_KEYWORDS):
        priority = "urgent"
    elif _count_hits(text, _HIGH_KEYWORDS) or ticket.plan_tier == "enterprise":
        priority = "high"
    elif ticket.plan_tier == "free":
        priority = "low"
    else:
        priority = "normal"

    # Sentiment.
    if _count_hits(text, _FRUSTRATED_KEYWORDS):
        sentiment = "frustrated"
    elif _count_hits(text, _POSITIVE_KEYWORDS):
        sentiment = "positive"
    else:
        sentiment = "neutral"

    return Classification(
        category=category,
        category_confidence=round(confidence, 2),
        priority=priority,
        sentiment=sentiment,
    )
