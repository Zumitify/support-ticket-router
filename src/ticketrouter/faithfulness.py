"""Post-draft faithfulness checks.

Two guards from the design doc:
  1. Every cited article id must be in the retrieved set.
  2. Policy-shaped sentences (amounts, timeframes, promises) must have support
     in the cited articles; an unsupported policy claim downgrades the draft.
"""
from __future__ import annotations

import re

from .models import Draft, RetrievedChunk

_POLICY_PATTERNS = [
    r"\$\d+",                      # dollar amounts
    r"\d+\s*(business\s+)?days?",  # timeframes
    r"\bwe will\b",
    r"\byou can\b",
    r"\brefund\b",
    r"\bour policy\b",
]


def _looks_like_policy(sentence: str) -> bool:
    s = sentence.lower()
    return any(re.search(p, s) for p in _POLICY_PATTERNS)


def check(draft: Draft, retrieved: list[RetrievedChunk]) -> tuple[Draft, list[str]]:
    """Return a (possibly downgraded) draft plus a list of faithfulness issues."""
    issues: list[str] = []
    retrieved_ids = {c.article_id for c in retrieved}
    supporting_text = " ".join(c.text.lower() for c in retrieved
                               if c.article_id in draft.cited_articles)

    # 1. Drop citations that were never retrieved.
    valid_citations = [cid for cid in draft.cited_articles if cid in retrieved_ids]
    if len(valid_citations) != len(draft.cited_articles):
        dropped = set(draft.cited_articles) - retrieved_ids
        issues.append(f"dropped non-retrieved citations: {sorted(dropped)}")
        draft.cited_articles = valid_citations

    # 2. Policy-shaped sentences need support in cited text.
    for sentence in re.split(r"(?<=[.!?])\s+", draft.text):
        if _looks_like_policy(sentence):
            keywords = [w for w in re.findall(r"[a-z]+", sentence.lower()) if len(w) > 3]
            if not any(w in supporting_text for w in keywords):
                issues.append(f"unsupported policy claim: {sentence.strip()!r}")

    if issues and draft.confidence != "low":
        draft.confidence = "low"

    return draft, issues
