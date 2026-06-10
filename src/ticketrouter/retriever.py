"""Keyword-overlap retriever over the help-center corpus.

The design doc specifies hybrid BM25 + dense retrieval. This simplified
version scores by token overlap and a category-prefix boost -- same interface
(top-k RetrievedChunk), so a real retriever drops straight in.
"""
from __future__ import annotations

import json
import re
from pathlib import Path

from .models import Classification, RetrievedChunk

_DEFAULT_CORPUS = Path(__file__).resolve().parents[2] / "data" / "help_center.json"

_STOPWORDS = {
    "the", "a", "an", "is", "are", "to", "of", "and", "or", "for", "in", "on",
    "i", "my", "you", "your", "it", "this", "that", "was", "with", "me", "we",
}


def _tokens(text: str) -> set[str]:
    return {t for t in re.findall(r"[a-z0-9]+", text.lower()) if t not in _STOPWORDS and len(t) > 1}


class Retriever:
    def __init__(self, corpus_path: str | Path = _DEFAULT_CORPUS):
        with open(corpus_path, encoding="utf-8") as f:
            self.articles = json.load(f)["articles"]

    def search(self, query: str, classification: Classification | None = None,
               k: int = 4) -> list[RetrievedChunk]:
        q = _tokens(query)
        scored: list[RetrievedChunk] = []
        for art in self.articles:
            doc = _tokens(art["title"] + " " + art["text"])
            overlap = len(q & doc)
            if overlap == 0:
                continue
            score = overlap / (len(q) + 1)
            # Boost articles whose category matches the ticket's category.
            if classification and art.get("category_prefix") \
                    and classification.category.startswith(art["category_prefix"]):
                score += 0.5
            scored.append(RetrievedChunk(
                article_id=art["article_id"],
                title=art["title"],
                text=art["text"],
                score=round(score, 3),
            ))
        scored.sort(key=lambda c: c.score, reverse=True)
        return scored[:k]
