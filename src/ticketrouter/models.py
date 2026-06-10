"""Typed data structures for the ticket pipeline.

Plain dataclasses (stdlib only) keep the project dependency-free; the design
doc specifies Pydantic, which would be a drop-in upgrade.
"""
from __future__ import annotations

from dataclasses import dataclass, field, asdict
from typing import Optional


@dataclass
class Ticket:
    ticket_id: str
    subject: str
    body: str
    plan_tier: str = "free"          # free | pro | enterprise
    customer_first_name: Optional[str] = None


@dataclass
class Classification:
    category: str                    # e.g. "billing > refund_request"
    category_confidence: float
    priority: str                    # low | normal | high | urgent
    sentiment: str                   # frustrated | neutral | positive


@dataclass
class RoutingDecision:
    queue: str
    sla_hours: int
    rule_id: str
    reason: str


@dataclass
class RetrievedChunk:
    article_id: str
    title: str
    text: str
    score: float


@dataclass
class Draft:
    text: str
    cited_articles: list[str] = field(default_factory=list)
    answers_the_question: bool = True
    confidence: str = "medium"       # low | medium | high


@dataclass
class ReviewDecision:
    needs_human_review: bool
    reasons: list[str] = field(default_factory=list)


@dataclass
class PipelineResult:
    ticket_id: str
    classification: Classification
    routing: RoutingDecision
    draft: Draft
    review: ReviewDecision

    def to_dict(self) -> dict:
        return {
            "ticket_id": self.ticket_id,
            "classification": asdict(self.classification),
            "routing": asdict(self.routing),
            "draft_response": {
                **asdict(self.draft),
                "needs_human_review": self.review.needs_human_review,
                "review_reasons": self.review.reasons,
            },
        }
