"""End-to-end pipeline: classify -> route -> retrieve -> draft -> gate."""
from __future__ import annotations

from .models import Ticket, PipelineResult
from . import classifier, router, drafter, faithfulness, review_gate
from .retriever import Retriever

_retriever: Retriever | None = None


def _get_retriever() -> Retriever:
    global _retriever
    if _retriever is None:
        _retriever = Retriever()
    return _retriever


def process(ticket: Ticket) -> PipelineResult:
    classification = classifier.classify(ticket)
    routing = router.route(classification, ticket)

    chunks = _get_retriever().search(
        f"{ticket.subject} {ticket.body}", classification=classification
    )
    draft = drafter.draft_response(ticket, classification, chunks)
    draft, issues = faithfulness.check(draft, chunks)

    review = review_gate.evaluate(classification, draft, faithfulness_issues=issues)

    return PipelineResult(
        ticket_id=ticket.ticket_id,
        classification=classification,
        routing=routing,
        draft=draft,
        review=review,
    )
