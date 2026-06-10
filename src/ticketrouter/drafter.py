"""Grounded response drafter.

The design doc makes one LLM call here. To keep the project deterministic and
dependency-free, this is a template-based drafter that is grounded the same
way an LLM draft must be: it states facts ONLY from retrieved chunks and cites
them. Swapping in an Anthropic SDK call behind the same signature is the
intended upgrade.
"""
from __future__ import annotations

from .models import Ticket, Classification, RetrievedChunk, Draft

_OPENINGS = {
    "frustrated": "Hi{name}, I'm sorry for the trouble here -- I understand how frustrating this is.",
    "neutral": "Hi{name}, thanks for reaching out.",
    "positive": "Hi{name}, thanks for the kind note and for getting in touch.",
}


def draft_response(ticket: Ticket, classification: Classification,
                   chunks: list[RetrievedChunk]) -> Draft:
    name = f" {ticket.customer_first_name}" if ticket.customer_first_name else ""
    opening = _OPENINGS.get(classification.sentiment, _OPENINGS["neutral"]).format(name=name)

    if not chunks:
        # No grounding -> do not improvise a policy; hand off to a human.
        text = (f"{opening}\n\n"
                "I want to make sure you get an accurate answer, so I'm looping in a "
                "specialist who will follow up shortly with the details.")
        return Draft(text=text, cited_articles=[], answers_the_question=False, confidence="low")

    # Ground every factual sentence in a retrieved chunk and cite it.
    body_lines = ["Here's what I can tell you:"]
    cited: list[str] = []
    for chunk in chunks:
        body_lines.append(f"- {chunk.text} [{chunk.article_id}]")
        cited.append(chunk.article_id)

    closing = "Let me know if anything above doesn't resolve your question and I'll dig in further."
    text = f"{opening}\n\n" + "\n".join(body_lines) + f"\n\n{closing}"

    top_score = chunks[0].score
    confidence = "high" if top_score >= 0.8 else "medium" if top_score >= 0.4 else "low"

    return Draft(
        text=text,
        cited_articles=cited,
        answers_the_question=True,
        confidence=confidence,
    )
