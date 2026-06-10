"""Review-gate tests: each gating condition checked in isolation."""
from ticketrouter.models import Classification, Draft
from ticketrouter import review_gate

_CFG = {
    "sensitive_prefixes": ["billing > cancellation", "legal"],
    "category_confidence_threshold": 0.55,
}


def _clf(category="technical > general", confidence=0.9,
         priority="normal", sentiment="neutral"):
    return Classification(category, confidence, priority, sentiment)


def _good_draft():
    return Draft(text="ok", cited_articles=["KB-1"],
                 answers_the_question=True, confidence="high")


def test_clean_draft_is_not_gated():
    decision = review_gate.evaluate(_clf(), _good_draft(), config=_CFG)
    assert decision.needs_human_review is False


def test_frustrated_high_priority_is_gated():
    decision = review_gate.evaluate(
        _clf(priority="high", sentiment="frustrated"), _good_draft(), config=_CFG)
    assert decision.needs_human_review is True


def test_sensitive_category_is_always_gated():
    decision = review_gate.evaluate(
        _clf(category="billing > cancellation"), _good_draft(), config=_CFG)
    assert decision.needs_human_review is True


def test_low_confidence_draft_is_gated():
    draft = Draft(text="...", cited_articles=[], answers_the_question=False, confidence="low")
    decision = review_gate.evaluate(_clf(), draft, config=_CFG)
    assert decision.needs_human_review is True


def test_faithfulness_issue_gates():
    decision = review_gate.evaluate(
        _clf(), _good_draft(), faithfulness_issues=["unsupported policy claim"], config=_CFG)
    assert decision.needs_human_review is True
