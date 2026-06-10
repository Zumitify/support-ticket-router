"""End-to-end and faithfulness tests."""
from ticketrouter.models import Ticket, Draft, RetrievedChunk
from ticketrouter import faithfulness, process


def test_enterprise_refund_end_to_end():
    ticket = Ticket(
        ticket_id="t_9182",
        subject="I was charged twice for my subscription",
        body="I noticed a duplicate charge and would like a refund.",
        plan_tier="enterprise",
        customer_first_name="Sarah",
    )
    result = process(ticket)
    out = result.to_dict()

    assert out["classification"]["category"] == "billing > refund_request"
    assert out["routing"]["queue"] == "billing_tier2"
    # Draft is grounded: it cites real, retrieved billing articles.
    assert "KB-204" in out["draft_response"]["cited_articles"]
    assert out["draft_response"]["text"].startswith("Hi Sarah")


def test_faithfulness_drops_non_retrieved_citation():
    retrieved = [RetrievedChunk("KB-204", "Refunds", "Refunds take 5 to 10 business days.", 0.9)]
    draft = Draft(text="Refunds take 5 to 10 business days. [KB-204]",
                  cited_articles=["KB-204", "KB-999"], confidence="high")
    checked, issues = faithfulness.check(draft, retrieved)
    assert checked.cited_articles == ["KB-204"]
    assert any("KB-999" in i for i in issues)


def test_faithfulness_flags_unsupported_policy_claim():
    retrieved = [RetrievedChunk("KB-330", "Password reset",
                                "Use the Forgot Password link to reset.", 0.9)]
    # A refund/timeframe promise with no support in the cited password article.
    draft = Draft(text="We will refund you $50 within 2 business days. [KB-330]",
                  cited_articles=["KB-330"], confidence="high")
    checked, issues = faithfulness.check(draft, retrieved)
    assert checked.confidence == "low"
    assert any("unsupported policy claim" in i for i in issues)
