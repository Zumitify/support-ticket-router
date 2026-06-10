"""Router truth-table tests: (classification, metadata) -> (queue, rule_id)."""
from ticketrouter.models import Ticket, Classification
from ticketrouter import router


def _classify(category, priority="normal"):
    return Classification(category=category, category_confidence=0.9,
                          priority=priority, sentiment="neutral")


def test_enterprise_refund_routes_to_tier2():
    c = _classify("billing > refund_request")
    t = Ticket("t1", "s", "b", plan_tier="enterprise")
    decision = router.route(c, t)
    assert decision.queue == "billing_tier2"
    assert decision.rule_id == "R-14"


def test_urgent_beats_billing_tier1():
    # A non-enterprise billing ticket marked urgent escalates, not billing_tier1.
    c = _classify("billing > general", priority="urgent")
    t = Ticket("t2", "s", "b", plan_tier="pro")
    decision = router.route(c, t)
    assert decision.queue == "escalations"
    assert decision.rule_id == "R-22"


def test_technical_routes_to_technical_tier1():
    c = _classify("technical > outage")
    t = Ticket("t3", "s", "b")
    decision = router.route(c, t)
    assert decision.rule_id == "R-30"
    assert decision.sla_hours == 8


def test_unknown_category_hits_fallback():
    c = _classify("general")
    t = Ticket("t4", "s", "b")
    decision = router.route(c, t)
    assert decision.queue == "general"
    assert decision.rule_id == "R-99"
