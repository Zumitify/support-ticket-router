"""Minimal CLI: read a ticket as JSON and print the pipeline result.

Usage:
    python -m ticketrouter.cli                # runs a built-in demo ticket
    python -m ticketrouter.cli ticket.json    # process a ticket from a file
    echo '{...}' | python -m ticketrouter.cli -
"""
from __future__ import annotations

import json
import sys

from .models import Ticket
from .pipeline import process

_DEMO = {
    "ticket_id": "t_9182",
    "subject": "I was charged twice for my subscription",
    "body": "I just noticed a duplicate charge on my card this morning. Please refund it.",
    "plan_tier": "enterprise",
    "customer_first_name": "Sarah",
}


def _load_ticket(argv: list[str]) -> dict:
    if not argv:
        return _DEMO
    arg = argv[0]
    raw = sys.stdin.read() if arg == "-" else open(arg, encoding="utf-8").read()
    return json.loads(raw)


def main(argv: list[str] | None = None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    data = _load_ticket(argv)
    ticket = Ticket(**data)
    result = process(ticket)
    print(json.dumps(result.to_dict(), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
