# Support Ticket Router & Response Drafter

Takes an incoming support ticket, classifies it (category, priority, sentiment),
routes it to the right queue using deterministic rules, retrieves relevant
help-center articles, and drafts a **grounded** first response — where every
factual claim in the draft is traceable to a real article.

This is a simple, dependency-free implementation of
[`support_ticket_router_design.md`](support_ticket_router_design.md). It keeps
the design's pipeline and output shape, but swaps the heavier pieces (ML
classifier, hybrid BM25 + dense retrieval, LLM drafting) for transparent,
deterministic stand-ins so it runs with **only the Python standard library**.
Each stand-in keeps the same interface, so a real model/LLM drops straight in.

## Pipeline

```
ticket → classify → route (rules) → retrieve → draft (grounded) → review gate
```

- **classify** — keyword classifier → category, priority, sentiment
- **route** — deterministic YAML/JSON rules, first match wins, records the rule id
- **retrieve** — keyword-overlap search over the help-center corpus, top-k
- **draft** — template response that states facts *only* from retrieved chunks, with citations
- **faithfulness** — drops non-retrieved citations; downgrades unsupported policy claims
- **review gate** — conservative, deterministic: when to send to a human

## Usage

```bash
# Run the built-in demo ticket
python -m ticketrouter.cli            # (with src on PYTHONPATH)
PYTHONPATH=src python -m ticketrouter.cli

# Process a ticket from a file or stdin
PYTHONPATH=src python -m ticketrouter.cli ticket.json
echo '{"ticket_id":"t1","subject":"refund please","body":"charged twice","plan_tier":"enterprise"}' \
  | PYTHONPATH=src python -m ticketrouter.cli -
```

As a library:

```python
from ticketrouter import Ticket, process

result = process(Ticket("t1", "I was charged twice", "duplicate charge, want a refund",
                        plan_tier="enterprise", customer_first_name="Sarah"))
print(result.to_dict())
```

## Tests

No third-party dependencies required:

```bash
python tests/run_tests.py
```

The tests are also plain `pytest`-style functions, so if you have pytest:

```bash
pip install -e ".[dev]"
pytest
```

## Layout

```
config/    routing_rules.json, sensitive_categories.json
data/      help_center.json  (the article corpus)
src/ticketrouter/
           classifier.py  router.py  retriever.py  drafter.py
           faithfulness.py  review_gate.py  pipeline.py  cli.py  models.py
tests/
```

## Scope

Faithful to the design doc's **In** scope (classify, deterministic routing,
retrieval, grounded drafting + review gating, CLI). Out of scope here: the
trained ML classifier, embeddings/vector store, the live LLM call, and the
FastAPI service — all left as the documented upgrade path.
