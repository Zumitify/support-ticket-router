# Support Ticket Router & Response Drafter

**Takes an incoming support ticket, classifies it (category, priority, sentiment), routes it to the right queue using deterministic rules, retrieves relevant help-center articles, and drafts a grounded first response — where every factual claim in the draft is traceable to a real article.**

---

## 1. Project Overview

### 1.1 What it is

Input: a support ticket — subject + body, optional customer metadata (plan tier, account age).

Output: a routing decision and a draft response.

```json
{
  "ticket_id": "t_9182",
  "classification": {
    "category": "billing > refund_request",
    "priority": "high",
    "sentiment": "frustrated",
    "category_confidence": 0.91
  },
  "routing": {
    "queue": "billing_tier2",
    "reason": "refund_request + plan_tier=enterprise → tier2 per rule R-14",
    "sla_hours": 4
  },
  "draft_response": {
    "text": "Hi Sarah, I'm sorry for the trouble with the duplicate charge...",
    "cited_articles": ["KB-204", "KB-211"],
    "confidence": "high",
    "needs_human_review": false
  }
}
```

The classification + routing are the operational decisions; routing is deterministic from rules so it's auditable. The draft is RAG-grounded — it can only state things backed by retrieved help-center content, and it's flagged for human review when the model isn't confident.

### 1.2 Why it's interesting (and tractable in ~12 hours)

- **Three different sub-tasks** (classify, route, draft) with three different right tools: a classifier for category, deterministic rules for routing, RAG for the draft. Demonstrates choosing the right mechanism per job.
- **Routing is rules, not LLM** — because routing decisions need to be auditable and consistent, and an LLM that occasionally sends a refund to the wrong team is worse than useless.
- **The draft is grounded and gated** — it never invents a policy, and it knows when to hand off to a human instead of guessing.

### 1.3 Scope

**In:** Text tickets, ~8 categories with sub-categories, deterministic routing rules in YAML, RAG over a help-center corpus, draft generation with citations + review gating, CLI + API.
**Out:** Live chat / multi-turn conversations, actually sending responses, CRM integration, voice tickets, multi-language.

---

## 2. Workflow

```
ticket (subject + body + metadata)
       │
       ▼
┌─────────────────────────┐
│ 1. Classifier           │   category, priority, sentiment
│   (ML + LLM fallback)   │
└──────────┬──────────────┘
           ▼
┌─────────────────────────┐
│ 2. Router               │   deterministic rules:
│                         │     classification + metadata
│                         │     → queue + SLA
└──────────┬──────────────┘
           ▼
┌─────────────────────────┐
│ 3. Retriever            │   hybrid search over help center
│                         │   → top-k articles
└──────────┬──────────────┘
           ▼
┌─────────────────────────┐
│ 4. Drafter (LLM)        │   grounded response from
│                         │   retrieved articles
└──────────┬──────────────┘
           ▼
┌─────────────────────────┐
│ 5. Review gate          │   groundedness + sentiment +
│                         │   category → needs_human?
└──────────┬──────────────┘
           ▼
   routing decision + draft + flags
```

One LLM call for the draft (plus an occasional fallback call in classification). Routing and gating are deterministic.

---

## 3. Module Breakdown

### 3.1 `classifier/`

**Responsibility:** Assign category, priority, and sentiment.

Same "ML primary, LLM for the tail" shape as the transaction categorizer, applied here:

- **Category:** TF-IDF + linear model (or a small fine-tuned classifier) over subject+body, trained on a labeled ticket dataset (public ones exist, or synthesize from category templates). Confidence below threshold → LLM fallback constrained to the category enum.
- **Priority:** rules first (keywords like "urgent", "down", "can't access", plus plan tier), then the model's signal. Priority is mostly deterministic because it drives SLA.
- **Sentiment:** a lightweight classifier (`frustrated` / `neutral` / `positive`) — feeds the review gate, since angry tickets get more human oversight.

```python
class Classification(BaseModel):
    category: str               # "billing > refund_request"
    category_confidence: float
    priority: Literal["low", "normal", "high", "urgent"]
    sentiment: Literal["frustrated", "neutral", "positive"]
    method: Literal["ml", "llm_fallback"]
```

### 3.2 `router/`

**Responsibility:** Map classification + metadata to a queue and SLA. Pure rules, no LLM, fully auditable.

Rules in YAML, evaluated top-down, first match wins:

```yaml
rules:
  - id: R-14
    when: {category_prefix: "billing > refund", plan_tier: "enterprise"}
    route: {queue: billing_tier2, sla_hours: 4}
  - id: R-22
    when: {priority: "urgent"}
    route: {queue: escalations, sla_hours: 1}
  - id: R-30
    when: {category_prefix: "technical"}
    route: {queue: technical_tier1, sla_hours: 8}
  - id: R-99            # fallback
    when: {}
    route: {queue: general, sla_hours: 24}
```

Every routing decision records the rule ID that fired, so an ops lead can answer "why did this go here?" without guessing.

```python
class RoutingDecision(BaseModel):
    queue: str
    sla_hours: int
    rule_id: str
    reason: str
```

### 3.3 `retriever/`

**Responsibility:** Find the help-center articles relevant to the ticket. Hybrid search.

- Help-center corpus chunked and embedded once (sentence-transformers), stored in DuckDB with the vector extension.
- **Hybrid retrieval:** BM25 keyword score + dense cosine similarity, combined with a weighted sum (reciprocal-rank fusion). Keyword catches exact error codes and product names; dense catches paraphrased intent.
- Filter by the ticket's category where article metadata supports it (billing tickets prefer billing articles).
- Return top-k (default 4) chunks with article IDs and titles.

```python
class RetrievedChunk(BaseModel):
    article_id: str
    title: str
    text: str
    score: float
```

### 3.4 `drafter/`

**Responsibility:** Write a grounded first-response draft. One LLM call.

**Inputs:**
- Ticket subject + body.
- Classification (so tone matches sentiment).
- Retrieved chunks (the *only* allowed source of factual claims).
- Customer first name if available.

**Prompt rules:**
- Open with acknowledgment matched to sentiment (a `frustrated` ticket gets a genuine apology; a `positive` one doesn't need one).
- State only facts supported by the retrieved chunks. If the chunks don't answer the question, say so and route to a human — do not improvise a policy.
- Cite which article each factual claim comes from (the model returns `cited_articles`).
- No promises about refunds/credits/timelines unless a retrieved article states the policy.
- Professional, concise, no corporate filler.

```python
class Draft(BaseModel):
    text: str
    cited_articles: list[str]
    answers_the_question: bool      # model's own assessment
    confidence: Literal["low", "medium", "high"]
```

**Faithfulness checks (post-LLM):**
- Every `cited_articles` ID must be in the retrieved set.
- Claims that look like policy statements (regex for amounts, timeframes, "we will", "you can", "our policy") are spot-checked: the draft's cited articles must collectively contain supporting text. If a policy-shaped sentence cites nothing, the draft is downgraded and gated.

### 3.5 `review_gate/`

**Responsibility:** Decide whether the draft can be auto-suggested or must go to a human first. Deterministic.

`needs_human_review = true` when **any** of:
- `draft.confidence == "low"` or `draft.answers_the_question == false`.
- `classification.sentiment == "frustrated"` **and** `priority in {high, urgent}`.
- `category` is in a configured sensitive list (cancellations, legal, complaints, data requests).
- Faithfulness check downgraded the draft.
- `category_confidence` below a threshold.

The gate is intentionally conservative — the cost of a bad auto-response to an angry enterprise customer is far higher than the cost of a human glancing at a draft.

```python
class ReviewDecision(BaseModel):
    needs_human_review: bool
    reasons: list[str]
```

---

## 4. Tech Stack

| Concern        | Choice                                  |
|----------------|-----------------------------------------|
| Language       | Python 3.11+                            |
| Classifier     | scikit-learn (TF-IDF + linear)          |
| Retrieval      | DuckDB (vss) + BM25 (`rank_bm25`)       |
| Embeddings     | sentence-transformers                   |
| LLM            | Anthropic SDK (structured output)       |
| Validation     | Pydantic v2                             |
| API            | FastAPI                                 |
| CLI            | Typer                                   |
| Tests          | pytest                                  |

---

## 5. Failure Modes

| Failure                                       | Behavior                                                  |
|-----------------------------------------------|-----------------------------------------------------------|
| Category confidence low                       | LLM fallback; if still low, route to `general` + gate     |
| No routing rule matches                       | Fallback rule R-99 (`general`, 24h SLA)                   |
| Retrieval returns nothing relevant            | Draft says it needs more info; gate flags for human       |
| Draft cites an article not retrieved          | Drop citation; if it was load-bearing, gate for human     |
| Policy-shaped claim with no support           | Downgrade + gate                                          |
| LLM unavailable                               | Skip draft; still classify + route; flag "draft pending"  |
| Sensitive category                            | Always gated regardless of confidence                     |

---

## 6. Testing

- Classification accuracy on a held-out labeled ticket set; per-category precision/recall.
- Router unit tests: a table of (classification, metadata) → expected (queue, rule_id). Every rule has at least one positive and one negative test.
- Retrieval relevance: a small set of tickets with known-correct articles; report recall@k.
- Faithfulness tests: mock the drafter to cite a non-retrieved article and to state an unsupported refund policy; both must be caught and gated.
- Review-gate truth table: every gating condition tested in isolation.

---

## 7. Repo Layout

```
ticket-router/
├── pyproject.toml
├── README.md
├── config/
│   ├── routing_rules.yaml
│   ├── categories.yaml
│   └── sensitive_categories.yaml
├── data/
│   ├── tickets_train.csv
│   └── help_center/            # articles + built index
├── models/
│   └── category_clf.joblib
├── src/ticketrouter/
│   ├── classifier.py
│   ├── router.py
│   ├── retriever.py
│   ├── drafter.py
│   ├── faithfulness.py
│   ├── review_gate.py
│   ├── api.py
│   └── cli.py
└── tests/
```

---

## 8. Milestones (~12 hours)

| # | Milestone                                                  | Hours |
|---|------------------------------------------------------------|-------|
| 1 | Scaffold + models + data loading                           | 1     |
| 2 | Category classifier + LLM fallback                         | 2     |
| 3 | Router (rules engine + audit trail) + truth-table tests    | 2     |
| 4 | Help-center indexing + hybrid retriever                    | 2     |
| 5 | Drafter (grounded LLM) + citations                         | 2     |
| 6 | Faithfulness checks + review gate                          | 1     |
| 7 | API + CLI                                                  | 1     |
| 8 | End-to-end eval on sample tickets + README                 | 1     |

---

## 9. Stretch Goals

- **Multi-turn**: handle follow-up messages on the same ticket, carrying context.
- **Auto-resolve confidence**: tickets above a very high confidence bar and in a safe category get a fully auto-sent response (with heavy logging).
- **Macro suggestion**: map common drafts to canned macros and suggest the closest existing one instead of generating.
- **Feedback loop**: agents edit drafts; the edits become training signal for both the classifier and draft quality.
- **Queue load balancing**: factor current queue depth into routing for non-SLA-critical tickets.
