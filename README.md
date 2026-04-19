# ShopWave — Autonomous Support Resolution Agent

> **Ksolves Hackathon 2026** — Agentic AI Engineering Challenge

An async Python agent that ingests 20 customer support tickets, classifies them, resolves them autonomously through a multi-step ReAct reasoning loop, and produces a full audit trail — all with a single command.

---

## Quick Start

```bash
# 1. Clone & enter
git clone https://github.com/<your-name>/hackathon2026-<your-name>.git
cd shopwave-agent

# 2. Configure API keys (set at least ONE)
cp .env.example .env
# Edit .env — add your Groq/Gemini/OpenAI/Anthropic/HuggingFace key(s)

# 3. Install dependencies
pip install -r requirements.txt

# 4. Run the agent
python main.py
```

Output: `logs/audit_log.json` (all 20 tickets) and `logs/failed_tickets.json` (dead-letter queue).

---

## Tech Stack

| Component | Technology |
|---|---|
| Language | Python 3.11 |
| Concurrency | `asyncio` — all 20 tickets processed simultaneously via `asyncio.gather` |
| LLM Providers | **Groq** → **Gemini** → **OpenAI** → **Anthropic** → **HuggingFace** (tiered fallback) |
| SDKs | 2 only: `openai` SDK (for Groq/Gemini/OpenAI/HF via `base_url`) + `anthropic` SDK |
| Validation | Pydantic v2 — strict schema enforcement on all tool responses |
| Secrets | `python-dotenv` — keys loaded from `.env`, never hardcoded |
| Container | Docker (optional) |

---

## Architecture

![Architecture Diagram](architecture.png)

### How it works

1. **Ingest**: `main.py` loads `data/tickets.json` (20 tickets).
2. **Classify & Triage**: `agent/classifier.py` pre-classifies each ticket using rule-based regex + keyword matching (fraud detection, category assignment, urgency scoring) — zero LLM cost.
3. **ReAct Loop**: `agent/orchestrator.py` runs all 20 tickets concurrently. Each ticket enters a multi-step reasoning loop where the LLM decides which tools to call.
4. **Tool Dispatch**: 8 mock tools simulate real backend services with realistic failure injection (15% timeouts, 10% malformed data, 20% payment service failures).
5. **Retry & Backoff**: Tool failures are retried with exponential backoff (1s → 2s). LLM failures trigger automatic provider fallback.
6. **Evaluate**: `agent/evaluator.py` scores confidence, classifies resolution type, and extracts reasoning.
7. **Audit**: Full `audit_log.json` with tool calls, reasoning, confidence scores, and `provider_used` per ticket.

### Concurrency Model

`asyncio.gather` runs all 20 tickets simultaneously. Each ticket has its own `eligibility_verified` set — this prevents cross-ticket guard bypass even under concurrent execution.

### How Failures Are Handled

- **Tool timeout**: Retry 2× with exponential backoff → dead-letter if exhausted
- **Malformed data**: Partial results passed to LLM for best-effort reasoning
- **Guard violation**: Blocked, error returned to LLM to self-correct
- **LLM rate limit/error**: Automatic fallback to next provider in chain
- **All providers down**: Ticket sent to `logs/failed_tickets.json` dead-letter queue

---

## Sample `audit_log.json` Entry

```json
{
  "ticket_id": "TKT-001",
  "customer_email": "alice.johnson@email.com",
  "subject": "Refund request for headphones",
  "classification": {
    "category": "refund",
    "urgency": "medium",
    "resolvable": "auto"
  },
  "resolution_type": "resolved",
  "confidence_score": 0.85,
  "tool_calls": [
    {"tool": "get_customer", "input": {"email": "alice.johnson@email.com"}, "success": true, "duration_ms": 12},
    {"tool": "get_order", "input": {"order_id": "ORD-1001"}, "success": true, "duration_ms": 8},
    {"tool": "search_knowledge_base", "input": {"query": "refund policy electronics"}, "success": true, "duration_ms": 5},
    {"tool": "check_refund_eligibility", "input": {"order_id": "ORD-1001"}, "success": true, "duration_ms": 15},
    {"tool": "issue_refund", "input": {"order_id": "ORD-1001", "amount": 129.99}, "success": true, "duration_ms": 22},
    {"tool": "send_reply", "input": {"ticket_id": "TKT-001", "message": "Hi Alice, your refund of $129.99 has been processed..."}, "success": true, "duration_ms": 3}
  ],
  "tool_call_count": 6,
  "reasoning_summary": "Verified customer, checked order eligibility, issued refund within return window, sent confirmation.",
  "reply_sent": "Hi Alice, your refund of $129.99 has been processed...",
  "processing_time_ms": 2340,
  "provider_used": "groq"
}
```

---

## Project Structure

```
shopwave-agent/
├── main.py                    # Entry point — python main.py
├── agent/
│   ├── classifier.py          # Pre-classify tickets (rule-based)
│   ├── llm_client.py          # Multi-provider LLM client (2-SDK fallback)
│   ├── orchestrator.py        # Async ReAct loop
│   └── evaluator.py           # Confidence scoring + resolution classification
├── tools/
│   ├── registry.py            # Tool schemas (OpenAI + Anthropic formats)
│   ├── read_tools.py          # get_order, get_customer, get_product, search_knowledge_base
│   └── write_tools.py         # check_refund_eligibility, issue_refund, send_reply, escalate
├── models/
│   └── schemas.py             # Pydantic models
├── data/                      # Mock JSON data files
├── logs/                      # Auto-generated audit & dead-letter logs
├── .env.example               # API key template
├── .gitignore
├── Dockerfile
├── requirements.txt
├── failure_modes.md           # 7 documented failure scenarios
├── README.md
└── architecture.png           # System architecture diagram
```

---

## Docker (Optional)

```bash
docker build -t shopwave-agent .
docker run --env-file .env shopwave-agent
```
