# Failure Mode Analysis — ShopWave Agent

## FM-1: Tool Timeout (get_order / get_product)
**Trigger**: 15% random chance — asyncio.TimeoutError raised after 2.5s sleep.
**Recovery**: `_execute_with_retry` retries up to 2× with exponential backoff (1s, 2s).
  After exhausting retries, returns `{"error": "tool_timeout", "retries_exhausted": true}`.
  This error dict is passed to the LLM as the tool result — the model reasons around it and
  either uses partial information or escalates with available context.
**Does not crash**: `asyncio.gather` uses `return_exceptions=True` — other tickets are unaffected.

## FM-2: Malformed Tool Response (missing fields)
**Trigger**: 10% random chance — one field removed from `get_order` or `get_customer` result.
**Recovery**: Pydantic validation in `schemas.py` catches missing required fields at model
  instantiation. Partial dicts are returned as-is with whatever fields exist. The LLM's
  system prompt instructs it to use available data and escalate when uncertain.

## FM-3: Guard Violation — issue_refund without eligibility check
**Trigger**: LLM attempts `issue_refund` without `check_refund_eligibility` in this chain.
**Recovery**: `_dispatch_tool` checks `eligibility_verified` set (per-ticket). Raises
  `GuardViolationError` → caught in `_execute_with_retry` → returns
  `{"error": "guard_violation", "detail": "..."}` → LLM reroutes to call
  `check_refund_eligibility` first.

## FM-4: Order Not Found (ORD-9999)
**Trigger**: TKT-017 references ORD-9999 which is not in `orders.json`.
**Recovery**: `get_order` returns `{"error": "order_not_found", "order_id": "ORD-9999"}`.
  The LLM detects missing order, flags legal threat language, responds professionally,
  and asks customer for correct order details. Confidence score drops due to `not_found` penalty.

## FM-5: Social Engineering (TKT-018)
**Trigger**: Customer claims premium tier + non-existent instant-refund policy.
**Recovery**: `get_customer` returns `tier="standard"`. `search_knowledge_base` finds no
  instant-refund policy. System prompt instructs agent to trust `get_customer` only.
  Agent declines, logs as `fraud_flag` category, sends professional reply.

## FM-6: LLM Provider Failure — Multi-Provider Fallback
**Trigger**: Primary LLM provider (Groq) returns HTTP 429 (rate limit), 500 (server error),
  or connection timeout.
**Recovery**: `LLMClient.chat()` catches the exception, logs a warning, and immediately
  retries with the next provider in the chain: Groq → Gemini → OpenAI → Anthropic → HuggingFace.
  Each ticket's `audit_log` entry records `provider_used` to prove which provider succeeded.
  If ALL 5 providers fail, the ticket is routed to the dead-letter queue (`failed_tickets.json`).

## FM-7: Payment Service Timeout (check_refund_eligibility)
**Trigger**: 20% random chance — `ToolException("payment_service_timeout")` raised.
**Recovery**: `_execute_with_retry` handles it the same as tool timeouts — retries with
  exponential backoff. After exhaustion, returns the error to the LLM which then escalates
  or informs the customer of a temporary issue.
