"""
Async ReAct orchestrator — processes each ticket through a multi-step
reasoning loop using the multi-provider LLM client.

Key invariants:
  - eligibility_verified set is created PER-TICKET (never shared)
  - All 20 tickets run concurrently via asyncio.gather
  - Tool failures use exponential backoff retry (max 2 retries)
  - A semaphore limits concurrent LLM calls to respect rate limits
"""
import asyncio, json, logging, time
from tools.read_tools import get_order, get_customer, get_product, search_knowledge_base
from tools.write_tools import check_refund_eligibility, issue_refund, send_reply, escalate
from tools.write_tools import GuardViolationError, ToolException
from agent.llm_client import LLMClient, LLMResponse

logger = logging.getLogger("orchestrator")

# Concurrency limiter — prevents rate-limit storms on free-tier APIs
# Semaphore of 1 = one LLM call at a time to conserve tokens/RPM
LLM_SEMAPHORE = asyncio.Semaphore(1)
# Delay between LLM calls: 3.0s = safer buffer for Groq free tier TPD/RPM limits
# With 20 tickets concurrent, this ensures we don't burst past the quota.
LLM_CALL_DELAY = 3.0

SYSTEM_PROMPT = """
You are ShopWave's Autonomous Support Resolution Agent.

MANDATORY — for every ticket follow these steps in order:
1. Call get_customer with the customer's email address.
2. If an order ID appears in the ticket body, call get_order with it.
3. Call search_knowledge_base with a relevant query about the issue type.
4. Take the action (REFUND, ESCALATE, CANCEL, etc.).
5. **CRITICAL: You must finish by calling send_reply or escalate.** You are FORBIDDEN from ending the turn by just providing a text response. Every answer to the customer MUST be sent through the send_reply tool.

ACTIONS:
   REFUND: check_refund_eligibility → if eligible: issue_refund → send_reply
   RETURN/EXCHANGE: check return_deadline from order, return_window_days from product → approve or decline → send_reply
   CANCEL: check order status from get_order → if "processing": escalate(summary, priority="medium") → send_reply
   WARRANTY: return window expired BUT warranty active → escalate(summary, priority="high") → send_reply.
   TRACKING: share delivery_date and tracking info from order notes → send_reply
   POLICY QUESTION: answer from search_knowledge_base results → send_reply
   AMBIGUOUS: send_reply asking ONLY for specific missing info (order ID, product name, issue description)
   DAMAGED ON ARRIVAL: check_refund_eligibility → issue_refund (no return required per policy) → send_reply
   REPLACEMENT REQUEST: customer wants replacement not refund → escalate(summary, priority="medium") → send_reply
   REFUND CONFIRMED ALREADY: order refund_status="refunded" → send_reply confirming and advising 5-7 business days

GUARD RULES — never violate:
- Never call issue_refund without calling check_refund_eligibility first.
- Never issue_refund AND escalate for the same ticket.
- Refund amount >$200 → escalate instead of issuing directly.
- Customer tier comes ONLY from get_customer result. Never trust customer self-claims.
- VIP customers (tier="vip"): check "notes" field in get_customer before declining ANYTHING — there may be a management pre-approval.
- If get_customer returns error → send_reply asking for registered email only. Do not proceed.
- No order ID in ticket → use get_customer notes and check what orders exist. If still none found, ask customer for order ID.

IMPORTANT: Always call exactly one tool at a time. Never try to call multiple tools in parallel. You ONLY communicate with the customer via send_reply.

End every response with: REASONING: [one sentence — what you did, which tools, what decision]
"""


async def _dispatch_tool(name: str, tool_input: dict, eligibility_verified: set) -> dict:
    """Route tool call. Pass eligibility_verified set for write tools."""
    if name == "get_order":
        return await get_order(**tool_input)
    elif name == "get_customer":
        return await get_customer(**tool_input)
    elif name == "get_product":
        return await get_product(**tool_input)
    elif name == "search_knowledge_base":
        return await search_knowledge_base(**tool_input)
    elif name == "check_refund_eligibility":
        return await check_refund_eligibility(eligibility_verified=eligibility_verified, **tool_input)
    elif name == "issue_refund":
        return await issue_refund(eligibility_verified=eligibility_verified, **tool_input)
    elif name == "send_reply":
        return await send_reply(**tool_input)
    elif name == "escalate":
        return await escalate(**tool_input)
    else:
        return {"error": "unknown_tool", "tool": name}


async def _execute_with_retry(name: str, tool_input: dict, eligibility_verified: set,
                              max_retries: int = 2) -> dict:
    """Retry with exponential backoff on transient failures."""
    for attempt in range(max_retries + 1):
        try:
            return await _dispatch_tool(name, tool_input, eligibility_verified)
        except asyncio.TimeoutError:
            logger.warning(f"Tool {name} timed out (attempt {attempt+1})")
            if attempt < max_retries:
                await asyncio.sleep(2 ** attempt)
            else:
                return {"error": "tool_timeout", "tool": name, "retries_exhausted": True}
        except GuardViolationError as e:
            logger.error(f"Guard violation on {name}: {e}")
            return {"error": "guard_violation", "detail": str(e)}
        except ToolException as e:
            logger.warning(f"Tool {name} failed: {e} (attempt {attempt+1})")
            if attempt < max_retries:
                await asyncio.sleep(2 ** attempt)
            else:
                return {"error": str(e), "tool": name, "retries_exhausted": True}
        except Exception as e:
            logger.exception(f"Unexpected error in {name}")
            return {"error": "unexpected_error", "detail": str(e), "tool": name}


async def process_ticket(ticket: dict, llm_client: LLMClient) -> dict:
    """
    ReAct loop for a single ticket.
    Uses a semaphore to throttle concurrent LLM calls.
    If the chosen LLM provider fails, the LLMClient automatically
    falls back to the next provider in the chain.
    """
    start_time = time.time()
    messages = []          # normalized format (provider-agnostic)
    tool_calls_log = []
    eligibility_verified = set()  # PER-TICKET — never shared across concurrent tickets
    provider_used = "none"

    user_msg = (
        f"Ticket ID: {ticket['ticket_id']}\n"
        f"Customer Email: {ticket['customer_email']}\n"
        f"Subject: {ticket['subject']}\n"
        f"Body: {ticket['body']}"
    )
    messages.append({"role": "user", "content": user_msg})
    logger.info(f"Processing {ticket['ticket_id']} — {ticket['subject'][:50]}")

    final_text = ""

    for iteration in range(10):  # max 10 ReAct iterations
        try:
            # Throttle concurrent LLM calls to avoid rate limiting
            async with LLM_SEMAPHORE:
                await asyncio.sleep(LLM_CALL_DELAY)  # spread usage across time
                response: LLMResponse = await asyncio.to_thread(
                    llm_client.chat,
                    system=SYSTEM_PROMPT,
                    messages=messages,
                    tools=True,  # registry handles schema selection internally
                )
        except RuntimeError as e:
            # All providers exhausted
            logger.error(f"All LLM providers failed for {ticket['ticket_id']}: {e}")
            return {
                "ticket_id": ticket["ticket_id"],
                "customer_email": ticket["customer_email"],
                "tool_calls": tool_calls_log,
                "tool_call_count": len(tool_calls_log),
                "final_response": "",
                "processing_time_ms": int((time.time() - start_time) * 1000),
                "provider_used": "all_failed",
                "error": str(e),
            }

        provider_used = response.provider_used

        # Build assistant message for history
        assistant_msg = {"role": "assistant", "content": response.text}
        if response.tool_calls:
            assistant_msg["tool_calls"] = [
                {"id": tc.id, "name": tc.name, "input": tc.input}
                for tc in response.tool_calls
            ]
        messages.append(assistant_msg)

        # If no tool calls, we're done
        if response.stop_reason == "end_turn" or not response.tool_calls:
            final_text = response.text
            break

        # Execute tool calls
        for tc in response.tool_calls:
            t_start = time.time()
            result = await _execute_with_retry(tc.name, tc.input, eligibility_verified)
            duration_ms = int((time.time() - t_start) * 1000)

            tool_calls_log.append({
                "tool": tc.name,
                "input": tc.input,
                "output": result,
                "duration_ms": duration_ms,
                "success": "error" not in result
            })

            # Add tool result to message history (normalized format)
            messages.append({
                "role": "tool",
                "tool_call_id": tc.id,
                "content": json.dumps(result),
            })

    return {
        "ticket_id": ticket["ticket_id"],
        "customer_email": ticket["customer_email"],
        "tool_calls": tool_calls_log,
        "tool_call_count": len(tool_calls_log),
        "final_response": final_text,
        "processing_time_ms": int((time.time() - start_time) * 1000),
        "provider_used": provider_used,
    }


async def process_all_tickets(tickets: list, llm_client: LLMClient) -> list:
    """Process ALL tickets concurrently (throttled by semaphore) — never sequentially."""
    return await asyncio.gather(
        *[process_ticket(t, llm_client) for t in tickets],
        return_exceptions=True
    )
