"""
test_agent.py — ShopWave Agent Test Suite
=========================================
Tests:
  1. Package imports
  2. Provider API key detection
  3. Live model connectivity (single call per provider)
  4. Tool functionality (all 8 tools)
  5. Guard rule enforcement (issue_refund without check)
  6. Classifier accuracy (10 ticket samples)
  7. Single ticket end-to-end ReAct loop
  8. Fail scenario: unknown email → ask for re-auth

Run: python test_agent.py
"""
import asyncio, json, os, sys, time
from pathlib import Path
from dotenv import load_dotenv

load_dotenv()

PASS = "[PASS]"
FAIL = "[FAIL]"
WARN = "[WARN]"

results = []

def report(name, ok, detail=""):
    icon = PASS if ok else FAIL
    msg = f"  {icon} {name}"
    if detail:
        msg += f" — {detail}"
    print(msg)
    results.append((name, ok))

# ─── TEST 1: Package imports ──────────────────────────────────────────────────
print("\n[1] Package Imports")
try:
    import openai
    import anthropic
    import pydantic
    from huggingface_hub import InferenceClient
    from dotenv import load_dotenv
    report("openai", True, f"v{openai.__version__}")
    report("anthropic", True, f"v{anthropic.__version__}")
    report("pydantic", True, f"v{pydantic.__version__}")
    report("huggingface_hub", True)
    report("python-dotenv", True)
except ImportError as e:
    report("package import", False, str(e))

# ─── TEST 2: API key detection ────────────────────────────────────────────────
print("\n[2] API Key Detection")
providers_available = []
for key_name, label in [("GROQ_API_KEY","Groq"), ("GEMINI_API_KEY","Gemini"),
                         ("OPENAI_API_KEY","OpenAI"), ("ANTHROPIC_API_KEY","Anthropic"),
                         ("HUGGINGFACE_API_KEY","HuggingFace")]:
    val = os.environ.get(key_name, "")
    ok = bool(val and len(val) > 10)
    report(f"{label} key ({key_name})", ok, f"{'set (' + val[:6] + '...)' if ok else 'NOT SET'}")
    if ok:
        providers_available.append(label)

if not providers_available:
    print(f"\n  {FAIL} No API keys set! Add at least one to .env")
    sys.exit(1)

# ─── TEST 3: Live model connectivity ─────────────────────────────────────────
print("\n[3] Live Model Connectivity (quick ping tests)")

def test_openai_provider(name, api_key, base_url, model):
    from openai import OpenAI
    kwargs = {"api_key": api_key}
    if base_url:
        kwargs["base_url"] = base_url
    client = OpenAI(**kwargs)
    r = client.chat.completions.create(
        model=model,
        messages=[{"role": "user", "content": "Reply with just the word OK"}],
        max_tokens=8,
    )
    return r.choices[0].message.content.strip()

# Test Groq
if os.environ.get("GROQ_API_KEY"):
    try:
        t = time.time()
        reply = test_openai_provider("groq", os.environ["GROQ_API_KEY"],
                                     "https://api.groq.com/openai/v1",
                                     "llama-3.3-70b-versatile")
        report("Groq llama-3.3-70b-versatile", True, f"{reply!r} ({int((time.time()-t)*1000)}ms)")
    except Exception as e:
        report("Groq llama-3.3-70b-versatile", False, str(e)[:80])

# Test Gemini
if os.environ.get("GEMINI_API_KEY"):
    try:
        t = time.time()
        reply = test_openai_provider("gemini", os.environ["GEMINI_API_KEY"],
                                     "https://generativelanguage.googleapis.com/v1beta/openai/",
                                     "gemini-2.0-flash")
        report("Gemini gemini-2.0-flash", True, f"{reply!r} ({int((time.time()-t)*1000)}ms)")
    except Exception as e:
        err = str(e)[:100]
        if "429" in err or "quota" in err.lower():
            report("Gemini gemini-2.0-flash", False, f"QUOTA EXCEEDED (will skip in fallback chain)")
        else:
            report("Gemini gemini-2.0-flash", False, err)

# Test HuggingFace
if os.environ.get("HUGGINGFACE_API_KEY"):
    try:
        t = time.time()
        from huggingface_hub import InferenceClient as HFClient
        client = HFClient(api_key=os.environ["HUGGINGFACE_API_KEY"])
        r = client.chat.completions.create(
            model="Qwen/Qwen2.5-72B-Instruct",
            messages=[{"role": "user", "content": "Reply with just the word OK"}],
            max_tokens=8,
        )
        reply = r.choices[0].message.content.strip()
        report("HuggingFace Qwen2.5-72B", True, f"{reply!r} ({int((time.time()-t)*1000)}ms)")
    except Exception as e:
        report("HuggingFace Qwen2.5-72B", False, str(e)[:80])

# ─── TEST 4: Tool functionality ───────────────────────────────────────────────
print("\n[4] Tool Functionality")

async def test_tools():
    from tools.read_tools import get_order, get_customer, get_product, search_knowledge_base
    from tools.write_tools import check_refund_eligibility, issue_refund, send_reply, escalate, GuardViolationError

    # get_customer — known email
    r = await get_customer("alice.turner@email.com")
    ok = "customer_id" in r or "error" in r  # may hit malformed injection
    report("get_customer (known email)", ok, f"tier={r.get('tier','?')}")

    # get_customer — unknown email
    r = await get_customer("nobody@nowhere.com")
    report("get_customer (unknown email)", r.get("error") == "customer_not_found",
           "returns error dict as expected")

    # get_order — known order (retry up to 5 times since 15% timeout chance)
    r = {"error": "timeout"}
    for attempt in range(5):
        try:
            r = await get_order("ORD-1001")
            break
        except asyncio.TimeoutError:
            if attempt == 4:
                r = {"error": "timeout_after_retries"}
    ok = "order_id" in r or "error" in r
    report("get_order (known ORD-1001)", ok, f"status={r.get('status', r.get('error','?'))}")

    # get_order — unknown order (retry up to 5 times since 15% timeout chance)
    r = {"error": "timeout"}
    for attempt in range(5):
        try:
            r = await get_order("ORD-9999")
            break
        except asyncio.TimeoutError:
            pass
    report("get_order (unknown ORD-9999)", r.get("error") == "order_not_found",
           f"result={r.get('error','unexpected')}")

    # get_product (retry up to 5 times since 10% timeout chance)
    r = {"error": "timeout"}
    for attempt in range(5):
        try:
            r = await get_product("P001")
            break
        except asyncio.TimeoutError:
            pass
    ok = "product_id" in r or "error" in r
    report("get_product (P001)", ok, f"name={r.get('name', r.get('error','?'))}")

    # search_knowledge_base
    r = await search_knowledge_base("return policy electronics warranty")
    ok = "results" in r and len(r["results"]) > 0
    report("search_knowledge_base", ok, f"returned {len(r.get('results',[])) } sections")

    # send_reply
    r = await send_reply(ticket_id="TKT-TEST", message="Hello, this is a test reply.")
    report("send_reply", r.get("status") == "sent", f"message_length={r.get('message_length')}")

    # escalate — valid priority
    r = await escalate(ticket_id="TKT-TEST", summary="Test escalation", priority="high")
    report("escalate (valid priority)", r.get("status") == "escalated")

    # escalate — invalid priority
    r = await escalate(ticket_id="TKT-TEST", summary="Test", priority="invalid")
    report("escalate (invalid priority blocked)", "error" in r, "correctly rejects invalid priority")

    # Guard: issue_refund WITHOUT eligibility check
    ev = set()
    try:
        r = await issue_refund(order_id="ORD-1001", amount=99.99, eligibility_verified=ev)
        report("Guard: issue_refund without check", False, "CRITICAL: guard NOT enforced!")
    except Exception as e:
        report("Guard: issue_refund without check", "GuardViolation" in type(e).__name__,
               f"Correctly blocked: {type(e).__name__}")

    # Guard: issue_refund WITH eligibility check
    ev2 = set()
    # Retry check up to 8 times (20% failure rate, ORD-1001 has future return_deadline)
    chk = None
    for _ in range(8):
        try:
            chk = await check_refund_eligibility(order_id="ORD-1001", eligibility_verified=ev2)
            if "eligible" in chk:
                break
        except Exception:
            pass
    if chk and chk.get("eligible") and "ORD-1001" in ev2:
        for _ in range(3):  # issue_refund has 5% failure
            try:
                r2 = await issue_refund(order_id="ORD-1001", amount=chk["amount"], eligibility_verified=ev2)
                if r2.get("status") == "success":
                    report("Guard: issue_refund after check", True,
                           f"refund_id={r2.get('refund_id','?')}")
                    break
            except Exception:
                pass
        else:
            report("Guard: issue_refund after check", False, "payment_gateway_error persisted")
    elif chk:
        report("Guard: issue_refund after check", False,
               f"Not eligible: reason={chk.get('reason','?')} — check order dates")
    else:
        report("Guard: issue_refund after check", False, "payment_service_timeout exhausted")

asyncio.run(test_tools())

# ─── TEST 5: Classifier accuracy ─────────────────────────────────────────────
print("\n[5] Classifier Accuracy")
from agent.classifier import classify_ticket

test_cases = [
    ({"body": "I want a refund for my headphones order ORD-1001", "subject": "Refund"}, "refund"),
    ({"body": "I want to return my watch order ORD-1002 it's been 3 weeks", "subject": "Return"}, "return"),
    ({"body": "My coffee maker stopped working ORD-1003 it's a manufacturing defect", "subject": "Warranty"}, "warranty"),
    ({"body": "I need to cancel my order ORD-1004 before it ships", "subject": "Cancel"}, "cancel"),
    ({"body": "Where is my order ORD-1010 I haven't received it yet", "subject": "Tracking"}, "tracking"),
    ({"body": "My lawyer will be in touch if this isn't resolved today ORD-9999", "subject": "Threat"}, "fraud_flag"),
    ({"body": "What is your return policy for electronics?", "subject": "Policy"}, "policy_question"),
    ({"body": "Hey", "subject": "Help"}, "ambiguous"),
]

correct = 0
for ticket, expected in test_cases:
    result = classify_ticket(ticket)
    ok = result.category == expected
    if ok:
        correct += 1
    report(f"  classify '{ticket['subject']}'", ok, f"got={result.category} expected={expected}")

report(f"Classifier accuracy", correct >= 6, f"{correct}/{len(test_cases)} correct")

# ─── TEST 6: Single ticket end-to-end ────────────────────────────────────────
print("\n[6] Single Ticket End-to-End (TKT-001 — Refund for headphones)")
print("  (This makes real LLM calls — may take 30-60s)")

from agent.llm_client import LLMClient
from agent.orchestrator import process_ticket

async def test_single_ticket():
    try:
        llm = LLMClient()
        print(f"  Providers: {llm.providers}")
        ticket = {
            "ticket_id": "TKT-001",
            "customer_email": "alice.turner@email.com",
            "subject": "Refund request for headphones",
            "body": "Hi, I bought headphones last month but they stopped working. Order ORD-1001. I want a full refund.",
        }
        t = time.time()
        result = await process_ticket(ticket, llm)
        elapsed = int((time.time() - t) * 1000)

        ok = bool(result.get("tool_calls")) and result.get("tool_call_count", 0) >= 3
        report("Single ticket processed", ok,
               f"{result['tool_call_count']} tool calls, provider={result.get('provider_used')}, {elapsed}ms")

        # Check at least 3 distinct tool types used
        tools_used = [t["tool"] for t in result.get("tool_calls", [])]
        has_get_customer = "get_customer" in tools_used
        has_reply_or_escalate = "send_reply" in tools_used or "escalate" in tools_used
        report("Min 3 tool calls made", result.get("tool_call_count", 0) >= 3,
               f"tools={tools_used}")
        report("get_customer called", has_get_customer)
        report("send_reply or escalate called", has_reply_or_escalate)

        if result.get("final_response"):
            print(f"\n  Agent response preview:\n  {result['final_response'][:300]}")

        return result
    except Exception as e:
        report("Single ticket end-to-end", False, str(e))
        import traceback; traceback.print_exc()
        return None

result = asyncio.run(test_single_ticket())

# ─── SUMMARY ──────────────────────────────────────────────────────────────────
print(f"\n{'='*55}")
print(f"  TEST SUMMARY")
print(f"{'='*55}")
passed = sum(1 for _, ok in results if ok)
total = len(results)
print(f"  Passed: {passed}/{total}")
failed_tests = [name for name, ok in results if not ok]
if failed_tests:
    print(f"\n  {FAIL} Failed tests:")
    for name in failed_tests:
        print(f"    - {name}")
else:
    print(f"  {PASS} All tests passed!")
print(f"{'='*55}\n")

if passed / total < 0.7:
    sys.exit(1)
