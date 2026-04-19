import asyncio, json, logging, os
from pathlib import Path
from dotenv import load_dotenv
from agent.classifier import classify_ticket
from agent.llm_client import LLMClient
from agent.orchestrator import process_all_tickets
from agent.evaluator import compute_confidence, classify_resolution, extract_reasoning, extract_reply

load_dotenv()

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(name)s — %(message)s"
)
logger = logging.getLogger("main")

async def main():
    data_dir = Path(os.getenv("DATA_DIR", "data"))
    tickets_path = Path(os.getenv("TICKETS_FILE", data_dir / "tickets.json"))
    
    if not tickets_path.exists():
        logger.error(f"Tickets file not found at {tickets_path}")
        return

    tickets = json.loads(tickets_path.read_text())
    logger.info(f"Loaded {len(tickets)} tickets from {tickets_path}")

    # Initialize multi-provider LLM client (Groq → Gemini → OpenAI → Anthropic → HuggingFace)
    llm_client = LLMClient()
    logger.info(f"LLM fallback chain: {llm_client.providers}")

    Path("logs").mkdir(exist_ok=True)

    # Step 1: Classify all tickets (fast, local, before ReAct loop)
    classifications = {t["ticket_id"]: classify_ticket(t) for t in tickets}
    logger.info(f"Classified {len(tickets)} tickets. Starting concurrent processing...")

    # Step 2: Process all concurrently
    raw_results = await process_all_tickets(tickets, llm_client)

    # Step 3: Build audit log
    audit_log = []
    dead_letters = []

    for ticket, result in zip(tickets, raw_results):
        clf = classifications[ticket["ticket_id"]]
        if isinstance(result, Exception):
            entry = {"ticket_id": ticket["ticket_id"], "status": "dead_letter", "error": str(result)}
            dead_letters.append(entry)
            audit_log.append(entry)
            logger.error(f"Dead-letter: {ticket['ticket_id']} — {result}")
            continue

        if result.get("error"):
            entry = {
                "ticket_id": result["ticket_id"],
                "status": "dead_letter",
                "error": result["error"],
                "provider_used": result.get("provider_used", "unknown"),
            }
            dead_letters.append(entry)
            audit_log.append(entry)
            logger.error(f"Dead-letter: {result['ticket_id']} — {result['error']}")
            continue

        audit_log.append({
            "ticket_id": result["ticket_id"],
            "customer_email": result["customer_email"],
            "subject": ticket["subject"],
            "classification": {
                "category": clf.category,
                "urgency": clf.urgency,
                "resolvable": clf.resolvable
            },
            "resolution_type": classify_resolution(result["tool_calls"], result["final_response"]),
            "confidence_score": compute_confidence(result["tool_calls"], ticket),
            "tool_calls": result["tool_calls"],
            "tool_call_count": result["tool_call_count"],
            "reasoning_summary": extract_reasoning(result["final_response"]),
            "reply_sent": extract_reply(result["tool_calls"]),
            "processing_time_ms": result["processing_time_ms"],
            "provider_used": result.get("provider_used", "unknown"),
        })

    Path("logs/audit_log.json").write_text(json.dumps(audit_log, indent=2))
    if dead_letters:
        Path("logs/failed_tickets.json").write_text(json.dumps(dead_letters, indent=2))

    resolved  = sum(1 for e in audit_log if e.get("resolution_type") == "resolved")
    escalated = sum(1 for e in audit_log if e.get("resolution_type") == "escalated")
    clarified = sum(1 for e in audit_log if e.get("resolution_type") == "clarification_sent")
    failed    = sum(1 for e in audit_log if e.get("resolution_type") == "failed")
    dead_letter = len(dead_letters)

    print(f"\n{'='*52}")
    print(f"  ShopWave Support Agent — Run Complete")
    print(f"{'='*52}")
    print(f"  Resolved:        {resolved}")
    print(f"  Escalated:       {escalated}")
    print(f"  Clarification:   {clarified}")
    print(f"  Unhandled:       {failed}")
    print(f"  Dead-letter:     {dead_letter}")
    print(f"  Providers used:  {set(e.get('provider_used','?') for e in audit_log if 'provider_used' in e)}")
    print(f"  Audit log:       logs/audit_log.json")
    print(f"{'='*52}")

if __name__ == "__main__":
    asyncio.run(main())
