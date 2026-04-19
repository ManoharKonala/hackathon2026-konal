import asyncio, json, random, uuid
from pathlib import Path
import os

DATA_DIR = Path(os.getenv("DATA_DIR", Path(__file__).parent.parent / "data"))

class ToolException(Exception):
    pass

class GuardViolationError(Exception):
    pass

def _load_orders() -> list:
    # Loads directly from file — no failure injection, used by internal logic only
    return json.loads((DATA_DIR / "orders.json").read_text())

async def check_refund_eligibility(order_id: str, eligibility_verified: set) -> dict:
    """eligibility_verified is a per-ticket set passed in from the orchestrator."""
    if random.random() < 0.20:
        raise ToolException("payment_service_timeout")
    
    orders = _load_orders()
    order = next((o for o in orders if o["order_id"] == order_id), None)
    
    if not order:
        return {"eligible": False, "reason": "order_not_found", "amount": 0.0}
    if order.get("refund_status") == "refunded":
        return {"eligible": False, "reason": "already_refunded", "amount": 0.0}
    if order.get("status") in ("shipped", "processing"):
        return {"eligible": False, "reason": "not_yet_delivered", "amount": 0.0}
    if not order.get("return_deadline"):
        return {"eligible": False, "reason": "no_return_deadline", "amount": 0.0}
    
    from datetime import date
    deadline = date.fromisoformat(order["return_deadline"])
    if date.today() > deadline:
        return {"eligible": False, "reason": "return_window_expired", "amount": 0.0}
    
    eligibility_verified.add(order_id)
    return {"eligible": True, "reason": "within_return_window", "amount": order["amount"]}

async def issue_refund(order_id: str, amount: float, eligibility_verified: set) -> dict:
    """eligibility_verified is a per-ticket set passed in from the orchestrator."""
    if order_id not in eligibility_verified:
        raise GuardViolationError(
            f"check_refund_eligibility must be called for {order_id} before issue_refund"
        )
    if random.random() < 0.05:
        raise ToolException("payment_gateway_error")
    return {
        "status": "success",
        "refund_id": f"REF-{uuid.uuid4().hex[:8].upper()}",
        "order_id": order_id,
        "amount": amount
    }

async def send_reply(ticket_id: str, message: str) -> dict:
    return {"status": "sent", "ticket_id": ticket_id, "message_length": len(message)}

async def escalate(ticket_id: str, summary: str, priority: str) -> dict:
    valid = {"low", "medium", "high", "urgent"}
    if priority not in valid:
        return {"error": "invalid_priority", "valid_values": list(valid)}
    return {"status": "escalated", "ticket_id": ticket_id, "priority": priority}
