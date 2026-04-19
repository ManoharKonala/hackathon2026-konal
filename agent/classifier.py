import re
from models.schemas import Classification

FRAUD_SIGNALS = [
    "my lawyer", "legal action", "dispute with my bank", "premium member",
    "instant refund", "without questions", "chargeback"
]

CATEGORY_RULES = {
    "cancel":           ["cancel", "cancellation"],
    "tracking":         ["where is my order", "where is my", "haven't received", "tracking"],
    "warranty":         ["warranty", "stopped working", "defect", "manufacturing"],
    "policy_question":  ["what is your return policy", "return policy", "how long", "do you offer"],
    "refund":           ["refund", "money back", "reimburs"],
    "return":           ["return", "send back", "give back"],
    "exchange":         ["exchange", "wrong size", "wrong colour", "wrong color", "swap"],
}

def classify_ticket(ticket: dict) -> Classification:
    body = (ticket.get("body", "") + " " + ticket.get("subject", "")).lower()

    # Fraud check first — highest priority
    for signal in FRAUD_SIGNALS:
        if signal in body:
            return Classification(
                category="fraud_flag",
                urgency="high",
                resolvable="escalate"
            )

    # Rule-based category BEFORE ambiguity check — keyword matches trump length heuristic.
    # A short-but-clear message like "what is your return policy?" should be policy_question,
    # not "ambiguous", even if it's under 12 words.
    for category, keywords in CATEGORY_RULES.items():
        if any(kw in body for kw in keywords):
            urgency = "high" if any(w in body for w in ["urgent", "immediately", "asap", "broken", "damaged"]) else "medium"
            resolvable = "escalate" if category == "warranty" else "auto"
            return Classification(category=category, urgency=urgency, resolvable=resolvable)

    # Ambiguous: no keyword match AND (very short body OR no order ID)
    has_order_id = bool(re.search(r'ORD-\d+', ticket.get("body", ""), re.IGNORECASE))
    if len(ticket.get("body", "").split()) < 12 and not has_order_id:
        return Classification(
            category="ambiguous",
            urgency="low",
            resolvable="clarify_needed"
        )

    return Classification(category="ambiguous", urgency="low", resolvable="clarify_needed")
