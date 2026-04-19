def compute_confidence(tool_calls: list, ticket: dict) -> float:
    if not tool_calls:
        return 0.1
    success_rate = sum(1 for t in tool_calls if t["success"]) / len(tool_calls)
    penalties = 0.0
    for t in tool_calls:
        out = t.get("output", {})
        if isinstance(out, dict) and "error" in out:
            if "not_found" in str(out["error"]):
                penalties += 0.2
            elif "timeout" in str(out["error"]):
                penalties += 0.1
    body_words = len(ticket.get("body", "").split())
    if body_words < 10:
        penalties += 0.15
    return round(max(0.0, min(1.0, success_rate - penalties)), 2)

def classify_resolution(tool_calls: list, final_response: str) -> str:
    tools_used = [t["tool"] for t in tool_calls]
    if "escalate" in tools_used:
        return "escalated"
    if "issue_refund" in tools_used:
        return "resolved"
    if "send_reply" in tools_used:
        msg = next((t["input"].get("message","") for t in tool_calls if t["tool"]=="send_reply"), "")
        if "?" in msg or "please provide" in msg.lower() or "could you" in msg.lower():
            return "clarification_sent"
        return "resolved"
    return "failed"

def extract_reasoning(final_response: str) -> str:
    for line in final_response.split("\n"):
        if "REASONING:" in line:
            return line.replace("REASONING:", "").strip()
    return final_response[:150] if final_response else "No reasoning captured."

def extract_reply(tool_calls: list) -> str:
    for t in reversed(tool_calls):
        if t["tool"] == "send_reply":
            return t["input"].get("message", "")
    return ""
