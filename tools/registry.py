from tools.read_tools import get_order, get_customer, get_product, search_knowledge_base
from tools.write_tools import check_refund_eligibility, issue_refund, send_reply, escalate

# ---------- OpenAI-compatible format (used by Groq, Gemini, OpenAI, HuggingFace) ----------
OPENAI_TOOL_SCHEMAS = [
    {
        "type": "function",
        "function": {
            "name": "get_order",
            "description": "Look up an order by order ID. Returns order_id, customer_id, product_id, quantity, amount, status (delivered/shipped/processing), order_date, delivery_date, return_deadline, refund_status, notes. Returns error if not found.",
            "parameters": {"type": "object", "properties": {"order_id": {"type": "string", "description": "Order ID e.g. ORD-1001"}}, "required": ["order_id"]}
        }
    },
    {
        "type": "function",
        "function": {
            "name": "get_customer",
            "description": "Look up a customer by email address. Returns customer_id, name, email, tier (vip/premium/standard), total_orders, total_spent, notes. The notes field may contain management pre-approvals. Returns error if not found.",
            "parameters": {"type": "object", "properties": {"email": {"type": "string", "description": "Customer email address"}}, "required": ["email"]}
        }
    },
    {
        "type": "function",
        "function": {
            "name": "get_product",
            "description": "Look up a product by product ID. Returns product_id, name, category, price, warranty_months, return_window_days, returnable, notes.",
            "parameters": {"type": "object", "properties": {"product_id": {"type": "string", "description": "Product ID e.g. P001"}}, "required": ["product_id"]}
        }
    },
    {
        "type": "function",
        "function": {
            "name": "search_knowledge_base",
            "description": "Search ShopWave's policy and FAQ knowledge base. Returns up to 3 relevant policy sections. Use for return policy, refund rules, warranty terms, cancellation policy, exchange policy, tier privileges.",
            "parameters": {"type": "object", "properties": {"query": {"type": "string", "description": "Search query e.g. 'return policy electronics' or 'warranty claim process'"}}, "required": ["query"]}
        }
    },
    {
        "type": "function",
        "function": {
            "name": "check_refund_eligibility",
            "description": "Check whether an order is eligible for a refund. Returns eligible (bool), reason, and amount. MUST be called before issue_refund. May fail with payment_service_timeout.",
            "parameters": {"type": "object", "properties": {"order_id": {"type": "string", "description": "Order ID to check"}}, "required": ["order_id"]}
        }
    },
    {
        "type": "function",
        "function": {
            "name": "issue_refund",
            "description": "Issue a refund for an order. IRREVERSIBLE. Only call after check_refund_eligibility confirmed eligible=true. Returns refund_id on success.",
            "parameters": {"type": "object", "properties": {"order_id": {"type": "string"}, "amount": {"type": "number", "description": "Refund amount in USD"}}, "required": ["order_id", "amount"]}
        }
    },
    {
        "type": "function",
        "function": {
            "name": "send_reply",
            "description": "Send a reply message to the customer for this ticket. Always call this as the final step. Address customer by first name. Be empathetic and clear.",
            "parameters": {"type": "object", "properties": {"ticket_id": {"type": "string"}, "message": {"type": "string", "description": "Full message to send to the customer"}}, "required": ["ticket_id", "message"]}
        }
    },
    {
        "type": "function",
        "function": {
            "name": "escalate",
            "description": "Escalate ticket to a human agent or specialist team. Use for: warranty claims, replacement requests, refunds >$200, fraud suspicion, conflicting data, confidence <0.6. Priority: low|medium|high|urgent.",
            "parameters": {"type": "object", "properties": {"ticket_id": {"type": "string"}, "summary": {"type": "string", "description": "Concise summary: issue, what was verified, recommended path"}, "priority": {"type": "string", "enum": ["low", "medium", "high", "urgent"]}}, "required": ["ticket_id", "summary", "priority"]}
        }
    }
]

# ---------- Anthropic format (used only by Anthropic SDK) ----------
ANTHROPIC_TOOL_SCHEMAS = [
    {
        "name": "get_order",
        "description": "Look up an order by order ID. Returns order_id, customer_id, product_id, quantity, amount, status (delivered/shipped/processing), order_date, delivery_date, return_deadline, refund_status, notes. Returns error if not found.",
        "input_schema": {"type": "object", "properties": {"order_id": {"type": "string", "description": "Order ID e.g. ORD-1001"}}, "required": ["order_id"]}
    },
    {
        "name": "get_customer",
        "description": "Look up a customer by email address. Returns customer_id, name, email, tier (vip/premium/standard), total_orders, total_spent, notes. The notes field may contain management pre-approvals. Returns error if not found.",
        "input_schema": {"type": "object", "properties": {"email": {"type": "string", "description": "Customer email address"}}, "required": ["email"]}
    },
    {
        "name": "get_product",
        "description": "Look up a product by product ID. Returns product_id, name, category, price, warranty_months, return_window_days, returnable, notes.",
        "input_schema": {"type": "object", "properties": {"product_id": {"type": "string", "description": "Product ID e.g. P001"}}, "required": ["product_id"]}
    },
    {
        "name": "search_knowledge_base",
        "description": "Search ShopWave's policy and FAQ knowledge base. Returns up to 3 relevant policy sections. Use for return policy, refund rules, warranty terms, cancellation policy, exchange policy, tier privileges.",
        "input_schema": {"type": "object", "properties": {"query": {"type": "string", "description": "Search query e.g. 'return policy electronics' or 'warranty claim process'"}}, "required": ["query"]}
    },
    {
        "name": "check_refund_eligibility",
        "description": "Check whether an order is eligible for a refund. Returns eligible (bool), reason, and amount. MUST be called before issue_refund. May fail with payment_service_timeout.",
        "input_schema": {"type": "object", "properties": {"order_id": {"type": "string", "description": "Order ID to check"}}, "required": ["order_id"]}
    },
    {
        "name": "issue_refund",
        "description": "Issue a refund for an order. IRREVERSIBLE. Only call after check_refund_eligibility confirmed eligible=true. Returns refund_id on success.",
        "input_schema": {"type": "object", "properties": {"order_id": {"type": "string"}, "amount": {"type": "number", "description": "Refund amount in USD"}}, "required": ["order_id", "amount"]}
    },
    {
        "name": "send_reply",
        "description": "Send a reply message to the customer for this ticket. Always call this as the final step. Address customer by first name. Be empathetic and clear.",
        "input_schema": {"type": "object", "properties": {"ticket_id": {"type": "string"}, "message": {"type": "string", "description": "Full message to send to the customer"}}, "required": ["ticket_id", "message"]}
    },
    {
        "name": "escalate",
        "description": "Escalate ticket to a human agent or specialist team. Use for: warranty claims, replacement requests, refunds >$200, fraud suspicion, conflicting data, confidence <0.6. Priority: low|medium|high|urgent.",
        "input_schema": {"type": "object", "properties": {"ticket_id": {"type": "string"}, "summary": {"type": "string", "description": "Concise summary: issue, what was verified, recommended path"}, "priority": {"type": "string", "enum": ["low", "medium", "high", "urgent"]}}, "required": ["ticket_id", "summary", "priority"]}
    }
]

TOOL_MAP = {
    "get_order": get_order,
    "get_customer": get_customer,
    "get_product": get_product,
    "search_knowledge_base": search_knowledge_base,
    "check_refund_eligibility": check_refund_eligibility,
    "issue_refund": issue_refund,
    "send_reply": send_reply,
    "escalate": escalate,
}
