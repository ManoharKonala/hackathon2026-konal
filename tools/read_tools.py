import asyncio, json, random
from pathlib import Path
import os

DATA_DIR = Path(os.getenv("DATA_DIR", Path(__file__).parent.parent / "data"))
from models.schemas import Customer, Order, Product

def _load(filename: str) -> list:
    return json.loads((DATA_DIR / filename).read_text())

async def get_order(order_id: str) -> dict:
    r = random.random()
    if r < 0.15:
        await asyncio.sleep(2.5)
        raise asyncio.TimeoutError()
    orders = _load("orders.json")
    order = next((o for o in orders if o["order_id"] == order_id), None)
    if not order:
        return {"error": "order_not_found", "order_id": order_id}
    if r < 0.25:  # 10% malformed (after timeout check)
        order = dict(order)
        drop_key = random.choice(["delivery_date", "return_deadline", "notes"])
        order.pop(drop_key, None)
        return order
    return Order(**order).model_dump()

async def get_customer(email: str) -> dict:
    r = random.random()
    customers = _load("customers.json")
    customer = next((c for c in customers if c["email"] == email), None)
    if not customer:
        return {"error": "customer_not_found", "email": email}
    if r < 0.10:
        customer = dict(customer)
        customer.pop("tier", None)
        return customer
    return Customer(**customer).model_dump()

async def get_product(product_id: str) -> dict:
    if random.random() < 0.10:
        await asyncio.sleep(2.5)
        raise asyncio.TimeoutError()
    products = _load("products.json")
    product = next((p for p in products if p["product_id"] == product_id), None)
    if not product:
        return {"error": "product_not_found", "product_id": product_id}
    return Product(**product).model_dump()

async def search_knowledge_base(query: str) -> dict:
    kb_text = (DATA_DIR / "knowledge-base.md").read_text()
    sections = [s.strip() for s in kb_text.split("\n## ") if s.strip()]
    query_words = set(query.lower().split())
    scored = []
    for section in sections:
        score = sum(1 for w in query_words if w in section.lower())
        if score > 0:
            scored.append((score, section[:400]))
    scored.sort(key=lambda x: -x[0])
    results = [text for _, text in scored[:3]]
    return {"results": results, "query": query}
