from pydantic import BaseModel
from typing import Optional

class Customer(BaseModel):
    customer_id: str
    name: str
    email: str
    phone: str
    tier: str
    member_since: str
    total_orders: int
    total_spent: float
    notes: str

class Product(BaseModel):
    product_id: str
    name: str
    category: str
    price: float
    warranty_months: int
    return_window_days: int
    returnable: bool
    notes: str

class Order(BaseModel):
    order_id: str
    customer_id: str
    product_id: str
    quantity: int
    amount: float
    status: str
    order_date: str
    delivery_date: Optional[str] = None
    return_deadline: Optional[str] = None
    refund_status: Optional[str] = None
    notes: str

class Classification(BaseModel):
    category: str    # refund|return|cancel|exchange|tracking|warranty|policy_question|fraud_flag|ambiguous
    urgency: str     # low|medium|high|critical
    resolvable: str  # auto|escalate|clarify_needed
