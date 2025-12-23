"""Placeholder external service clients used by the Maddie AI bot."""

from __future__ import annotations

import random
import uuid
from dataclasses import dataclass
from typing import Any, Dict


class SupportAPIError(RuntimeError):
    """Raised whenever a downstream service fails."""


@dataclass
class OrderServiceClient:
    """Simulated order APIs."""

    def create_order(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        if not payload.get("service_type"):
            raise SupportAPIError("service_type missing")
        order_id = f"ORD-{uuid.uuid4().hex[:8].upper()}"
        return {
            "order_id": order_id,
            "status": "created",
            "amount": 799.0,
            "message": f"Order {order_id} created successfully.",
        }

    def cancel_order(self, order_id: str) -> Dict[str, Any]:
        if order_id.startswith("ERR"):
            raise SupportAPIError("Unable to cancel order at this time.")
        return {"order_id": order_id, "status": "cancelled"}

    def reschedule_order(self, order_id: str, date: str, time: str) -> Dict[str, Any]:
        return {
            "order_id": order_id,
            "status": "rescheduled",
            "date": date,
            "time": time,
        }

    def track_order(self, order_id: str) -> Dict[str, Any]:
        return {
            "order_id": order_id,
            "provider_status": random.choice(["en route", "on site", "delayed"]),
        }


@dataclass
class PaymentServiceClient:
    """Pretend payment processor."""

    base_url: str = "https://pay.maddie.ai"

    def generate_payment_link(self, order_id: str, amount: float) -> Dict[str, Any]:
        payment_id = uuid.uuid4().hex[:10]
        return {
            "order_id": order_id,
            "payment_state": "pending",
            "payment_link": f"{self.base_url}/pay/{payment_id}?amount={amount}",
        }

    def poll_payment(self, order_id: str) -> Dict[str, Any]:
        # randomly mark payments as paid to simulate webhook callback
        status = random.choice(["pending", "paid"])
        receipt_url = f"{self.base_url}/receipt/{order_id.lower()}"
        return {
            "order_id": order_id,
            "payment_state": status,
            "receipt_url": receipt_url if status == "paid" else None,
        }


@dataclass
class ZendeskClient:
    """Stub ticketing client."""

    def create_ticket(self, subject: str, description: str) -> Dict[str, Any]:
        ticket_id = f"ZD-{uuid.uuid4().hex[:6]}"
        return {
            "ticket_id": ticket_id,
            "status": "open",
            "url": f"https://support.maddie.ai/tickets/{ticket_id}",
            "subject": subject,
            "description": description,
        }

