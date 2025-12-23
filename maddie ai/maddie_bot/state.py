"""Shared state objects for the Maddie AI support bot."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Literal, Optional, TypedDict


@dataclass
class ServiceRecord:
    """Represents a past or upcoming service booking."""

    service_id: str
    service_type: str
    date: str
    status: str
    price: float
    address: str
    notes: Optional[str] = None


@dataclass
class CustomerProfile:
    """Minimal customer profile structure used by the bot."""

    customer_id: str
    first_name: str
    last_name: str
    email: str
    phone_number: str
    preferences: Dict[str, Any] = field(default_factory=dict)
    service_history: List[ServiceRecord] = field(default_factory=list)

    @property
    def last_service(self) -> Optional[ServiceRecord]:
        return self.service_history[0] if self.service_history else None


ConversationRole = Literal["system", "bot", "user"]


@dataclass
class ConversationTurn:
    """Structure for storing conversation history."""

    role: ConversationRole
    content: str


IntentName = Literal[
    "book_service",
    "cancel_order",
    "request_refund",
    "reschedule_service",
    "track_provider",
    "view_invoice",
    "support_handoff",
]


class IntentPayload(TypedDict, total=False):
    name: IntentName
    confidence: float
    slots: Dict[str, Any]
    rationale: str


class ValidationResult(TypedDict, total=False):
    is_valid: bool
    missing_fields: List[str]
    gathered_fields: Dict[str, Any]
    summary: str


class OrderResult(TypedDict, total=False):
    order_id: str
    status: str
    message: str
    price: float
    payment_link: Optional[str]


class PaymentStatus(TypedDict, total=False):
    order_id: str
    payment_state: Literal["pending", "paid", "failed"]
    receipt_url: Optional[str]
    last_error: Optional[str]


class TicketInfo(TypedDict, total=False):
    ticket_id: str
    status: str
    url: Optional[str]


class SupportState(TypedDict, total=False):
    """LangGraph state shared between nodes."""

    customer_profile: CustomerProfile
    conversation: List[ConversationTurn]
    suggestions: List[str]
    latest_user_message: str
    intent: IntentPayload
    validation: ValidationResult
    action_result: OrderResult
    payment: PaymentStatus
    ticket: TicketInfo
    error: Optional[str]
    memory_snapshot: Dict[str, Any]


def append_turn(conversation: List[ConversationTurn], role: ConversationRole, content: str) -> List[ConversationTurn]:
    """Returns a new conversation list with the additional turn."""
    return [*conversation, ConversationTurn(role=role, content=content)]

