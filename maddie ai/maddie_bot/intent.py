"""Intent detection helpers powered by LCEL + OpenAI (with fallback rules)."""

from __future__ import annotations

import os
from typing import Any, Dict, List

from langchain_core.output_parsers import JsonOutputParser# pyright: ignore[reportMissingImports]
from langchain_core.prompts import ChatPromptTemplate# pyright: ignore[reportMissingImports]
from langchain_core.runnables import RunnablePassthrough  # pyright: ignore[reportMissingImports]

try:
    from langchain_openai import ChatOpenAI # pyright: ignore[reportMissingImports]
    import os
    from dotenv import load_dotenv
    load_dotenv()
    OPENAI_API_KEY= os.getenv("OPENAI_API_KEY")
    os.environ["OPENAI_API_KEY"] = OPENAI_API_KEY
except ImportError:  # pragma: no cover - optional dependency
    ChatOpenAI = None

from .state import CustomerProfile, IntentPayload


INTENT_DESCRIPTIONS = {
    "book_service": "Book a new cleaning or maintenance service.",
    "cancel_order": "Cancel an upcoming or in-progress appointment.",
    "request_refund": "Request a refund for a previous service.",
    "reschedule_service": "Reschedule a booked appointment.",
    "track_provider": "Track the professional assigned to the service.",
    "view_invoice": "Retrieve an invoice or payment receipt.",
    "support_handoff": "Escalate to a human representative.",
}


class IntentDetector:
    """Hybrid intent detector that prefers OpenAI but falls back to heuristics."""

    def __init__(self, model: str = "gpt-4o-mini", temperature: float = 0.0):
        self.has_llm = bool(ChatOpenAI) and bool(os.getenv("OPENAI_API_KEY"))
        if self.has_llm:
            self.llm = ChatOpenAI(model=model, temperature=temperature)
            parser = JsonOutputParser()
            self.chain = (
                ChatPromptTemplate.from_messages(
                    [
                        (
                            "system",
                            "You detect support intents. "
                            "Use only the intents provided. "
                            "Return JSON with keys name, confidence, slots, rationale. "
                            "{format_instructions}",
                        ),
                        (
                            "human",
                            "Customer profile: {profile}\n"
                            "Suggested options: {suggestions}\n"
                            "User message: {message}",
                        ),
                    ]
                )
                .partial(format_instructions=parser.get_format_instructions())
                | self.llm
                | parser
            )
        else:
            self.llm = None
            self.chain = None

    def detect(self, message: str, profile: CustomerProfile, suggestions: List[str]) -> IntentPayload:
        if not message.strip():
            return IntentPayload(name="support_handoff", confidence=0.0, slots={}, rationale="Empty input")

        if self.chain:
            response: Dict[str, Any] = self.chain.invoke(
                {
                    "profile": profile.__dict__,
                    "suggestions": suggestions,
                    "message": message,
                }
            )
            response.setdefault("slots", {})
            response.setdefault("confidence", 0.0)
            return IntentPayload(**response)

        # fallback deterministic rules
        text = message.lower()
        mapping = {
            "book_service": ["book", "schedule", "clean", "new service"],
            "cancel_order": ["cancel", "call off"],
            "request_refund": ["refund", "money back"],
            "reschedule_service": ["resched", "change time", "move appointment"],
            "track_provider": ["track", "where", "status"],
            "view_invoice": ["invoice", "receipt"],
        }
        for intent, keywords in mapping.items():
            if any(keyword in text for keyword in keywords):
                return IntentPayload(
                    name=intent, confidence=0.55, slots={}, rationale=f"Matched keyword: {keywords[0]}"
                )
        return IntentPayload(name="support_handoff", confidence=0.2, slots={}, rationale="No rule matched")


INTENT_SLOT_RULES: Dict[str, List[str]] = {
    "book_service": ["service_type", "date", "time", "address"],
    "cancel_order": ["order_id"],
    "request_refund": ["order_id", "reason"],
    "reschedule_service": ["order_id", "date", "time"],
    "track_provider": ["order_id"],
    "view_invoice": ["order_id"],
}


def missing_slots(intent: IntentPayload) -> List[str]:
    """Return slots that still need to be collected for a given intent."""
    if "name" not in intent:
        return []
    required = INTENT_SLOT_RULES.get(intent["name"], [])
    provided = intent.get("slots", {}) or {}
    return [slot for slot in required if slot not in provided or not provided[slot]]

