"""LangGraph orchestration for the Maddie AI support bot."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List

from langgraph.graph import END, StateGraph  # pyright: ignore[reportMissingImports]

from .intent import INTENT_DESCRIPTIONS, IntentDetector, missing_slots
from .io import ConsoleIO, IOAdapter
from .memory import JsonMemoryStore, MemoryManager
from .services import OrderServiceClient, PaymentServiceClient, SupportAPIError, ZendeskClient
from .state import (
    ConversationTurn,
    CustomerProfile,
    SupportState,
    append_turn,
)


@dataclass
class GraphContext:
    io: IOAdapter
    memory_manager: MemoryManager
    intent_detector: IntentDetector
    order_client: OrderServiceClient
    payment_client: PaymentServiceClient
    zendesk_client: ZendeskClient


def build_default_context(base_dir: Path, *, interactive: bool | None = None) -> GraphContext:
    storage = base_dir / "storage"
    memory_manager = MemoryManager(JsonMemoryStore(storage))
    return GraphContext(
        io=ConsoleIO(interactive=interactive),
        memory_manager=memory_manager,
        intent_detector=IntentDetector(),
        order_client=OrderServiceClient(),
        payment_client=PaymentServiceClient(),
        zendesk_client=ZendeskClient(),
    )


class SupportBotApp:
    """High-level interface used by main.py to run the LangGraph workflow."""

    def __init__(
        self,
        context: GraphContext | None = None,
        base_dir: Path | None = None,
        *,
        interactive: bool | None = None,
    ):
        self.base_dir = base_dir or Path(__file__).resolve().parent.parent
        self._interactive = interactive
        self.context = context or build_default_context(self.base_dir, interactive=self._interactive)
        self.graph = self._build_graph()

    def run(self, profile: CustomerProfile) -> SupportState:
        snapshot = self.context.memory_manager.load_snapshot(profile.customer_id)
        initial_state: SupportState = {
            "customer_profile": profile,
            "conversation": [],
            "suggestions": [],
            "memory_snapshot": snapshot,
        }
        return self.graph.invoke(initial_state)

    # --------------------------------------------------------------------- #
    # Private helpers
    # --------------------------------------------------------------------- #

    def _build_graph(self):
        workflow = StateGraph(SupportState)

        context = self.context

        def greet_user(state: SupportState) -> SupportState:
            profile = state["customer_profile"]
            last = profile.last_service
            greeting = f"Hi {profile.first_name}! Welcome back to Maddie AI."
            if last:
                greeting += (
                    f" You last booked a {last.service_type} on {last.date} at {last.address}. "
                    "What would you like to handle today?"
                )
            else:
                greeting += " How can I help you today?"
            context.io.send(greeting)
            return {
                "conversation": append_turn(state["conversation"], "bot", greeting),
            }

        def suggest_actions(state: SupportState) -> SupportState:
            profile = state["customer_profile"]
            snapshot = state.get("memory_snapshot") or {}
            suggestions = build_suggestions(profile, snapshot)
            context.io.send("Here are a few quick actions you can take:")
            state_conversation = append_turn(state["conversation"], "bot", "Suggested actions shown.")
            selection_prompt = "Please choose an option or type what you need:"
            choice = context.io.ask_choice(selection_prompt, suggestions)
            conversation_with_choice = append_turn(state_conversation, "user", choice)
            return {
                "suggestions": suggestions,
                "latest_user_message": choice,
                "conversation": conversation_with_choice,
            }

        def detect_intent(state: SupportState) -> SupportState:
            message = state["latest_user_message"]
            intent = context.intent_detector.detect(message, state["customer_profile"], state["suggestions"])
            rationale = intent.get("rationale", "")
            context.io.send(f"I understood this as intent: {intent.get('name')} ({intent.get('confidence', 0):.2f}).")
            if rationale:
                context.io.send(f"Reasoning: {rationale}")
            return {"intent": intent, "conversation": append_turn(state["conversation"], "bot", f"Intent -> {intent.get('name')}")}

        def validate_intent(state: SupportState) -> SupportState:
            intent = state.get("intent", {})
            missing = missing_slots(intent)
            is_valid = not missing and bool(intent.get("name"))
            summary = (
                f"Intent `{intent.get('name')}` has all required details."
                if is_valid
                else f"Need additional details: {', '.join(missing)}"
            )
            validation = {
                "is_valid": is_valid,
                "missing_fields": missing,
                "gathered_fields": intent.get("slots", {}),
                "summary": summary,
            }
            return {"validation": validation}

        slot_questions = {
            "service_type": "What type of service would you like to book?",
            "date": "On which date should we schedule it? (e.g., 2024-02-03)",
            "time": "What time works best?",
            "address": "Which address should we use?",
            "order_id": "Could you share the order ID?",
            "reason": "Please let me know the reason.",
        }

        def collect_missing_info(state: SupportState) -> SupportState:
            intent = state["intent"]
            slots = intent.get("slots", {}) or {}
            updates: Dict[str, str] = {}
            for field in state["validation"]["missing_fields"]:
                prompt = slot_questions.get(field, f"Please provide {field}:")
                answer = context.io.ask_text(prompt)
                updates[field] = answer
            slots.update(updates)
            intent["slots"] = slots
            new_conv = state["conversation"]
            for field, answer in updates.items():
                new_conv = append_turn(new_conv, "user", f"{field}: {answer}")
            return {"intent": intent, "conversation": new_conv}

        def confirm_intent(state: SupportState) -> SupportState:
            intent = state["intent"]
            slots = intent.get("slots", {}) or {}
            summary_lines = [
                f"You want to `{intent.get('name')}` with the following details:",
            ]
            description = INTENT_DESCRIPTIONS.get(intent.get("name", ""), "")
            if description:
                summary_lines.insert(1, f"Context: {description}")
            for key, value in slots.items():
                summary_lines.append(f"- {key}: {value}")
            summary = "\n".join(summary_lines)
            context.io.send(summary)
            confirmed = context.io.ask_confirmation("Should I go ahead?")
            validation = state.get("validation", {}).copy()
            validation["summary"] = summary
            validation["confirmed"] = confirmed
            convo = append_turn(state["conversation"], "bot", summary)
            return {"validation": validation, "conversation": convo}

        def execute_action(state: SupportState) -> SupportState:
            intent = state["intent"]
            name = intent.get("name")
            slots = intent.get("slots", {}) or {}
            try:
                if name == "book_service":
                    order = context.order_client.create_order(slots)
                    message = order["message"]
                elif name == "cancel_order":
                    order = context.order_client.cancel_order(slots["order_id"])
                    message = f"Order {order['order_id']} was cancelled."
                elif name == "reschedule_service":
                    order = context.order_client.reschedule_order(slots["order_id"], slots["date"], slots["time"])
                    message = f"Order {order['order_id']} rescheduled to {order['date']} at {order['time']}."
                elif name == "track_provider":
                    order = context.order_client.track_order(slots["order_id"])
                    message = f"Provider status: {order['provider_status']}."
                elif name == "request_refund":
                    order = {"status": "pending_refund", "order_id": slots["order_id"], "message": "Refund ticket logged."}
                    message = "Refund request submitted."
                elif name == "view_invoice":
                    order = {"status": "invoice_shared", "order_id": slots["order_id"], "message": "Invoice sent to email."}
                    message = "Invoice sent to your email."
                else:
                    raise SupportAPIError("Unsupported intent, handing off.")
            except (SupportAPIError, KeyError) as exc:
                return {
                    "error": str(exc),
                    "conversation": append_turn(state["conversation"], "bot", f"Error: {exc}"),
                }
            convo = append_turn(state["conversation"], "bot", message)
            action_result = {
                "order_id": order.get("order_id"),
                "status": order.get("status"),
                "message": message,
                "price": order.get("amount", 0.0),
            }
            return {"action_result": action_result, "conversation": convo}

        def handle_payment(state: SupportState) -> SupportState:
            result = state["action_result"]
            order_id = result.get("order_id") or "unknown"
            amount = result.get("price", 0.0) or 0.0
            payment_bundle = context.payment_client.generate_payment_link(order_id, amount)
            payment_link = payment_bundle["payment_link"]
            context.io.send(f"Order created! Please complete payment here: {payment_link}")
            paid = context.io.ask_confirmation("Simulate payment success now?", default=True)
            payment_status = (
                context.payment_client.poll_payment(order_id) if paid else {"order_id": order_id, "payment_state": "pending"}
            )
            new_conv = append_turn(state["conversation"], "bot", f"Payment status: {payment_status['payment_state']}")
            if payment_status["payment_state"] != "paid":
                return {
                    "payment": payment_status,
                    "conversation": new_conv,
                    "error": "Payment not completed.",
                }
            return {"payment": payment_status, "conversation": new_conv}

        def finalize(state: SupportState) -> SupportState:
            msg = "All set! Let me know if there's anything else."
            context.io.send(msg)
            new_conv = append_turn(state["conversation"], "bot", msg)
            profile = state["customer_profile"]
            context.memory_manager.persist_conversation(
                profile.customer_id,
                {
                    "last_intent": state.get("intent", {}),
                    "last_action": state.get("action_result", {}),
                },
            )
            return {"conversation": new_conv}

        def handle_error(state: SupportState) -> SupportState:
            error_message = state.get("error") or "Unknown error"
            ticket = context.zendesk_client.create_ticket(
                subject="Automated support escalation",
                description=error_message,
            )
            context.io.send(
                "Something went wrong on our end. I've created a support ticket—"
                "a representative will reach out shortly."
            )
            convo = append_turn(
                state["conversation"],
                "bot",
                f"Escalated to human support with ticket {ticket['ticket_id']}.",
            )
            return {"ticket": ticket, "conversation": convo}

        workflow.add_node("greet_user", greet_user)
        workflow.add_node("suggest_actions", suggest_actions)
        workflow.add_node("detect_intent", detect_intent)
        workflow.add_node("validate_intent", validate_intent)
        workflow.add_node("collect_missing_info", collect_missing_info)
        workflow.add_node("confirm_intent", confirm_intent)
        workflow.add_node("execute_action", execute_action)
        workflow.add_node("handle_payment", handle_payment)
        workflow.add_node("finalize", finalize)
        workflow.add_node("handle_error", handle_error)

        workflow.set_entry_point("greet_user")
        workflow.add_edge("greet_user", "suggest_actions")
        workflow.add_edge("suggest_actions", "detect_intent")
        workflow.add_edge("detect_intent", "validate_intent")

        def needs_missing_fields(state: SupportState) -> str:
            validation = state.get("validation", {})
            if not state.get("intent") or not state["intent"].get("name"):
                return "error"
            if validation.get("missing_fields"):
                return "collect"
            return "confirm"

        workflow.add_conditional_edges(
            "validate_intent",
            needs_missing_fields,
            {
                "collect": "collect_missing_info",
                "confirm": "confirm_intent",
                "error": "handle_error",
            },
        )

        workflow.add_edge("collect_missing_info", "validate_intent")

        def confirmation_router(state: SupportState) -> str:
            validation = state.get("validation", {})
            if not validation.get("confirmed", True):
                return "restart"
            return "proceed"

        workflow.add_conditional_edges(
            "confirm_intent",
            confirmation_router,
            {
                "restart": "suggest_actions",
                "proceed": "execute_action",
            },
        )

        def action_router(state: SupportState) -> str:
            if state.get("error"):
                return "error"
            intent = state.get("intent", {})
            if intent.get("name") == "book_service":
                return "payment"
            return "finalize"

        workflow.add_conditional_edges(
            "execute_action",
            action_router,
            {
                "error": "handle_error",
                "payment": "handle_payment",
                "finalize": "finalize",
            },
        )

        workflow.add_conditional_edges(
            "handle_payment",
            lambda state: "error" if state.get("error") else "finalize",
            {"error": "handle_error", "finalize": "finalize"},
        )

        workflow.add_edge("finalize", END)
        workflow.add_edge("handle_error", END)

        return workflow.compile()


def build_suggestions(profile: CustomerProfile, snapshot: Dict[str, object]) -> List[str]:
    """Heuristic-based suggestion helper."""
    suggestions: List[str] = []
    last = profile.last_service
    previous_intent = (snapshot.get("last_intent") or {}).get("name") if isinstance(snapshot, dict) else None
    if last:
        suggestions.append(f"Book {last.service_type} again")
        suggestions.append("Reschedule yesterday’s service")
        suggestions.append("Track provider")
        suggestions.append("Cancel appointment")
        suggestions.append("Request refund")
        suggestions.append("View invoice")
    else:
        suggestions.extend(
            [
                "Book cleaning service",
                "Request refund",
                "Track provider",
            ]
        )
    if previous_intent == "book_service":
        suggestions.insert(0, "View next service")
    seen = set()
    deduped = []
    for option in suggestions:
        normalized = option.lower()
        if normalized in seen:
            continue
        seen.add(normalized)
        deduped.append(option)
    return deduped[:6]

