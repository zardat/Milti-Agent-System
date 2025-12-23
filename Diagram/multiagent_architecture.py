from __future__ import annotations

from datetime import datetime
from pathlib import Path
from typing import Annotated, Any, Dict, Literal, Optional

from typing_extensions import TypedDict

from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages


class AppState(TypedDict, total=False):
    messages: Annotated[list, add_messages]
    intent: Optional[str]
    slots: Dict[str, Any]

    orchestration_state: Optional[str]
    next_action: Optional[Literal["request_more", "trigger_tool", "transition", "finalize", "call_zendesk"]]
    target_tool: Optional[Literal["booking", "payment", "schedule", "cancel", "notification"]]

    tool_result: Optional[Dict[str, Any]]

    ephemeral_memory: Dict[str, Any]
    session_memory: Dict[str, Any]
    long_term_memory: Dict[str, Any]

    valid: bool

    final_message: Optional[str]
    final_message_role: Optional[Literal["assistant", "system"]]

    # Escalation
    escalate: Optional[bool]
    escalation_reason: Optional[str]


def _ensure_messages(state: AppState) -> list:
    msgs = state.get("messages") or []
    return msgs


# Chat Layer
def dialogue_agent(state: AppState) -> AppState:
    msgs = _ensure_messages(state)
    msgs.append({"role": "system", "content": "Dialogue Agent: normalized input and maintained context."})
    eph = state.get("ephemeral_memory") or {}
    eph["last_seen"] = datetime.utcnow().isoformat()
    return {"messages": msgs, "ephemeral_memory": eph}


def intent_agent(state: AppState) -> AppState:
    msgs = _ensure_messages(state)
    last_user = next((m for m in reversed(msgs) if m.get("role") == "user"), None)
    text = (last_user or {}).get("content", "")
    lower = text.lower()
    if any(k in lower for k in ["escalate", "human", "agent", "support", "zendesk"]):
        # Escalation intent
        return {"intent": "escalate", "escalate": True, "escalation_reason": text}
    if any(k in lower for k in ["book", "booking", "reserve"]):
        intent = "booking"
    elif any(k in lower for k in ["cancel"]):
        intent = "cancel"
    elif any(k in lower for k in ["schedule", "slot", "availability"]):
        intent = "schedule"
    elif any(k in lower for k in ["pay", "payment", "refund"]):
        intent = "payment"
    elif any(k in lower for k in ["notify", "notification"]):
        intent = "notification"
    else:
        intent = "booking"
    return {"intent": intent}


def parser_agent(state: AppState) -> AppState:
    msgs = _ensure_messages(state)
    text = next((m.get("content", "") for m in reversed(msgs) if m.get("role") == "user"), "")
    slots = state.get("slots") or {}
    if "tomorrow" in text.lower():
        slots["date"] = "tomorrow"
    if "10am" in text.lower() or "10 am" in text.lower():
        slots["time"] = "10:00"
    if "address" in text.lower():
        slots["address"] = "provided"
    if "service" in text.lower():
        slots["service"] = "cleaning"
    return {"slots": slots}


def chat_supervisor(state: AppState) -> AppState:
    intent = state.get("intent")
    slots = state.get("slots") or {}
    required_by_intent = {
        "booking": ["date", "time", "service"],
        "payment": ["amount"],
        "schedule": ["date"],
        "cancel": ["booking_id"],
        "notification": [],
    }
    required = required_by_intent.get(intent or "booking", [])
    valid = all(k in slots for k in required)
    return {"valid": valid}


# Orchestrator + Tools + MCP + Close-out
def orchestrator_agent(state: AppState) -> AppState:
    intent = state.get("intent") or "booking"
    valid = bool(state.get("valid"))

    # If user asked to escalate or system set escalation flag, orchestrator calls Zendesk directly
    if state.get("escalate") or intent == "escalate":
        return {"orchestration_state": "escalating", "next_action": "call_zendesk"}

    if not valid:
        return {"orchestration_state": "collecting", "next_action": "request_more"}

    tool_by_intent = {
        "booking": "booking",
        "payment": "payment",
        "schedule": "schedule",
        "cancel": "cancel",
        "notification": "notification",
    }
    target_tool = tool_by_intent.get(intent, "booking")
    return {
        "orchestration_state": "ready_to_call_tool",
        "next_action": "trigger_tool",
        "target_tool": target_tool,
    }


def mcp_gateway(state: AppState) -> AppState:
    tool = state.get("target_tool")
    slots = state.get("slots") or {}
    result = {"ok": True, "via": "mcp", "tool": tool, "echo_slots": slots}
    final_message = f"Completed {tool} action. Details: {slots}" if tool else "Completed request."
    return {
        "tool_result": result,
        "orchestration_state": "post_tool",
        "next_action": "finalize",
        "final_message": final_message,
        "final_message_role": "assistant",
    }


def close_out(state: AppState) -> AppState:
    msgs = state.get("messages") or []
    text = state.get("final_message") or "Thank you. Closing the session."
    role = state.get("final_message_role") or "assistant"
    msgs.append({"role": role, "content": text})
    return {"messages": msgs}


def booking_tool(state: AppState) -> AppState:
    return {"tool_result": {"prepared": True, "agent": "booking"}}


def payment_tool(state: AppState) -> AppState:
    return {"tool_result": {"prepared": True, "agent": "payment"}}


def schedule_tool(state: AppState) -> AppState:
    return {"tool_result": {"prepared": True, "agent": "schedule"}}


def cancellation_tool(state: AppState) -> AppState:
    return {"tool_result": {"prepared": True, "agent": "cancel"}}


def notification_tool(state: AppState) -> AppState:
    return {"tool_result": {"prepared": True, "agent": "notification"}}


def zendesk_api(state: AppState) -> AppState:
    # Direct API call stub (no MCP)
    reason = state.get("escalation_reason") or "User escalation or unresolved"
    ticket = {"id": "ZEND-12345", "status": "created", "reason": reason}
    final_message = f"Escalated to support. Ticket {ticket['id']} created."
    return {
        "tool_result": {"ok": True, "via": "direct", "service": "zendesk", "ticket": ticket},
        "final_message": final_message,
        "final_message_role": "assistant",
    }


# Memory Layer nodes
def ephemeral_store(state: AppState) -> AppState:
    eph = state.get("ephemeral_memory") or {}
    return {"ephemeral_memory": eph}


def session_store(state: AppState) -> AppState:
    sess = state.get("session_memory") or {}
    return {"session_memory": sess}


def long_term_store(state: AppState) -> AppState:
    long = state.get("long_term_memory") or {}
    return {"long_term_memory": long}


def build_graph() -> StateGraph[AppState]:
    builder: StateGraph[AppState] = StateGraph(AppState)

    # Register nodes
    builder.add_node("dialogue_agent", dialogue_agent)
    builder.add_node("intent_agent", intent_agent)
    builder.add_node("parser_agent", parser_agent)
    builder.add_node("chat_supervisor", chat_supervisor)

    builder.add_node("orchestrator", orchestrator_agent)
    builder.add_node("mcp_gateway", mcp_gateway)
    builder.add_node("close_out", close_out)

    builder.add_node("booking_tool", booking_tool)
    builder.add_node("payment_tool", payment_tool)
    builder.add_node("schedule_tool", schedule_tool)
    builder.add_node("cancellation_tool", cancellation_tool)
    builder.add_node("notification_tool", notification_tool)
    builder.add_node("zendesk_api", zendesk_api)

    builder.add_node("ephemeral_store", ephemeral_store)
    builder.add_node("session_store", session_store)
    builder.add_node("long_term_store", long_term_store)

    # Supervisor-centric chat flow
    builder.add_edge(START, "chat_supervisor")
    builder.add_edge("chat_supervisor", "dialogue_agent")
    builder.add_edge("dialogue_agent", "intent_agent")
    builder.add_edge("intent_agent", "parser_agent")
    builder.add_edge("parser_agent", "chat_supervisor")

    # Orchestrator wiring
    builder.add_edge("chat_supervisor", "orchestrator")

    def route_from_orchestrator(state: AppState) -> str:
        if state.get("next_action") == "request_more":
            return "to_supervisor"
        if state.get("next_action") == "trigger_tool":
            tool = state.get("target_tool")
            return {
                "booking": "to_booking",
                "payment": "to_payment",
                "schedule": "to_schedule",
                "cancel": "to_cancel",
                "notification": "to_notification",
            }.get(tool or "booking", "to_booking")
        if state.get("next_action") == "call_zendesk":
            return "to_zendesk_api"
        if state.get("next_action") == "finalize":
            return "to_close_out"
        return "to_close_out"

    builder.add_conditional_edges(
        "orchestrator",
        route_from_orchestrator,
        {
            "to_supervisor": "chat_supervisor",
            "to_booking": "booking_tool",
            "to_payment": "payment_tool",
            "to_schedule": "schedule_tool",
            "to_cancel": "cancellation_tool",
            "to_notification": "notification_tool",
            "to_zendesk_api": "zendesk_api",
            "to_close_out": "close_out",
        },
    )

    # Tool → MCP → Orchestrator
    builder.add_edge("booking_tool", "mcp_gateway")
    builder.add_edge("payment_tool", "mcp_gateway")
    builder.add_edge("schedule_tool", "mcp_gateway")
    builder.add_edge("cancellation_tool", "mcp_gateway")
    builder.add_edge("notification_tool", "mcp_gateway")
    builder.add_edge("mcp_gateway", "orchestrator")

    # Direct Zendesk path: orchestrator -> zendesk_api -> close_out
    builder.add_edge("zendesk_api", "close_out")

    # Memory flow (for visualization)
    builder.add_edge("dialogue_agent", "ephemeral_store")
    builder.add_edge("chat_supervisor", "session_store")
    builder.add_edge("session_store", "chat_supervisor")
    builder.add_edge("orchestrator", "long_term_store")
    builder.add_edge("long_term_store", "orchestrator")

    # Close-out ends
    builder.add_edge("close_out", END)

    return builder


def export_mermaid(arch_graph, out_path: Path) -> Path:
    out_path.write_text(arch_graph.get_graph().draw_mermaid(), encoding="utf-8")
    return out_path


def render_graphviz_clustered(out_base: Path) -> Path | None:
    png_path: Optional[Path] = None
    try:
        from graphviz import Digraph

        dot = Digraph("multiagent_architecture", format="png")
        dot.attr(rankdir="LR", fontsize="10")

        # Chat Layer
        with dot.subgraph(name="cluster_chat") as c:
            c.attr(label="Chat Layer", style="rounded", color="#4F46E5")
            c.node("START", shape="circle")
            c.node("chat_supervisor")
            c.node("dialogue_agent")
            c.node("intent_agent")
            c.node("parser_agent")

        # Orchestration
        with dot.subgraph(name="cluster_orch") as c:
            c.attr(label="Orchestration", style="rounded", color="#10B981")
            c.node("orchestrator")
            c.node("zendesk_api")
            c.node("close_out")

        # MCP
        with dot.subgraph(name="cluster_mcp") as c:
            c.attr(label="MCP Layer", style="rounded", color="#F59E0B")
            c.node("mcp_gateway")

        # Tools
        with dot.subgraph(name="cluster_tools") as c:
            c.attr(label="Tool Agents", style="rounded", color="#EF4444")
            c.node("booking_tool")
            c.node("payment_tool")
            c.node("schedule_tool")
            c.node("cancellation_tool")
            c.node("notification_tool")

        # Memory
        with dot.subgraph(name="cluster_memory") as c:
            c.attr(label="Memory Layer", style="rounded", color="#6B7280")
            c.node("ephemeral_store")
            c.node("session_store")
            c.node("long_term_store")

        dot.node("END", shape="doublecircle")

        # Edges (align with graph)
        dot.edge("START", "chat_supervisor")
        dot.edge("chat_supervisor", "dialogue_agent")
        dot.edge("dialogue_agent", "intent_agent")
        dot.edge("intent_agent", "parser_agent")
        dot.edge("parser_agent", "chat_supervisor")
        dot.edge("chat_supervisor", "orchestrator")

        dot.edge("orchestrator", "dialogue_agent", label="request_more")
        dot.edge("orchestrator", "booking_tool", label="to_booking")
        dot.edge("orchestrator", "payment_tool", label="to_payment")
        dot.edge("orchestrator", "schedule_tool", label="to_schedule")
        dot.edge("orchestrator", "cancellation_tool", label="to_cancel")
        dot.edge("orchestrator", "notification_tool", label="to_notification")
        dot.edge("orchestrator", "zendesk_api", label="escalate (direct)")
        dot.edge("orchestrator", "close_out", label="to_close_out")
        dot.edge("close_out", "END")

        for tool_node in [
            "booking_tool",
            "payment_tool",
            "schedule_tool",
            "cancellation_tool",
            "notification_tool",
        ]:
            dot.edge(tool_node, "mcp_gateway")
        dot.edge("mcp_gateway", "orchestrator")

        # Memory wiring (dashed, no layout constraints)
        dot.edge("dialogue_agent", "ephemeral_store", style="dashed", constraint="false")
        dot.edge("chat_supervisor", "session_store", style="dashed", constraint="false")
        dot.edge("session_store", "chat_supervisor", style="dashed", constraint="false")
        dot.edge("orchestrator", "long_term_store", style="dashed", constraint="false")
        dot.edge("long_term_store", "orchestrator", style="dashed", constraint="false")

        png_file = dot.render(filename=str(out_base), cleanup=True)
        png_path = Path(png_file)
        return png_path
    except Exception as e:
        # Fallback: write DOT file
        dot_text = "\n".join(
            [
                "digraph multiagent_architecture {",
                "  rankdir=LR;",
                "  subgraph cluster_chat { label=\"Chat Layer\"; START; chat_supervisor; dialogue_agent; intent_agent; parser_agent; }",
                "  subgraph cluster_orch { label=\"Orchestration\"; orchestrator; zendesk_api; close_out; }",
                "  subgraph cluster_mcp { label=\"MCP Layer\"; mcp_gateway; }",
                "  subgraph cluster_tools { label=\"Tool Agents\"; booking_tool; payment_tool; schedule_tool; cancellation_tool; notification_tool; }",
                "  subgraph cluster_memory { label=\"Memory Layer\"; ephemeral_store; session_store; long_term_store; }",
                "  END [shape=doublecircle];",
                "  START -> chat_supervisor;",
                "  chat_supervisor -> dialogue_agent;",
                "  dialogue_agent -> intent_agent;",
                "  intent_agent -> parser_agent;",
                "  parser_agent -> chat_supervisor;",
                "  chat_supervisor -> orchestrator;",
                "  orchestrator -> dialogue_agent [label=\"request_more\"];",
                "  orchestrator -> booking_tool [label=\"to_booking\"];",
                "  orchestrator -> payment_tool [label=\"to_payment\"];",
                "  orchestrator -> schedule_tool [label=\"to_schedule\"];",
                "  orchestrator -> cancellation_tool [label=\"to_cancel\"];",
                "  orchestrator -> notification_tool [label=\"to_notification\"];",
                "  orchestrator -> zendesk_api [label=\"escalate (direct)\"];",
                "  orchestrator -> close_out [label=\"to_close_out\"];",
                "  close_out -> END;",
                "  booking_tool -> mcp_gateway;",
                "  payment_tool -> mcp_gateway;",
                "  schedule_tool -> mcp_gateway;",
                "  cancellation_tool -> mcp_gateway;",
                "  notification_tool -> mcp_gateway;",
                "  mcp_gateway -> orchestrator;",
                "  dialogue_agent -> ephemeral_store [style=dashed, constraint=false];",
                "  chat_supervisor -> session_store [style=dashed, constraint=false];",
                "  session_store -> chat_supervisor [style=dashed, constraint=false];",
                "  orchestrator -> long_term_store [style=dashed, constraint=false];",
                "  long_term_store -> orchestrator [style=dashed, constraint=false];",
                "}",
            ]
        )
        out_base.with_suffix(".dot").write_text(dot_text, encoding="utf-8")
        return None


def main() -> None:
    builder = build_graph()
    graph = builder.compile()

    # Optional: run a demo invocation
    try:
        _ = graph.invoke(
            {
                "messages": [
                    {
                        "role": "user",
                        "content": "I want to book a cleaning tomorrow at 10am",
                    }
                ],
                "ephemeral_memory": {},
                "session_memory": {},
                "long_term_memory": {},
                "slots": {},
            }
        )
    except Exception:
        pass

    out_base = Path("/Users/mac/deep-ml/Multiagent/multiagent_architecture")
    out_base.parent.mkdir(parents=True, exist_ok=True)

    mmd_path = export_mermaid(graph, out_base.with_suffix(".mmd"))
    print(f"Saved Mermaid to: {mmd_path}")

    png_path = render_graphviz_clustered(out_base)
    if png_path:
        print(f"Saved Graphviz PNG to: {png_path}")
    else:
        dot_path = out_base.with_suffix(".dot")
        print(f"Graphviz not available; DOT saved to: {dot_path}")
        print(
            f"Render via Graphviz: dot -Tpng {dot_path} -o {out_base.with_suffix('.png')}"
        )


if __name__ == "__main__":
    main()


