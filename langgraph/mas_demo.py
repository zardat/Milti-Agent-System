from __future__ import annotations

from datetime import datetime
from pathlib import Path
from typing import Annotated, Any, Dict, List, Literal, Optional

from typing_extensions import TypedDict

from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages


# ----------------------------- State & Memory ----------------------------- #


class AppState(TypedDict, total=False):
    # Communication layer
    messages: Annotated[list, add_messages]
    safety_flags: Dict[str, Any]

    # Chat layer
    intent: Optional[str]
    slots: Dict[str, Any]
    valid: bool

    # Planning & Reasoning layer
    plan: List[str]
    reasoning_notes: List[str]

    # Orchestration
    orchestration_state: Optional[str]
    next_action: Optional[
        Literal[
            "request_more",
            "trigger_tool",
            "finalize",
            "call_zendesk",
        ]
    ]
    target_tool: Optional[
        Literal["booking", "payment", "schedule", "cancel", "notification"]
    ]
    tool_result: Optional[Dict[str, Any]]

    # Memory
    ephemeral_memory: Dict[str, Any]
    session_memory: Dict[str, Any]
    episodic_memory: List[Dict[str, Any]]
    long_term_memory: Dict[str, Any]

    # Close out
    final_message: Optional[str]
    final_message_role: Optional[Literal["assistant", "system"]]

    # Escalation
    escalate: Optional[bool]
    escalation_reason: Optional[str]


class MemoryManager:
    def update_ephemeral(self, state: AppState, **updates: Any) -> AppState:
        ephem = dict(state.get("ephemeral_memory") or {})
        ephem.update(updates)
        return {"ephemeral_memory": ephem}

    def read_session(self, state: AppState, key: str, default: Any = None) -> Any:
        return (state.get("session_memory") or {}).get(key, default)

    def write_session(self, state: AppState, **updates: Any) -> AppState:
        sess = dict(state.get("session_memory") or {})
        sess.update(updates)
        return {"session_memory": sess}

    def append_episodic(self, state: AppState, event: Dict[str, Any]) -> AppState:
        epi = list(state.get("episodic_memory") or [])
        epi.append(event)
        return {"episodic_memory": epi}

    def update_long_term(self, state: AppState, **updates: Any) -> AppState:
        lt = dict(state.get("long_term_memory") or {})
        lt.update(updates)
        return {"long_term_memory": lt}


memory = MemoryManager()


def _ensure_messages(state: AppState) -> list:
    return state.get("messages") or []


# ----------------------------- Communication ----------------------------- #


def comms_gateway(state: AppState) -> AppState:
    msgs = _ensure_messages(state)
    now = datetime.utcnow().isoformat()
    updates = memory.update_ephemeral(state, last_contact=now)
    epi = memory.append_episodic(state, {"event": "comms_received", "ts": now})
    return {
        "messages": msgs,
        **updates,
        **epi,
    }


# --------------------------------- Safety -------------------------------- #


def safety_gate(state: AppState) -> AppState:
    msgs = _ensure_messages(state)
    user_text = next((m.get("content", "") for m in reversed(msgs) if m.get("role") == "user"), "")
    flags: Dict[str, Any] = {}
    lowered = user_text.lower()
    if any(bad in lowered for bad in ["hack", "exploit", "bypass"]):
        flags["policy_violation"] = True
    if "human" in lowered or "escalate" in lowered:
        return {"safety_flags": flags, "escalate": True, "escalation_reason": user_text}
    return {"safety_flags": flags}


# ---------------------------------- Chat --------------------------------- #


def chat_supervisor(state: AppState) -> AppState:
    intent = state.get("intent")
    slots = state.get("slots") or {}
    required_by_intent = {
        "booking": ["date", "time", "service"],
        "payment": ["amount"],
        "schedule": ["date"],
        "cancel": ["booking_id"],
        "notification": [],
        None: [],
    }
    required = required_by_intent.get(intent, [])
    valid = all(k in slots for k in required)
    # touch session memory with a minimal transcript len counter
    msgs = _ensure_messages(state)
    updates = memory.write_session(state, turns=len([m for m in msgs if m.get("role") == "user"]))
    return {"valid": valid, **updates}


def dialogue_agent(state: AppState) -> AppState:
    msgs = _ensure_messages(state)
    now = datetime.utcnow().isoformat()
    msgs.append({"role": "system", "content": "Dialogue Agent: normalized input and maintained context."})
    updates = memory.update_ephemeral(state, last_seen=now)
    epi = memory.append_episodic(state, {"event": "dialogue", "ts": now})
    return {"messages": msgs, **updates, **epi}


def intent_agent(state: AppState) -> AppState:
    msgs = _ensure_messages(state)
    text = next((m.get("content", "") for m in reversed(msgs) if m.get("role") == "user"), "")
    l = text.lower()
    if any(k in l for k in ["book", "booking", "reserve"]):
        intent = "booking"
    elif "cancel" in l:
        intent = "cancel"
    elif any(k in l for k in ["schedule", "slot", "availability"]):
        intent = "schedule"
    elif any(k in l for k in ["pay", "payment", "refund"]):
        intent = "payment"
    elif any(k in l for k in ["notify", "notification"]):
        intent = "notification"
    elif any(k in l for k in ["human", "escalate"]):
        return {"intent": "escalate", "escalate": True, "escalation_reason": text}
    else:
        intent = "booking"
    epi = memory.append_episodic(state, {"event": "intent", "intent": intent})
    return {"intent": intent, **epi}


def parser_agent(state: AppState) -> AppState:
    msgs = _ensure_messages(state)
    text = next((m.get("content", "") for m in reversed(msgs) if m.get("role") == "user"), "")
    slots = dict(state.get("slots") or {})
    l = text.lower()
    if "tomorrow" in l:
        slots["date"] = "tomorrow"
    if "10am" in l or "10 am" in l:
        slots["time"] = "10:00"
    if "address" in l:
        slots["address"] = "provided"
    if "service" in l:
        slots["service"] = "cleaning"
    return {"slots": slots}


# --------------------------- Planning & Reasoning ------------------------- #


def planner(state: AppState) -> AppState:
    intent = state.get("intent")
    plan: List[str]
    if intent in (None, "escalate"):
        plan = ["validate", "decide_route"]
    elif intent in ("booking", "payment", "schedule", "cancel", "notification"):
        plan = ["validate", "collect_missing_slots", "call_tool", "summarize"]
    else:
        plan = ["validate", "summarize"]
    epi = memory.append_episodic(state, {"event": "plan", "steps": plan})
    return {"plan": plan, **epi}


def reasoner(state: AppState) -> AppState:
    notes = list(state.get("reasoning_notes") or [])
    intent = state.get("intent")
    valid = bool(state.get("valid"))
    if not valid:
        notes.append("Missing required information; ask user to provide.")
    elif state.get("escalate") or intent == "escalate":
        notes.append("User requested escalation; route to Zendesk.")
    else:
        notes.append(f"Proceed with tool for intent: {intent}.")
    return {"reasoning_notes": notes}


# ------------------------------- Orchestration ---------------------------- #


def orchestrator(state: AppState) -> AppState:
    intent = state.get("intent") or "booking"
    valid = bool(state.get("valid"))

    if state.get("escalate") or intent == "escalate":
        epi = memory.append_episodic(state, {"event": "escalation_requested", "reason": state.get("escalation_reason")})
        return {"orchestration_state": "escalating", "next_action": "call_zendesk", **epi}

    if not valid:
        epi = memory.append_episodic(state, {"event": "request_more"})
        return {"orchestration_state": "collecting", "next_action": "request_more", **epi}

    tool_by_intent = {
        "booking": "booking",
        "payment": "payment",
        "schedule": "schedule",
        "cancel": "cancel",
        "notification": "notification",
    }
    tool = tool_by_intent.get(intent, "booking")
    epi = memory.append_episodic(state, {"event": "tool_selection", "tool": tool})
    return {"orchestration_state": "ready_to_call_tool", "next_action": "trigger_tool", "target_tool": tool, **epi}


# ------------------------------ Integration ------------------------------- #


def mcp_gateway(state: AppState) -> AppState:
    tool = state.get("target_tool")
    slots = state.get("slots") or {}
    result = {"ok": True, "via": "mcp", "tool": tool, "echo_slots": slots}
    final_message = f"Completed {tool} action. Details: {slots}" if tool else "Completed request."
    epi = memory.append_episodic(state, {"event": "tool_completed", "tool": tool})
    return {
        "tool_result": result,
        "orchestration_state": "post_tool",
        "next_action": "finalize",
        "final_message": final_message,
        "final_message_role": "assistant",
        **epi,
    }


def zendesk_api(state: AppState) -> AppState:
    reason = state.get("escalation_reason") or "User escalation or unresolved"
    ticket = {"id": "ZEND-12345", "status": "created", "reason": reason}
    final_message = f"Escalated to support. Ticket {ticket['id']} created."
    epi = memory.append_episodic(state, {"event": "escalated", "ticket": ticket["id"]})
    return {
        "tool_result": {"ok": True, "via": "direct", "service": "zendesk", "ticket": ticket},
        "final_message": final_message,
        "final_message_role": "assistant",
        **epi,
    }


# ------------------------------ Close-out -------------------------------- #


def close_out(state: AppState) -> AppState:
    msgs = _ensure_messages(state)
    text = state.get("final_message") or "Thank you. Closing the session."
    role = state.get("final_message_role") or "assistant"
    msgs.append({"role": role, "content": text})
    epi = memory.append_episodic(state, {"event": "closed_out"})
    # Persist summary into long-term memory (demo)
    lt = memory.update_long_term(state, last_summary=text)
    return {"messages": msgs, **epi, **lt}


# ------------------------------- Build Graph ------------------------------ #


def build_graph() -> StateGraph[AppState]:
    g: StateGraph[AppState] = StateGraph(AppState)

    # Register nodes
    g.add_node("comms_gateway", comms_gateway)
    g.add_node("safety_gate", safety_gate)
    g.add_node("chat_supervisor", chat_supervisor)
    g.add_node("dialogue_agent", dialogue_agent)
    g.add_node("intent_agent", intent_agent)
    g.add_node("parser_agent", parser_agent)
    g.add_node("planner", planner)
    g.add_node("reasoner", reasoner)

    g.add_node("orchestrator", orchestrator)
    g.add_node("mcp_gateway", mcp_gateway)
    g.add_node("zendesk_api", zendesk_api)
    g.add_node("close_out", close_out)

    # Memory nodes (for visualization only)
    g.add_node("ephemeral_store", lambda s: memory.update_ephemeral(s))
    g.add_node("session_store", lambda s: memory.write_session(s))
    g.add_node("episodic_store", lambda s: memory.append_episodic(s, {"event": "noop"}))
    g.add_node("long_term_store", lambda s: memory.update_long_term(s))

    # Flow: Communication → Safety → Chat → Planning/Reasoning → Orchestration
    g.add_edge(START, "comms_gateway")
    g.add_edge("comms_gateway", "safety_gate")

    # Supervisor-centric chat loop
    g.add_edge("safety_gate", "chat_supervisor")
    g.add_edge("chat_supervisor", "dialogue_agent")
    g.add_edge("dialogue_agent", "intent_agent")
    g.add_edge("intent_agent", "parser_agent")
    g.add_edge("parser_agent", "chat_supervisor")

    # Planning & Reasoning before orchestration
    g.add_edge("chat_supervisor", "planner")
    g.add_edge("planner", "reasoner")
    g.add_edge("reasoner", "orchestrator")

    def route_from_orchestrator(state: AppState) -> str:
        if state.get("next_action") == "request_more":
            return "to_supervisor"
        if state.get("next_action") == "trigger_tool":
            tool = state.get("target_tool")
            return {
                "booking": "to_mcp",
                "payment": "to_mcp",
                "schedule": "to_mcp",
                "cancel": "to_mcp",
                "notification": "to_mcp",
            }.get(tool or "booking", "to_mcp")
        if state.get("next_action") == "call_zendesk":
            return "to_zendesk"
        if state.get("next_action") == "finalize":
            return "to_close_out"
        return "to_close_out"

    g.add_conditional_edges(
        "orchestrator",
        route_from_orchestrator,
        {
            "to_supervisor": "chat_supervisor",
            "to_mcp": "mcp_gateway",
            "to_zendesk": "zendesk_api",
            "to_close_out": "close_out",
        },
    )

    # After MCP, return to orchestrator
    g.add_edge("mcp_gateway", "orchestrator")

    # Direct Zendesk path closes out afterwards
    g.add_edge("zendesk_api", "close_out")

    # Memory visualization edges (dashed-like in Graphviz exporter)
    g.add_edge("dialogue_agent", "ephemeral_store")
    g.add_edge("chat_supervisor", "session_store")
    g.add_edge("session_store", "chat_supervisor")
    g.add_edge("intent_agent", "episodic_store")
    g.add_edge("orchestrator", "episodic_store")
    g.add_edge("close_out", "long_term_store")
    g.add_edge("orchestrator", "long_term_store")
    g.add_edge("long_term_store", "orchestrator")

    g.add_edge("close_out", END)
    return g


# ------------------------------- Export/Run ------------------------------- #


def export_mermaid(graph, out_path: Path) -> Path:
    out_path.write_text(graph.get_graph().draw_mermaid(), encoding="utf-8")
    return out_path


def render_graphviz(graph, out_base: Path) -> Path | None:
    try:
        from graphviz import Digraph

        dot = Digraph("mas_demo", format="png")
        dot.attr(rankdir="LR", fontsize="10")

        # Clusters
        with dot.subgraph(name="cluster_comms") as c:
            c.attr(label="Communication", style="rounded", color="#2563EB")
            c.node("comms_gateway")
            c.node("safety_gate")

        with dot.subgraph(name="cluster_chat") as c:
            c.attr(label="Chat Layer", style="rounded", color="#4F46E5")
            c.node("chat_supervisor")
            c.node("dialogue_agent")
            c.node("intent_agent")
            c.node("parser_agent")

        with dot.subgraph(name="cluster_reason") as c:
            c.attr(label="Planning & Reasoning", style="rounded", color="#8B5CF6")
            c.node("planner")
            c.node("reasoner")

        with dot.subgraph(name="cluster_orch") as c:
            c.attr(label="Orchestration", style="rounded", color="#10B981")
            c.node("orchestrator")
            c.node("close_out")
            c.node("zendesk_api")

        with dot.subgraph(name="cluster_mcp") as c:
            c.attr(label="MCP Integration", style="rounded", color="#F59E0B")
            c.node("mcp_gateway")

        with dot.subgraph(name="cluster_memory") as c:
            c.attr(label="Memory Layer", style="rounded", color="#6B7280")
            c.node("ephemeral_store")
            c.node("session_store")
            c.node("episodic_store")
            c.node("long_term_store")

        dot.node("START", shape="circle")
        dot.node("END", shape="doublecircle")

        # Main edges
        dot.edge("START", "comms_gateway")
        dot.edge("comms_gateway", "safety_gate")
        dot.edge("safety_gate", "chat_supervisor")
        dot.edge("chat_supervisor", "dialogue_agent")
        dot.edge("dialogue_agent", "intent_agent")
        dot.edge("intent_agent", "parser_agent")
        dot.edge("parser_agent", "chat_supervisor")
        dot.edge("chat_supervisor", "planner")
        dot.edge("planner", "reasoner")
        dot.edge("reasoner", "orchestrator")
        dot.edge("orchestrator", "mcp_gateway", label="trigger_tool")
        dot.edge("orchestrator", "zendesk_api", label="escalate (direct)")
        dot.edge("orchestrator", "chat_supervisor", label="request_more")
        dot.edge("mcp_gateway", "orchestrator")
        dot.edge("zendesk_api", "close_out")
        dot.edge("close_out", "END")

        # Memory (dashed)
        dot.edge("dialogue_agent", "ephemeral_store", style="dashed", constraint="false")
        dot.edge("chat_supervisor", "session_store", style="dashed", constraint="false")
        dot.edge("session_store", "chat_supervisor", style="dashed", constraint="false")
        dot.edge("intent_agent", "episodic_store", style="dashed", constraint="false")
        dot.edge("orchestrator", "episodic_store", style="dashed", constraint="false")
        dot.edge("close_out", "long_term_store", style="dashed", constraint="false")
        dot.edge("orchestrator", "long_term_store", style="dashed", constraint="false")
        dot.edge("long_term_store", "orchestrator", style="dashed", constraint="false")

        png = dot.render(filename=str(out_base), cleanup=True)
        return Path(png)
    except Exception:
        out_base.with_suffix(".dot").write_text("digraph { START -> END }", encoding="utf-8")
        return None


def main() -> None:
    builder = build_graph()
    graph = builder.compile()

    # Optional demo run
    try:
        _ = graph.invoke(
            {
                "messages": [{"role": "user", "content": "Please book a cleaning tomorrow at 10am"}],
                "ephemeral_memory": {},
                "session_memory": {},
                "episodic_memory": [],
                "long_term_memory": {},
                "slots": {},
            }
        )
    except Exception:
        pass

    out_base = Path("/Users/mac/deep-ml/langgraph/mas_demo")
    out_base.parent.mkdir(parents=True, exist_ok=True)
    mmd = export_mermaid(graph, out_base.with_suffix(".mmd"))
    print(f"Saved Mermaid to: {mmd}")
    png = render_graphviz(graph, out_base)
    if png:
        print(f"Saved Graphviz PNG to: {png}")
    else:
        print(f"Graphviz not available; DOT saved to: {out_base.with_suffix('.dot')}")


if __name__ == "__main__":
    main()


# ------------------------------- Chat CLI -------------------------------- #


def _required_by_intent(intent: Optional[str]) -> List[str]:
    mapping = {
        "booking": ["date", "time", "service"],
        "payment": ["amount"],
        "schedule": ["date"],
        "cancel": ["booking_id"],
        "notification": [],
        None: [],
    }
    return mapping.get(intent, [])


def chat_cli() -> None:
    """Simple interactive loop using the same agent nodes (no LLM). Type 'exit' to quit."""
    state: AppState = {
        "messages": [],
        "ephemeral_memory": {},
        "session_memory": {},
        "episodic_memory": [],
        "long_term_memory": {},
        "slots": {},
    }

    print("Multi-agent demo chat. Type 'exit' to quit.\n")
    while True:
        try:
            user = input("You: ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if not user:
            continue
        if user.lower() in {"exit", "quit"}:
            break

        # Append user message
        msgs = list(state.get("messages") or [])
        msgs.append({"role": "user", "content": user})
        state["messages"] = msgs

        # One pass through layers
        state.update(comms_gateway(state))
        state.update(safety_gate(state))
        state.update(dialogue_agent(state))
        state.update(intent_agent(state))
        state.update(parser_agent(state))
        state.update(chat_supervisor(state))
        state.update(planner(state))
        state.update(reasoner(state))
        state.update(orchestrator(state))

        # Decide action
        action = state.get("next_action")
        if action == "request_more":
            intent = state.get("intent")
            required = _required_by_intent(intent)
            slots = state.get("slots") or {}
            missing = [k for k in required if k not in slots]
            prompt = (
                f"I need more information to continue: {', '.join(missing)}. "
                if missing
                else "Could you clarify your request?"
            )
            msgs = list(state.get("messages") or [])
            msgs.append({"role": "assistant", "content": prompt})
            state["messages"] = msgs
            print(f"Assistant: {prompt}")
            continue

        if action == "trigger_tool":
            state.update(mcp_gateway(state))
            state.update(close_out(state))
            print(f"Assistant: {state.get('final_message')}")
            continue

        if action == "call_zendesk":
            state.update(zendesk_api(state))
            state.update(close_out(state))
            print(f"Assistant: {state.get('final_message')}")
            continue

        if action == "finalize":
            state.update(close_out(state))
            print(f"Assistant: {state.get('final_message')}")
            continue

        # Fallback
        print("Assistant: Not sure how to proceed yet.")



