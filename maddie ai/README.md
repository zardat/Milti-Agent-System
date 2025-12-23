## Maddie AI Support Orchestrator (Prototype)

This folder contains a reference implementation of a LangGraph-based support bot that can take over the most common workload handled by the human support team: order placement, tracking, cancellation, refunds, and rescheduling. The goal is to demonstrate how we can combine memory, intent validation, API orchestration, and error handling into a single high-accuracy workflow before wiring it into production systems.

### Key Concepts

- **Graph-level orchestration**: The flow is modeled with LangGraph so every stage—greeting, suggestion, validation, confirmation, action, payment, and error handling—is explicit and testable.
- **LCEL chains for LLM calls**: Intent detection and natural-language responses are powered by LangChain Expression Language pipelines. The implementation prefers OpenAI models (e.g., `gpt-4o-mini`) but gracefully degrades to rule-based fallbacks when no API key is present.
- **Structured state + memory**: `SupportState` keeps all runtime data (profile, conversation turns, intents, validation results, etc.). A lightweight JSON memory store illustrates how we can hydrate the initial state with historical context and persist post-conversation summaries for future runs.
- **Pluggable service clients**: All external calls—order creation, payments, Zendesk ticketing—are encapsulated in service classes under `maddie_bot.services`. They currently return deterministic dummy payloads so the app can run without live integrations.

### Repository Layout

```
maddie ai/
├── README.md               # You are here
├── main.py                 # Simple CLI harness for the graph
└── maddie_bot/
    ├── __init__.py
    ├── graph.py            # LangGraph wiring and node definitions
    ├── intent.py           # Intent detection helpers (LLM + fallback)
    ├── io.py               # Console IO adapter for quick testing
    ├── memory.py           # JSON-backed memory manager
    ├── services.py         # Placeholder API clients & error types
    └── state.py            # Typed state + dataclasses shared across nodes
```

### Prerequisites

- Python 3.11+ (the `multiagent` Conda env already satisfies this)
- `pip install -r requirement.txt` (root file already includes LangGraph dependencies)  
  _or_ install the modules directly:

```bash
pip install langgraph langchain-core langchain-openai rich
```

- Set `OPENAI_API_KEY` in your shell for full LLM-powered behavior. Without it, the system falls back to deterministic heuristics so you can still test the workflow.

### Running the Prototype

```bash
conda activate multiagent
cd "/Users/mac/deep-ml"
python "maddie ai/main.py" --interactive   # converse manually
# or `python "maddie ai/main.py" --auto` for fully scripted runs
```

The CLI will:

1. Load a sample customer profile + historical bookings into state.
2. Greet the customer and surface context-aware suggestions.
3. Capture the user’s selection / freeform request.
4. Run the validator loop until mandatory slots are collected.
5. Confirm the detected intent, call the relevant dummy API, and (if needed) create a mock payment link.
6. On any error, automatically raise a stub Zendesk ticket and notify the user.

### Extending This Prototype

- Replace the placeholder service clients with real integrations (REST/gRPC).
- Connect the IO adapter to your WhatsApp, SMS, or web chat channel.
- Swap the JSON memory store with Redis, Dynamo, or LangGraph’s built-in checkpointers for multi-session scaling.
- Add tool-specific nodes (e.g., address normalization, SLA routing) and unit tests under `tests/`.

This scaffold ensures every major behaviour—from personalization to error escalation—has a concrete hook for production-grade logic. Use it as the baseline for the full Maddie AI support automation effort.

