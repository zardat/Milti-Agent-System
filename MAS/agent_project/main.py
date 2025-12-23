"""Entry point - Runs the Northwind Multi-Agent Supervisor."""

import uuid
import logging
from langchain_core.messages import HumanMessage, AIMessage, ToolMessage  # pyright: ignore[reportMissingImports]

# Suppress LangGraph internal "unknown channel" warnings
# TODO: Remove this filter when you want to debug remaining_steps channel issues
class LangGraphChannelFilter(logging.Filter):
    def filter(self, record):
        return "wrote to unknown channel" not in record.getMessage()

logging.getLogger("langgraph").addFilter(LangGraphChannelFilter())

from src.tools import get_customer_details
from src.core.memory import in_memory_store, checkpointer
from src.agents.supervisor import supervisor


def cleanup_memory(customer_id: str, thread_id: str, clear_memory: bool = True):
    """
    Clean up memory stores when ending a conversation.
    
    Args:
        customer_id: The customer ID whose preferences to clear from long-term memory.
        thread_id: The thread ID whose conversation history to clear from checkpointer.
        clear_memory: If True, clears the memory. If False, keeps it for future sessions.
    """
    if not clear_memory:
        print("Memory preserved for future sessions.")
        return
    
    # Clear long-term memory (user preferences)
    try:
        in_memory_store.delete(
            namespace=("user_preferences",),
            key=customer_id,
        )
        print(f"🗑️  Cleared long-term memory for customer: {customer_id}")
    except Exception as e:
        print(f"⚠️  Could not clear long-term memory: {e}")
    
    # Clear short-term memory (conversation checkpoints)
    # Note: MemorySaver stores checkpoints internally, we can clear the storage dict
    try:
        if hasattr(checkpointer, 'storage'):
            # Clear checkpoints for this specific thread
            keys_to_delete = [k for k in checkpointer.storage.keys() if thread_id in str(k)]
            for key in keys_to_delete:
                del checkpointer.storage[key]
            print(f"Cleared conversation history for thread: {thread_id}")
        else:
            # For newer versions, try to access internal store
            if hasattr(checkpointer, 'store'):
                checkpointer.store.clear()
                print(f"Cleared all conversation checkpoints")
    except Exception as e:
        print(f"Could not clear conversation history: {e}")


def run_northwind_multiagent_loop(customer_id: str = "DEMO", thread_id: str = "northwind-cli", max_steps: int = 20, clear_on_exit: bool = True):
    """Continuously run the Northwind multi-agent supervisor until the user types 'exit'.

    Args:
        customer_id: Default customer ID to use in the shared state (can be overridden per session).
        thread_id: Thread identifier for LangGraph's checkpointer (keeps conversation context).
        max_steps: Safety limit for how many graph steps are allowed per turn.
        clear_on_exit: If True, clears memory when user exits. If False, preserves memory.
    """
    print("Northwind multi-agent assistant. Type 'exit' to stop.\n")

    # Load customer details once and persist them to long-term memory
    loaded_memory = {}
    customer_info = get_customer_details.run({"customer_id": customer_id})
    if customer_info.get("success"):
        loaded_memory = customer_info["customer"]
    else:
        loaded_memory = {
            "error": customer_info.get("error"),
            "input_customer_id": customer_id,
        }

    # Store in the in-memory long-term store so other agents/nodes can access it
    in_memory_store.put(
        namespace="user_preferences",
        key=customer_id,
        value=loaded_memory,
    )

    # Track how many messages existed before each turn so we only show new ones
    baseline_index = 0

    while True:
        user_input = input("User: ").strip()
        print("=" * 80)
        print("User : ", user_input)
        if user_input.lower() in {"exit", "quit"}:
            print("\nExiting multi-agent loop...")
            cleanup_memory(customer_id, thread_id, clear_on_exit)
            break

        # Build state for this turn; checkpointer will keep history via thread_id
        state = {
            "customer_id": customer_id,
            "messages": [HumanMessage(content=user_input)],
            "loaded_memory": loaded_memory,
        }

        # Stream supervisor execution and show each step of the agents clearly
        step = 0
        turn_seen_counts = {}  # track how many messages we've printed per node this turn
        pending_tool_calls = []  # track tool calls for HITL confirmation
        config = {"configurable": {"thread_id": thread_id}}

        def stream_and_print(input_state):
            """Helper to stream events and print them, returning step count."""
            nonlocal step, baseline_index, pending_tool_calls
            
            for namespace, event in supervisor.stream(input_state, config, subgraphs=True):
                step += 1
                print("\n" + "=" * 80)
                print(f"STEP {step}")
                print("=" * 80)

                if not isinstance(event, dict):
                    continue

                for node_name, node_state in event.items():
                    # We only care about nodes that have messages in their state
                    if not (isinstance(node_state, dict) and "messages" in node_state):
                        continue

                    messages = node_state["messages"]

                    # Only consider messages that are new **for this turn**
                    prev_index = turn_seen_counts.get(node_name, baseline_index)
                    new_messages = messages[prev_index:]

                    # Skip if this event didn't add any new messages for this node
                    if not new_messages:
                        continue

                    # Update tracking for this node and global baseline
                    current_len = len(messages)
                    turn_seen_counts[node_name] = current_len
                    baseline_index = max(baseline_index, current_len)

                    print("-" * 80)
                    print(f"Node: {node_name}")
                    print("-" * 80)

                    for msg in new_messages:
                        msg_type = getattr(msg, "type", getattr(msg, "role", "message"))

                        # Skip printing past human/user messages; we already show the current
                        if msg_type in ("human", "user"):
                            continue

                        print(f"[{msg_type.upper()}]")
                        content = getattr(msg, "content", msg)
                        print(content)
                        
                        # Track tool calls for HITL
                        if isinstance(msg, AIMessage) and hasattr(msg, 'tool_calls') and msg.tool_calls:
                            pending_tool_calls = msg.tool_calls

        # Initial stream
        stream_and_print(state)
        
        # Check for HITL interrupt
        def has_pending_tasks(state_obj):
            if hasattr(state_obj, 'next') and state_obj.next:
                return True
            if hasattr(state_obj, 'tasks'):
                for task in state_obj.tasks:
                    if hasattr(task, 'state') and has_pending_tasks(task.state):
                        return True
            return False
        
        graph_state = supervisor.get_state(config, subgraphs=True)
        
        while has_pending_tasks(graph_state):
            print("\n" + "=" * 80)
            print("⚠️  CONFIRMATION REQUIRED")
            print("=" * 80)
            
            # Show pending tool calls with parameters
            if pending_tool_calls:
                print("\n📋 Pending operation(s):\n")
                for tc in pending_tool_calls:
                    tool_name = tc.get('name', 'Unknown')
                    tool_args = tc.get('args', {})
                    print(f"  🔧 Tool: {tool_name}")
                    print(f"     Parameters:")
                    for key, value in tool_args.items():
                        print(f"       • {key}: {value}")
                    print()
            
            confirm = input("Proceed with this operation? (yes/y to confirm, no/n to cancel): ").strip().lower()
            
            if confirm in ("yes", "y"):
                print("\n✅ Confirmed. Executing...\n")
                stream_and_print(None)  # Resume execution
                pending_tool_calls = []
                graph_state = supervisor.get_state(config, subgraphs=True)
            else:
                print("\n❌ Operation cancelled.\n")
                # Create cancellation response
                if pending_tool_calls:
                    cancel_messages = []
                    for tc in pending_tool_calls:
                        cancel_messages.append(ToolMessage(
                            content="Operation cancelled by user.",
                            tool_call_id=tc.get('id', 'cancelled')
                        ))
                    cancel_state = {"messages": cancel_messages}
                else:
                    cancel_state = {"messages": [HumanMessage(content="User cancelled the operation.")]}
                
                stream_and_print(cancel_state)
                pending_tool_calls = []
                graph_state = supervisor.get_state(config, subgraphs=True)


def run_northwind_simple(customer_id: str = "DEMO", thread_id: str = "northwind-simple", clear_on_exit: bool = True):
    """
    Simple interactive loop that only shows user query and final agent response.
    
    Args:
        customer_id: Customer ID to use for the session.
        thread_id: Thread identifier for conversation context.
        clear_on_exit: If True, clears memory when user exits. If False, preserves memory.
    """
    print("=" * 60)
    print("🛒 Northwind Multi-Agent Assistant")
    print("=" * 60)
    print(f"Customer ID: {customer_id}")
    print("Type 'exit' to quit.\n")
    
    # Load customer details into memory
    loaded_memory = {}
    customer_info = get_customer_details.run({"customer_id": customer_id})
    if customer_info.get("success"):
        loaded_memory = customer_info["customer"]
        print(f"Loaded customer: {loaded_memory.get('CompanyName', customer_id)}\n")
    
    # Store in long-term memory
    in_memory_store.put(
        namespace="user_preferences",
        key=customer_id,
        value=loaded_memory,
    )
    
    config = {"configurable": {"thread_id": thread_id}}
    
    # Create a context message with customer info that will be included in the conversation
    customer_context = f"""
CUSTOMER CONTEXT (Already loaded - DO NOT ask for this info again):
- Customer ID: {loaded_memory.get('CustomerID', customer_id)}
- Company: {loaded_memory.get('CompanyName', 'N/A')}
- Contact: {loaded_memory.get('ContactName', 'N/A')} ({loaded_memory.get('ContactTitle', 'N/A')})
- Address: {loaded_memory.get('Address', 'N/A')}, {loaded_memory.get('City', 'N/A')}, {loaded_memory.get('Country', 'N/A')}
- Phone: {loaded_memory.get('Phone', 'N/A')}

When the user asks about "me" or "my info", use the above customer context.
"""
    
    # Flag to track if context has been sent
    context_sent = False
    
    while True:
        try:
            user_input = input("You: ").strip()
        except (KeyboardInterrupt, EOFError):
            print("\nGoodbye!")
            cleanup_memory(customer_id, thread_id, clear_on_exit)
            break
        
        if not user_input:
            continue
            
        if user_input.lower() in {"exit", "quit"}:
            print("\nGoodbye!")
            cleanup_memory(customer_id, thread_id, clear_on_exit)
            break
        
        # Build messages - include context in first message
        if not context_sent:
            # First message includes customer context
            full_message = f"{customer_context}\n\nUser question: {user_input}"
            messages = [HumanMessage(content=full_message)]
            context_sent = True
        else:
            # Subsequent messages are just the user input
            messages = [HumanMessage(content=user_input)]
        
        # Build state
        state = {
            "customer_id": customer_id,
            "messages": messages,
            "loaded_memory": loaded_memory,
        }
        
        try:
            # Run the supervisor with subgraphs=True to catch nested interrupts
            result = None
            last_ai_message = None
            pending_tool_calls = []
            
            for namespace, event in supervisor.stream(state, config, subgraphs=True):
                result = event
                # Track tool calls from any subgraph for HITL confirmation
                if isinstance(event, dict):
                    for node_name, node_state in event.items():
                        if isinstance(node_state, dict) and "messages" in node_state:
                            for msg in node_state["messages"]:
                                if isinstance(msg, AIMessage):
                                    if msg.content:
                                        last_ai_message = msg.content
                                    if hasattr(msg, 'tool_calls') and msg.tool_calls:
                                        pending_tool_calls = msg.tool_calls
            
            # Check for interrupt (HITL confirmation needed) - check all subgraph states
            graph_state = supervisor.get_state(config, subgraphs=True)
            
            # Find if any subgraph has pending tasks (is interrupted)
            def has_pending_tasks(state_obj):
                if hasattr(state_obj, 'next') and state_obj.next:
                    return True
                if hasattr(state_obj, 'tasks'):
                    for task in state_obj.tasks:
                        if hasattr(task, 'state') and has_pending_tasks(task.state):
                            return True
                return False
            
            while has_pending_tasks(graph_state):
                # We have pending nodes - need human confirmation
                print("\n" + "=" * 60)
                print("⚠️  CONFIRMATION REQUIRED")
                print("=" * 60)
                
                # Show the pending tool calls with their parameters
                if pending_tool_calls:
                    print("\n📋 Pending operation(s):\n")
                    for tc in pending_tool_calls:
                        tool_name = tc.get('name', 'Unknown')
                        tool_args = tc.get('args', {})
                        print(f"  🔧 Tool: {tool_name}")
                        print(f"     Parameters:")
                        for key, value in tool_args.items():
                            print(f"       • {key}: {value}")
                        print()
                else:
                    # Fallback: show last AI message
                    if last_ai_message:
                        print(f"\nAgent: {last_ai_message}\n")
                
                confirm = input("Proceed with this operation? (yes/y to confirm, no/n to cancel): ").strip().lower()
                
                if confirm in ("yes", "y"):
                    # Resume execution
                    print("\n✅ Confirmed. Executing...\n")
                    for namespace, event in supervisor.stream(None, config, subgraphs=True):
                        result = event
                        # Update last message from continued execution
                        if isinstance(event, dict):
                            for node_name, node_state in event.items():
                                if isinstance(node_state, dict) and "messages" in node_state:
                                    for msg in node_state["messages"]:
                                        if isinstance(msg, AIMessage) and msg.content:
                                            last_ai_message = msg.content
                    pending_tool_calls = []  # Clear after execution
                    graph_state = supervisor.get_state(config, subgraphs=True)
                else:
                    # Cancel - update state to skip the tool call
                    print("\n❌ Operation cancelled.\n")
                    # Create a fake tool response indicating cancellation
                    if pending_tool_calls:
                        cancel_messages = []
                        for tc in pending_tool_calls:
                            cancel_messages.append(ToolMessage(
                                content="Operation cancelled by user.",
                                tool_call_id=tc.get('id', 'cancelled')
                            ))
                        cancel_state = {"messages": cancel_messages}
                    else:
                        cancel_state = {"messages": [HumanMessage(content="User cancelled the operation.")]}
                    
                    for namespace, event in supervisor.stream(cancel_state, config, subgraphs=True):
                        result = event
                    pending_tool_calls = []
                    graph_state = supervisor.get_state(config, subgraphs=True)
            
            # Extract and print only the final AI response
            if last_ai_message:
                print(f"\nAgent: {last_ai_message}\n")
            elif result:
                for node_name, node_state in (result.items() if isinstance(result, dict) else []):
                    if isinstance(node_state, dict) and "messages" in node_state:
                        msgs = node_state["messages"]
                        for msg in reversed(msgs):
                            if isinstance(msg, AIMessage) and msg.content:
                                print(f"\nAgent: {msg.content}\n")
                                break
                        break
                        
        except Exception as e:
            print(f"\nError: {e}\n")


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description="Northwind Multi-Agent Customer Support")
    parser.add_argument("--customer", "-c", default="VINET", help="Customer ID (default: VINET)")
    parser.add_argument("--mode", "-m", choices=["simple", "detailed"], default="simple", 
                        help="Output mode: simple (final response only) or detailed (step-by-step)")
    parser.add_argument("--thread", "-t", default=None, help="Thread ID for conversation context")
    parser.add_argument("--keep-memory", "-k", action="store_true", 
                        help="Keep memory after exiting (default: clear memory on exit)")
    
    args = parser.parse_args()
    
    thread_id = args.thread or str(uuid.uuid4())
    clear_on_exit = not args.keep_memory
    
    if args.mode == "simple":
        run_northwind_simple(customer_id=args.customer, thread_id=thread_id, clear_on_exit=clear_on_exit)
    else:
        run_northwind_multiagent_loop(customer_id=args.customer, thread_id=thread_id, clear_on_exit=clear_on_exit)

