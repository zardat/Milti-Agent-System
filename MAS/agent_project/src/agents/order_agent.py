"""Order Subagent Graph - Handles order creation and cancellation with Human-in-the-Loop."""

from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.messages import AIMessage, ToolMessage, HumanMessage
from langgraph.graph import StateGraph, START, END
from langgraph.prebuilt import tools_condition

from ..core.state import State
from ..core.llm import llm
from ..core.memory import checkpointer, in_memory_store
from ..tools import modifying_tools, modifying_tool_node
from ..prompts import MODIFYING_SUBAGENT_PROMPT


# Build prompt template for order agent
prompt = ChatPromptTemplate.from_messages([
    ("system", MODIFYING_SUBAGENT_PROMPT),
    MessagesPlaceholder("messages"),
])

# Bind tools to the LLM for the order agent
order_llm = prompt | llm.bind_tools(modifying_tools)


def order_agent(state: State):
    """Order agent node that generates responses and tool calls."""
    response = order_llm.invoke({"messages": state["messages"]})
    return {"messages": [response]}


def build_order_subagent():
    """Build and compile the order subagent graph with HITL (Human-in-the-Loop)."""
    order_graph_builder = StateGraph(State)

    order_graph_builder.add_node("modifying_agent", order_agent)
    order_graph_builder.add_node("order_tools", modifying_tool_node)

    order_graph_builder.add_edge(START, "modifying_agent")
    order_graph_builder.add_conditional_edges(
        "modifying_agent",
        tools_condition,
        {
            "tools": "order_tools",
            "__end__": END,
        }
    )
    order_graph_builder.add_edge("order_tools", "modifying_agent")

    # Compile with interrupt_before - pauses before executing tools for human confirmation
    order_subagent = order_graph_builder.compile(
        name='order_subagent',
        checkpointer=checkpointer,
        store=in_memory_store,
        interrupt_before=["order_tools"],  # Key: Pauses before tools execute
    )
    
    return order_subagent


# Create the compiled order subagent
order_subagent = build_order_subagent()


def run_hitl_order_loop(
    graph,
    customer_id: str = "DEMO",
    thread_id: str = None,
    graph_name: str = "Order Agent"
):
    """
    Interactive loop for the HITL order subagent.
    
    When using interrupt_before, the graph pauses automatically before
    the specified node(s). The user can then:
    - Approve: Resume with None to continue execution
    - Reject: Update state to remove tool calls and resume
    
    Args:
        graph: Compiled graph with interrupt_before configured
        customer_id: Customer ID for context
        thread_id: Optional thread ID
        graph_name: Display name
    """
    import uuid
    
    if thread_id is None:
        thread_id = str(uuid.uuid4())
    
    config = {"configurable": {"thread_id": thread_id}}
    
    print(f"\n{'='*70}")
    print(f"{graph_name} with Human-in-the-Loop")
    print(f"{'='*70}")
    print(f"Customer ID: {customer_id}")
    print(f"Thread ID: {thread_id}")
    print("Type 'exit' to stop.\n")
    
    while True:
        try:
            user_input = input("You: ").strip()
        except (KeyboardInterrupt, EOFError):
            print("\n👋 Goodbye!")
            break
        
        if not user_input:
            continue
            
        if user_input.lower() in {"exit", "quit"}:
            print("\n👋 Goodbye!")
            break
        
        state = {"messages": [HumanMessage(content=user_input)]}
        
        try:
            # Run until interrupt
            result = None
            for event in graph.stream(state, config, stream_mode="values"):
                result = event
            
            # Check for interrupt
            graph_state = graph.get_state(config)
            
            while graph_state.next:
                print(f"\n{'='*70}")
                print("CONFIRMATION REQUIRED - Tool execution paused")
                print(f"{'='*70}")
                
                # Show what tools are about to be called
                if result and "messages" in result:
                    last_msg = result["messages"][-1]
                    if isinstance(last_msg, AIMessage) and hasattr(last_msg, 'tool_calls'):
                        print("\nPending tool call(s):")
                        for tc in last_msg.tool_calls:
                            print(f"\n Tool: {tc.get('name')}")
                            print(f"Arguments:")
                            for k, v in tc.get('args', {}).items():
                                print(f"       • {k}: {v}")
                
                print(f"\nNext node(s): {graph_state.next}")
                confirm = input("\nProceed? (yes/y to confirm, no/n to cancel): ").strip().lower()
                
                if confirm in ("yes", "y"):
                    # Resume - let tools execute
                    for event in graph.stream(None, config, stream_mode="values"):
                        result = event
                else:
                    # Cancel - inject a tool rejection message
                    if result and "messages" in result:
                        last_msg = result["messages"][-1]
                        if isinstance(last_msg, AIMessage) and hasattr(last_msg, 'tool_calls'):
                            rejection_msgs = []
                            for tc in last_msg.tool_calls:
                                rejection_msgs.append(
                                    ToolMessage(
                                        content=f"Tool call cancelled by user.",
                                        tool_call_id=tc.get("id"),
                                        name=tc.get("name")
                                    )
                                )
                            # Update state with rejection and resume
                            graph.update_state(
                                config,
                                {"messages": rejection_msgs},
                                as_node="order_tools"
                            )
                            for event in graph.stream(None, config, stream_mode="values"):
                                result = event
                
                graph_state = graph.get_state(config)
            
            # Print final response
            if result and "messages" in result:
                print(f"\n{'='*70}")
                print(f"🤖 {graph_name} Response:")
                print(f"{'='*70}")
                for msg in reversed(result["messages"]):
                    if isinstance(msg, AIMessage) and msg.content:
                        print(f"\n{msg.content}\n")
                        break
                        
        except Exception as e:
            print(f"\n❌ Error: {e}")
            import traceback
            traceback.print_exc()

