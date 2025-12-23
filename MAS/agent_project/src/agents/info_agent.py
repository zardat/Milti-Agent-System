"""Info Subagent Graph - Handles read-only queries about products, orders, and customers."""

from langchain_core.messages import SystemMessage
from langchain_core.runnables import RunnableConfig
from langgraph.graph import StateGraph, START, END
from langgraph.prebuilt import tools_condition

from ..core.state import State
from ..core.llm import llm
from ..core.memory import checkpointer, in_memory_store
from ..tools import info_tools, info_tool_node
from ..prompts import generate_info_agent_prompt


# Bind tools to the LLM for the info agent
info_llm = llm.bind_tools(info_tools)


def customer_assistant(state: State, config: RunnableConfig):
    """
    Customer assistant node that handles user and their order info along with the products a user can order.
    
    This node processes customer requests related to what they want to order and/or their order details.
    
    Args:
        state (State): Current state containing customer_id, messages, loaded_memory, etc.
        config (RunnableConfig): Configuration for the runnable execution
        
    Returns:
        dict: Updated state with the assistant's response message
    """
    # Retrieve long-term memory preferences if available
    memory = "None" 
    if "loaded_memory" in state: 
        memory = state["loaded_memory"]

    # Generate instructions for the customer assistant agent
    customer_assistant_prompt = generate_info_agent_prompt(memory)

    # Invoke the language model with tools and system prompt
    # The model can decide whether to use tools or respond directly
    response = info_llm.invoke([SystemMessage(customer_assistant_prompt)] + state["messages"])
    
    # Return updated state with the assistant's response
    return {"messages": [response]}


def build_info_subagent():
    """Build and compile the info subagent graph."""
    graph = StateGraph(State)

    graph.add_node("customer_assistant", customer_assistant)
    # tools_condition expects a node named "tools" by default
    # so we register our ToolNode under that name
    graph.add_node("info_tools", info_tool_node)

    graph.add_edge(START, "customer_assistant")
    graph.add_conditional_edges(
        "customer_assistant",
        tools_condition,
        {
            "tools": "info_tools",
            "__end__": END,
        }
    )
    # After tools run, route back to the assistant
    graph.add_edge("info_tools", "customer_assistant")

    info_subagent = graph.compile(
        name='info_subagent',
        checkpointer=checkpointer, 
        store=in_memory_store
    )
    
    return info_subagent


# Create the compiled info subagent
info_subagent = build_info_subagent()

