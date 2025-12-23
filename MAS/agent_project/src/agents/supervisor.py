"""Supervisor Graph - Coordinates between info and order subagents."""

from langgraph_supervisor import create_supervisor

from ..core.state import State
from ..core.llm import llm
from ..core.memory import checkpointer, in_memory_store
from ..prompts import SUPERVISOR_PROMPT
from .info_agent import info_subagent
from .order_agent import order_subagent


def build_supervisor():
    """Build and compile the supervisor workflow."""
    # Create supervisor workflow using LangGraph's pre-built supervisor
    # The supervisor coordinates between multiple subagents based on the incoming queries
    supervisor_workflow = create_supervisor(
        agents=[info_subagent, order_subagent],  # List of subagents to supervise
        output_mode="last_message",  # Return only the final response (alternative: "full_history")
        model=llm,  # Language model for supervisor reasoning and routing decisions
        prompt=SUPERVISOR_PROMPT,  # System instructions for the supervisor agent
        state_schema=State  # State schema defining data flow structure
    )

    # Compile the supervisor workflow with memory components
    # - checkpointer: Enables short-term memory within conversation threads
    # - store: Provides long-term memory storage across conversations
    # Note: HITL interrupt is configured in order_subagent (interrupt_before=["order_tools"])
    supervisor = supervisor_workflow.compile(
        name='supervisor',
        checkpointer=checkpointer, 
        store=in_memory_store,
    )
    
    return supervisor


# Create the compiled supervisor
supervisor = build_supervisor()

