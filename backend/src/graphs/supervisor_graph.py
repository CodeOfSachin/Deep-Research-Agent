from langgraph.graph import StateGraph, START

from src.models.supervisor_state import SupervisorState
from src.agents.supervisor import supervisor, supervisor_tools

def supervisor_graph(checkpointer=None):
    supervisor_builder = StateGraph(SupervisorState)
    supervisor_builder.add_node("supervisor", supervisor)
    supervisor_builder.add_node("supervisor_tools", supervisor_tools)

    supervisor_builder.add_edge(START, "supervisor")

    return supervisor_builder.compile(checkpointer=checkpointer)

supervisor_agent = supervisor_graph()