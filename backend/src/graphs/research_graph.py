from langgraph.graph import StateGraph, START, END

from src.models.agent_state import AgentState, AgentInputState
from src.agents.scope import clarify_with_user, write_research_brief
from src.graphs.supervisor_graph import supervisor_graph
from src.agents.report_writer import final_report_generation


def deep_research_builder(checkpointer=None):
    supervisor_agent = supervisor_graph(checkpointer=checkpointer)

    deep_research_builder = StateGraph(AgentState, input_schema=AgentInputState)

    deep_research_builder.add_node("clarify_with_user", clarify_with_user)
    deep_research_builder.add_node("write_research_brief", write_research_brief)
    deep_research_builder.add_node("supervisor_subgraph", supervisor_agent)
    deep_research_builder.add_node("final_report_generation", final_report_generation)

    deep_research_builder.add_edge(START, "clarify_with_user")
    deep_research_builder.add_edge("write_research_brief", "supervisor_subgraph")
    deep_research_builder.add_edge("supervisor_subgraph", "final_report_generation")
    deep_research_builder.add_edge("final_report_generation", END)

    return deep_research_builder.compile()