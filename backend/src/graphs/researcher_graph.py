from langgraph.graph import StateGraph, START, END

from src.models.researcher_state import ResearcherState, ResearcherOutputState
from src.agents.researcher import (llm_call,
                                   tool_node,
                                   compress_research,
                                   should_continue,
                                   after_tools,
                                   )


def build_researcher_graph(checkpointer=None):

    agent_builder = StateGraph(
        ResearcherState,
        output_schema=ResearcherOutputState
    )

    agent_builder.add_node("llm_call", llm_call)
    agent_builder.add_node("tool_node", tool_node)
    agent_builder.add_node("compress_research", compress_research)

    agent_builder.add_edge(START, "llm_call")
    agent_builder.add_conditional_edges(
        "llm_call",
        should_continue,
        {
            "tool_node": "tool_node",
            "compress_research": "compress_research",
        },
    )
    agent_builder.add_conditional_edges(
        "tool_node",
        after_tools,
        {
            "llm_call": "llm_call",
            "compress_research": "compress_research",
        },
    )
    agent_builder.add_edge("compress_research", END)

    return agent_builder.compile(checkpointer=checkpointer)
