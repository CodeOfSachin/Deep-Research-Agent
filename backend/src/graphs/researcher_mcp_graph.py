from langgraph.graph import StateGraph, START, END

from src.models.researcher_state import ResearcherState, ResearcherOutputState
from src.agents.researcher_mcp import llm_call, tool_node, compress_research, should_continue

def agent_mcp(checkpointer = None):
    agent_builder_mcp = StateGraph(ResearcherState, output_schema=ResearcherOutputState)

    agent_builder_mcp.add_node("llm_call", llm_call)
    agent_builder_mcp.add_node("tool_node", tool_node)
    agent_builder_mcp.add_node("compress_research", compress_research)


    agent_builder_mcp.add_edge(START, "llm_call")
    agent_builder_mcp.add_conditional_edges(
        "llm_call",
        should_continue,
        {
            "tool_node": "tool_node",   # Continue to tool execution
            "compress_research": "compress_research",  # Compress research findings
        },
    )
    agent_builder_mcp.add_edge("tool_node", "llm_call")  # Loop back for more processing
    agent_builder_mcp.add_edge("compress_research", END)

    return agent_builder_mcp.compile(checkpointer=checkpointer)