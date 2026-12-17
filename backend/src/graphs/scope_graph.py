from langgraph.graph import StateGraph, START, END

from src.models.agent_state import AgentInputState, AgentState

from src.agents.scope import clarify_with_user, write_research_brief

def build_scope_research(checkpointer=None):

    deep_researcher_builder = StateGraph(
        AgentState, 
        input_schema=AgentInputState)

    deep_researcher_builder.add_node("clarify_with_user", clarify_with_user)
    deep_researcher_builder.add_node("write_research_brief", write_research_brief)

    deep_researcher_builder.add_edge(START, "clarify_with_user")
    deep_researcher_builder.add_edge("write_research_brief", END)

    return deep_researcher_builder.compile(checkpointer=checkpointer)