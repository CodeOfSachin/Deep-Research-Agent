from typing_extensions import Literal

from langchain_core.messages import HumanMessage, SystemMessage, ToolMessage, filter_messages

from src.core.config import (
    MAX_SEARCH_CALLS,
    MAX_TOOL_ITERATIONS
)
from src.models.researcher_state import ResearcherState
from src.tools.tavily import tavily_search, SearchError
from src.tools.reflection import think_tool
from backend.src.llm.models import researcher_model, compress_model
from src.utils.helpers import get_today_str
from src.prompts.researcher import (
    research_agent_prompt,
    compress_research_system_prompt,
    compress_research_human_message
)

tools = [tavily_search, think_tool]
tools_by_name = {tool.name: tool for tool in tools}

model_with_tools = researcher_model.bind_tools(tools)


def llm_call(state: ResearcherState):
    """Analyze current state and decide on next actions.

    The model analyzes the current conversation state and decides wheather to:
    1. Call search tools to gather more information
    2. Provide a final answer based on gathered information

    Returns updated state with the model's response.
    """
    return {
        "researcher_messages": [
            model_with_tools.invoke(
                [SystemMessage(content=research_agent_prompt.format(
                    date=get_today_str()))] + state["researcher_messages"]
            )
        ]
    }


def tool_node(state: ResearcherState):
    """Execute all tool calls from the previous LLM response.

    Executes all tool calls from the previous LLM responses.
    Returns updated state with tool execution results.
    """
    tool_calls = state["researcher_messages"][-1].tool_calls

    searches = state.get("search_call", 0)
    disabled = state.get("search_disabled", False)

    outputs = []

    for call in tool_calls:
        name = call["name"]
        try:
            if name == tavily_search.name:

                if disabled or searches >= MAX_SEARCH_CALLS:
                    raise SearchError(
                        "Search skipped. No more searches available."
                    )

                searches += 1
            content = tools_by_name[name].invoke(call["args"])
            status = "success"

        except SearchError as exc:
            disabled = disabled or exc.stop
            content = str(exc)
            status = "error"

        outputs.append(
            ToolMessage(
                content=content,
                name=name,
                tool_call_id=call["id"],
                status=status
            )
        )

    return {
        "researcher_messages": outputs,
        "search_call": searches,
        "search_disabled": disabled,
        "tool_call_iterations": (
            state.get("tool_call_iterations", 0) + 1
        )
    }


def compress_research(state: ResearcherState) -> dict:
    """Compress research findings into a concise summary.

    Takes all the research messages and tool outputs and creates
    a compressed summary suitable for the supervisor's decision-making.
    """

    system_message = compress_research_system_prompt.format(
        date=get_today_str())
    research_topic = (
        state.get("research_topic") or state["researcher_messages"][0].content
    )
    messages = [SystemMessage(content=system_message)] + list(state.get("researcher_messages", [])) + [
        HumanMessage(content=compress_research_human_message.format(research_topic=research_topic))]
    response = compress_model.invoke(messages)

    # Extract raw notes from tool and AI messages
    raw_notes = [
        str(m.content) for m in filter_messages(
            state["researcher_messages"],
            include_types=["tool", "ai"]
        )
    ]

    return {
        "compressed_research": str(response.content),
        "raw_notes": ["\n".join(raw_notes)]
    }

def should_continue(state: ResearcherState) -> Literal["tool_node", "compress_research"]:
    """Determine whether to continue research or provide final answer.

    Determines whether the agent should continue the research loop or provide a 
    final answer based on whether the LLM made tool calls.

    Returns:
        "tool_node": Continue to tool execution
        "compress_research": Stop and compress research
    """
    messages = state["researcher_messages"]
    last_message = messages[-1]

    if last_message.tool_calls:
        return "tool_node"
    return "compress_research"

def after_tools(
        state: ResearcherState
) -> Literal["llm_call", "compress_research"]:

    if (
        state.get("search_disabled", False)
        or state.get("search_call", 0) >= MAX_SEARCH_CALLS
        or state.get("tool_call_iterations", 0) >= MAX_TOOL_ITERATIONS
    ):
        return "compress_research"

    return "llm_call"