import asyncio

from langchain_core.messages import HumanMessage

from src.db.checkpointer import checkpointer
from src.graphs.research_graph import build_research_graph

agent = build_research_graph(checkpointer=checkpointer)

async def run_research(query: str, thread_id: str) -> dict:
    config = {"configurable": {"thread_id": thread_id}}

    return await agent.ainvoke(
        {"messages": [HumanMessage(content=query)]}, config=config
    )
