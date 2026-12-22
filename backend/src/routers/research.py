from fastapi import APIRouter

from src.models.api import ResearchRequest, ResearchResponse
from src.services.research_service import run_research


router = APIRouter(prefix="/research", tags=["Research"])


@router.post("/", response_model=ResearchResponse)
async def research(request: ResearchRequest):
    result = await run_research(
        request.query,
        request.thread_id
    )

    return ResearchResponse(
        answer=result["messages"][-1].content,
        thread_id=request.thread_id
    )