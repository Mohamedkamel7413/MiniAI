from fastapi import APIRouter

from app.core.agent import Agent
from app.schemas import AgentRequest, AgentResponse

router = APIRouter(prefix="/agent", tags=["agent"])


@router.post("", response_model=AgentResponse)
def run_agent(payload: AgentRequest) -> AgentResponse:
    """Tool-using agent endpoint: unlike /chat (fixed single retrieval),
    the model itself decides whether and how many times to search."""
    agent = Agent()
    result = agent.run(payload.message)
    return AgentResponse(answer=result["answer"], trace=result["trace"])