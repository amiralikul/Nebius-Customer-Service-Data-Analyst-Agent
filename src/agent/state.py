"""Agent state definition."""

from typing import Annotated, Optional

from langchain_core.messages import AnyMessage
from langgraph.graph.message import add_messages
from pydantic import BaseModel, Field


class AgentState(BaseModel):
    """State that flows through the agent graph."""

    messages: Annotated[list[AnyMessage], add_messages] = Field(default_factory=list)
    query_type: Optional[str] = None
    route_reasoning: Optional[str] = None
    iteration_count: int = 0
    session_id: Optional[str] = None
    profile_handled: bool = False
