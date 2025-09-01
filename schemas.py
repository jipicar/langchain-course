from typing import List

from pydantic import BaseModel, Field


class Source(BaseModel):
    """Schema for a source used by the agent"""

    url: str = Field(description="URL to the source page")


class AgentResponse(BaseModel):
    """Schema for a response from the agent with answer and source"""

    answer: str = Field(description="Answer from the agent to the query")
    source: List[Source] = Field(
        default_factory=list,
        description="List of sources used by the agent to generate answers",
    )
