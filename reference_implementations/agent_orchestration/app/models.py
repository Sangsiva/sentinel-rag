from pydantic import BaseModel, Field
from typing import Optional


class QueryRequest(BaseModel):
    question: str = Field(
        ...,
        min_length=3,
        max_length=1000,
        description="The question to ask about the indexed PDF documents",
    )


class QueryResponse(BaseModel):
    question: str
    question_type: str
    answer: str
    metadata: Optional[dict] = None
