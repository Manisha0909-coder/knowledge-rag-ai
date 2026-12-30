
from pydantic import BaseModel, Field, field_validator


class QueryRequest(BaseModel):
    """Request schema for querying the RAG system."""

    query: str = Field(
        ...,
        min_length=1,
        description="Question to ask the RAG system",
    )

    @field_validator("query")
    @classmethod
    def validate_query(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("Query cannot be empty or whitespace.")

        return value.strip()


class QueryResponse(BaseModel):
    """Response schema returned by the RAG system."""

    answer: str
    sources: list[str]
    abstained: bool
