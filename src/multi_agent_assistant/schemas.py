"""Request / response schemas — the API contract, enforced by FastAPI."""

from __future__ import annotations

from pydantic import BaseModel, Field


class AskRequest(BaseModel):
    question: str = Field(
        ...,
        min_length=3,
        max_length=1000,
        description="The question to answer from the sample documents.",
    )
    top_k: int = Field(
        default=3, ge=1, le=5, description="How many retrieved chunks to use."
    )


class SourceRef(BaseModel):
    id: str = Field(..., description="Citation id, e.g. S1.")
    document: str
    section: str
    excerpt: str
    score: float = Field(..., ge=0.0, le=1.0)


class AskResponse(BaseModel):
    answer: str
    summary: str
    sources: list[SourceRef] = []
    confidence: float = Field(..., ge=0.0, le=1.0)
    escalate: bool = False
    unsupported_claims: list[str] = []
    trace: list[str] = Field(
        default_factory=list, description="Which agent did what, in order."
    )


class HealthResponse(BaseModel):
    status: str = "ok"
    llm_provider: str
    documents_loaded: int
