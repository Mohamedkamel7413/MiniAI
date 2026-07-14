"""Pydantic request/response models shared across routers."""
from __future__ import annotations

from pydantic import BaseModel, Field


class DocumentIn(BaseModel):
    doc_id: str = Field(..., description="Caller-supplied unique id for the document.")
    text: str = Field(..., min_length=1)
    metadata: dict = Field(default_factory=dict)


class DocumentIndexed(BaseModel):
    doc_id: str
    chunks_indexed: int


class ChatRequest(BaseModel):
    message: str = Field(..., min_length=1)
    top_k: int = 4


class ChatResponse(BaseModel):
    answer: str
    sources: list[dict]


class AgentRequest(BaseModel):
    message: str = Field(..., min_length=1)


class AgentResponse(BaseModel):
    answer: str
    trace: list[dict]


class HealthResponse(BaseModel):
    status: str
    indexed_chunks: int