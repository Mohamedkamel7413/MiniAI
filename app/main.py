"""FastAPI application entrypoint for the MiniAI Platform."""
from __future__ import annotations

import logging

from fastapi import FastAPI

from app.config import get_settings
from app.core.retriever import get_retriever
from app.routers import agent, chat, documents
from app.schemas import HealthResponse

settings = get_settings()
logging.basicConfig(level=settings.log_level)

app = FastAPI(
    title="MiniAI Platform",
    description="Reusable core AI components: RAG retriever, Claude LLM wrapper, and a tool-using agent.",
    version="0.1.0",
)

app.include_router(documents.router)
app.include_router(chat.router)
app.include_router(agent.router)


@app.get("/health", response_model=HealthResponse)
def health() -> HealthResponse:
    retriever = get_retriever()
    return HealthResponse(status="ok", indexed_chunks=retriever.count())