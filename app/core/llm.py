"""LLM wrapper around the Anthropic Claude API.

Isolating all provider-specific calls here means the rest of the framework
(RAG chain, agent orchestrator) never imports `anthropic` directly. Swapping
providers, or supporting multiple providers side by side, only touches this
module.
"""
from __future__ import annotations

import logging
from functools import lru_cache
from typing import Any

import anthropic
from tenacity import retry, retry_if_exception_type, stop_after_attempt, wait_exponential

from app.config import get_settings

logger = logging.getLogger(__name__)

RETRYABLE_EXCEPTIONS = (
    anthropic.APIConnectionError,
    anthropic.RateLimitError,
    anthropic.InternalServerError,
)


class LLMClient:
    def __init__(self, model: str | None = None, api_key: str | None = None):
        settings = get_settings()
        self.model = model or settings.anthropic_model
        self._client = anthropic.Anthropic(api_key=api_key or settings.anthropic_api_key)

    @retry(
        retry=retry_if_exception_type(RETRYABLE_EXCEPTIONS),
        wait=wait_exponential(multiplier=1, min=1, max=10),
        stop=stop_after_attempt(3),
        reraise=True,
    )
    def complete(
        self,
        system: str,
        messages: list[dict[str, Any]],
        max_tokens: int = 1024,
        tools: list[dict] | None = None,
    ) -> anthropic.types.Message:
        """Thin, retrying wrapper over messages.create.

        Retries only on transient errors (connection issues, rate limits,
        5xx) — a 400 (bad request) fails fast since retrying won't fix it.
        """
        kwargs: dict[str, Any] = {
            "model": self.model,
            "system": system,
            "max_tokens": max_tokens,
            "messages": messages,
        }
        if tools:
            kwargs["tools"] = tools
        return self._client.messages.create(**kwargs)

    def simple_answer(self, system: str, user_message: str, max_tokens: int = 512) -> str:
        response = self.complete(
            system=system,
            messages=[{"role": "user", "content": user_message}],
            max_tokens=max_tokens,
        )
        return "".join(block.text for block in response.content if block.type == "text")


@lru_cache
def get_llm_client() -> LLMClient:
    return LLMClient()