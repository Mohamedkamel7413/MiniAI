"""Shared pytest fixtures.

Anything that would hit a real network (Anthropic API, a real Chroma
collection on disk, real sentence-transformers weights) is faked here so
`pytest` runs fast, offline, and deterministically.
"""
from __future__ import annotations

from unittest.mock import MagicMock

import pytest


@pytest.fixture
def fake_retriever():
    retriever = MagicMock()
    retriever.search.return_value = [
        {"text": "Paris is the capital of France.", "metadata": {"doc_id": "geo-1"}, "distance": 0.1}
    ]
    retriever.index_document.return_value = 3
    retriever.count.return_value = 3
    return retriever


@pytest.fixture
def fake_llm():
    llm = MagicMock()
    llm.simple_answer.return_value = "Paris."
    return llm