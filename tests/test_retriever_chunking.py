"""Unit tests for the pure-logic chunk_text function (no external deps)."""
import pytest

from app.core.retriever import chunk_text


def test_chunk_text_splits_long_text_with_overlap():
    text = "a" * 2000
    chunks = chunk_text(text, chunk_size=800, overlap=100)

    assert len(chunks) > 1
    for chunk in chunks[:-1]:
        assert len(chunk) == 800


def test_chunk_text_short_text_returns_single_chunk():
    text = "short document"
    chunks = chunk_text(text, chunk_size=800, overlap=100)
    assert chunks == [text]


def test_chunk_text_empty_text_returns_no_chunks():
    assert chunk_text("", chunk_size=800, overlap=100) == []


def test_chunk_text_rejects_invalid_overlap():
    with pytest.raises(ValueError):
        chunk_text("some text", chunk_size=100, overlap=100)
        