"""API-level tests using FastAPI's TestClient.

Every external dependency (retriever/Chroma, LLM/Anthropic) is patched at
the point each router imports it, so these tests exercise the full
request/response cycle without needing real network access or API keys.
"""
from unittest.mock import patch

from fastapi.testclient import TestClient

from app.main import app

client = TestClient(app)


def test_health_endpoint():
    with patch("app.main.get_retriever") as mock_get_retriever:
        mock_get_retriever.return_value.count.return_value = 42
        response = client.get("/health")

    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "ok"
    assert body["indexed_chunks"] == 42


def test_index_document_endpoint():
    with patch("app.routers.documents.get_retriever") as mock_get_retriever:
        mock_get_retriever.return_value.index_document.return_value = 5
        response = client.post(
            "/documents",
            json={"doc_id": "doc-1", "text": "hello world", "metadata": {"source": "test"}},
        )

    assert response.status_code == 200
    assert response.json() == {"doc_id": "doc-1", "chunks_indexed": 5}


def test_index_document_rejects_empty_text():
    response = client.post("/documents", json={"doc_id": "doc-1", "text": ""})
    assert response.status_code == 422


def test_chat_endpoint_returns_answer_and_sources(fake_retriever, fake_llm):
    with patch("app.routers.chat.get_retriever", return_value=fake_retriever), \
         patch("app.routers.chat.get_llm_client", return_value=fake_llm):
        response = client.post("/chat", json={"message": "What is the capital of France?"})

    assert response.status_code == 200
    body = response.json()
    assert body["answer"] == "Paris."
    assert len(body["sources"]) == 1
    fake_llm.simple_answer.assert_called_once()


def test_agent_endpoint_returns_final_answer():
    with patch("app.routers.agent.Agent") as mock_agent_cls:
        mock_agent_cls.return_value.run.return_value = {
            "answer": "The capital of France is Paris.",
            "trace": [{"tool": "search_documents", "input": {"query": "capital of France"}}],
        }
        response = client.post("/agent", json={"message": "capital of France?"})

    assert response.status_code == 200
    body = response.json()
    assert "Paris" in body["answer"]
    assert body["trace"][0]["tool"] == "search_documents"