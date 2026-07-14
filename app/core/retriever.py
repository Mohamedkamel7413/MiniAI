
from __future__ import annotations

import logging
import uuid
from functools import lru_cache
from typing import Sequence

import chromadb

from app.config import get_settings
from app.core.embeddings import EmbeddingService, get_embedding_service

logger = logging.getLogger(__name__)

COLLECTION_NAME = "documents"


def chunk_text(text: str, chunk_size: int = 800, overlap: int = 100) -> list[str]:

    if chunk_size <= overlap:
        raise ValueError("chunk_size must be greater than overlap")

    chunks = []
    start = 0
    while start < len(text):
        end = start + chunk_size
        chunks.append(text[start:end])
        start = end - overlap
    return [c for c in chunks if c.strip()]


class Retriever:
    def __init__(self, embedding_service: EmbeddingService | None = None):
        settings = get_settings()
        self.embedding_service = embedding_service or get_embedding_service()
        self._client = chromadb.PersistentClient(
    path=settings.chroma_persist_dir,
    settings=chromadb.Settings(anonymized_telemetry=False),
)
        self._collection = self._client.get_or_create_collection(COLLECTION_NAME)

    def index_document(self, doc_id: str, text: str, metadata: dict | None = None) -> int:

        chunks = chunk_text(text)
        if not chunks:
            return 0

        embeddings = self.embedding_service.embed_many(chunks)
        ids = [f"{doc_id}::{uuid.uuid4().hex[:8]}" for _ in chunks]
        metadatas = [{**(metadata or {}), "doc_id": doc_id, "chunk_index": i} for i in range(len(chunks))]

        self._collection.add(ids=ids, embeddings=embeddings, documents=chunks, metadatas=metadatas)
        logger.info("Indexed document %s into %d chunks", doc_id, len(chunks))
        return len(chunks)

    def search(self, query: str, top_k: int = 4) -> list[dict]:
        query_embedding = self.embedding_service.embed_one(query)
        result = self._collection.query(query_embeddings=[query_embedding], n_results=top_k)

        hits = []
        docs = result.get("documents", [[]])[0]
        metas = result.get("metadatas", [[]])[0]
        distances = result.get("distances", [[]])[0]
        for doc, meta, dist in zip(docs, metas, distances):
            hits.append({"text": doc, "metadata": meta, "distance": dist})
        return hits

    def count(self) -> int:
        return self._collection.count()


@lru_cache
def get_retriever() -> Retriever:
    return Retriever()