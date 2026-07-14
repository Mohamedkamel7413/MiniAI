
from __future__ import annotations

import hashlib
import logging
from functools import lru_cache
from typing import Sequence

from sentence_transformers import SentenceTransformer

from app.config import get_settings

logger = logging.getLogger(__name__)


class EmbeddingService:
  

    def __init__(self, model_name: str | None = None):
        settings = get_settings()
        self.model_name = model_name or settings.embedding_model
        self._model = SentenceTransformer(self.model_name)
        self._cache: dict[str, list[float]] = {}

    @staticmethod
    def _key(text: str) -> str:
        return hashlib.sha256(text.encode("utf-8")).hexdigest()

    def embed_one(self, text: str) -> list[float]:
        key = self._key(text)
        cached = self._cache.get(key)
        if cached is not None:
            return cached
        vector = self._model.encode(text, normalize_embeddings=True).tolist()
        self._cache[key] = vector
        return vector

    def embed_many(self, texts: Sequence[str]) -> list[list[float]]:

        results: list[list[float] | None] = [None] * len(texts)
        miss_indices: list[int] = []
        miss_texts: list[str] = []

        for i, text in enumerate(texts):
            key = self._key(text)
            cached = self._cache.get(key)
            if cached is not None:
                results[i] = cached
            else:
                miss_indices.append(i)
                miss_texts.append(text)

        if miss_texts:
            vectors = self._model.encode(miss_texts, normalize_embeddings=True, batch_size=32)
            for i, text, vector in zip(miss_indices, miss_texts, vectors):
                vector_list = vector.tolist()
                results[i] = vector_list
                self._cache[self._key(text)] = vector_list

        return results  # type: ignore[return-value]

    def cache_stats(self) -> dict[str, int]:
        return {"cached_entries": len(self._cache)}


@lru_cache
def get_embedding_service() -> EmbeddingService:
    return EmbeddingService()