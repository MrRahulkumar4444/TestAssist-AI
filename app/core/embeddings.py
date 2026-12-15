"""Semantic embedding service powered by Sentence Transformers with LRU caching."""

import hashlib
import re
import threading
from collections import OrderedDict
from typing import Any

import numpy as np

from app.utils.logger import get_logger

logger = get_logger(__name__)


class _LocalHashEmbedder:
    """Deterministic bag-of-n-grams embedding fallback for offline/unit-test use."""

    def __init__(self, dimension: int = 384) -> None:
        self.dimension = dimension

    def encode(self, texts: list[str], normalize_embeddings: bool = True) -> np.ndarray:
        vectors = np.zeros((len(texts), self.dimension), dtype=np.float32)
        for idx, text in enumerate(texts):
            tokens = re.findall(r"[a-z0-9_]+", text.lower())
            if not tokens:
                continue
            for tok in tokens:
                digest = hashlib.blake2b(tok.encode("utf-8"), digest_size=8).digest()
                bucket = int.from_bytes(digest[:4], "little") % self.dimension
                sign = 1.0 if (digest[4] % 2 == 0) else -1.0
                vectors[idx, bucket] += sign
            # Add character trigrams for subword/error-code sensitivity
            joined = " ".join(tokens)
            for i in range(max(0, len(joined) - 2)):
                tri = joined[i : i + 3]
                digest = hashlib.blake2b(tri.encode("utf-8"), digest_size=8).digest()
                bucket = int.from_bytes(digest[:4], "little") % self.dimension
                vectors[idx, bucket] += 0.35
            if normalize_embeddings:
                norm = float(np.linalg.norm(vectors[idx]))
                if norm > 0.0:
                    vectors[idx] /= norm
        return vectors


class EmbeddingService:
    """Thread-safe SentenceTransformer embedding service with query embedding cache."""

    def __init__(
        self,
        model_name: str = "all-MiniLM-L6-v2",
        use_local_hash: bool = False,
        enable_cache: bool = True,
        cache_max_size: int = 256,
    ) -> None:
        self.model_name = model_name
        self.use_local_hash = use_local_hash
        self.enable_cache = enable_cache
        self.cache_max_size = cache_max_size

        self._model: Any = None
        self._model_lock = threading.Lock()
        self._cache: OrderedDict[str, list[float]] = OrderedDict()
        self._cache_lock = threading.Lock()
        self._hits = 0
        self._misses = 0

    def _load_model(self) -> Any:
        if self._model is not None:
            return self._model
        with self._model_lock:
            if self._model is not None:
                return self._model
            if self.use_local_hash:
                logger.info("Using deterministic local hash embedding backend.")
                self._model = _LocalHashEmbedder(dimension=384)
            else:
                from sentence_transformers import SentenceTransformer

                logger.info("Loading SentenceTransformer model: %s", self.model_name)
                self._model = SentenceTransformer(self.model_name)
                logger.info("Loaded SentenceTransformer model: %s", self.model_name)
            return self._model

    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        """Generate normalized embeddings for a batch of document texts."""
        if not texts:
            return []
        model = self._load_model()
        vectors = model.encode(texts, normalize_embeddings=True)
        return np.asarray(vectors, dtype=np.float32).tolist()

    def embed_query(self, query: str) -> list[float]:
        """Generate normalized embedding for a query, using LRU cache when enabled."""
        normalized = " ".join(query.strip().split())
        if self.enable_cache:
            with self._cache_lock:
                cached = self._cache.get(normalized)
                if cached is not None:
                    self._cache.move_to_end(normalized)
                    self._hits += 1
                    return cached
                self._misses += 1

        embedding = self.embed_texts([normalized])[0]

        if self.enable_cache:
            with self._cache_lock:
                self._cache[normalized] = embedding
                self._cache.move_to_end(normalized)
                if len(self._cache) > self.cache_max_size:
                    self._cache.popitem(last=False)
        return embedding

    def clear_cache(self) -> None:
        with self._cache_lock:
            self._cache.clear()
            self._hits = 0
            self._misses = 0

    def cache_stats(self) -> dict[str, Any]:
        with self._cache_lock:
            total = self._hits + self._misses
            return {
                "enabled": self.enable_cache,
                "size": len(self._cache),
                "max_size": self.cache_max_size,
                "hits": self._hits,
                "misses": self._misses,
                "hit_rate": round(self._hits / total, 4) if total > 0 else 0.0,
            }
