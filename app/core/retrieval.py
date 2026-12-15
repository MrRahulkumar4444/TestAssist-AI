"""Hybrid retrieval pipeline combining ChromaDB cosine search, BM25, reranking, and caching."""

import re
import threading
import time
from collections import OrderedDict
from dataclasses import dataclass
from typing import Any

from rank_bm25 import BM25Okapi

from app.core.embeddings import EmbeddingService
from app.core.reranking import RankedChunk, RelevanceReranker
from app.core.vector_store import ChromaVectorStore, StoredChunk


@dataclass
class RetrievalResult:
    """Output of the hybrid retrieval stage including timing and cache telemetry."""

    chunks: list[RankedChunk]
    retrieval_time_ms: float
    cache_hit: bool
    below_threshold_count: int
    top_raw_score: float


def _bm25_tokenize(text: str) -> list[str]:
    return re.findall(r"[a-z0-9_]+", text.lower())


class HybridRetriever:
    """Combines dense semantic similarity and sparse BM25 lexical search with caching."""

    def __init__(
        self,
        vector_store: ChromaVectorStore,
        embedding_service: EmbeddingService,
        reranker: RelevanceReranker | None = None,
        *,
        alpha: float = 0.70,
        enable_cache: bool = True,
        cache_max_size: int = 256,
    ) -> None:
        self.vector_store = vector_store
        self.embedding_service = embedding_service
        self.reranker = reranker or RelevanceReranker()
        self.alpha = alpha
        self.enable_cache = enable_cache
        self.cache_max_size = cache_max_size

        self._bm25_lock = threading.Lock()
        self._bm25_version: int = -1
        self._bm25_index: BM25Okapi | None = None
        self._bm25_chunks: list[StoredChunk] = []

        self._cache_lock = threading.Lock()
        self._cache: OrderedDict[tuple[Any, ...], RetrievalResult] = OrderedDict()
        self._hits = 0
        self._misses = 0

    def _ensure_bm25_index(self) -> tuple[BM25Okapi | None, list[StoredChunk]]:
        current_version = self.vector_store.version
        with self._bm25_lock:
            if self._bm25_index is not None and self._bm25_version == current_version:
                return self._bm25_index, self._bm25_chunks

            chunks = self.vector_store.get_all_chunks()
            if not chunks:
                self._bm25_index = None
                self._bm25_chunks = []
                self._bm25_version = current_version
                return None, []

            tokenized_corpus = [_bm25_tokenize(c.text) for c in chunks]
            self._bm25_index = BM25Okapi(tokenized_corpus)
            self._bm25_chunks = chunks
            self._bm25_version = current_version
            return self._bm25_index, self._bm25_chunks

    def retrieve(
        self,
        query: str,
        *,
        top_k: int = 5,
        similarity_threshold: float = 0.28,
        use_hybrid: bool = True,
        use_reranking: bool = True,
    ) -> RetrievalResult:
        """Retrieve, fuse, optionally rerank, and threshold-filter relevant chunks."""
        start = time.perf_counter()
        normalized_query = " ".join(query.strip().split())
        cache_key = (
            normalized_query,
            top_k,
            round(similarity_threshold, 4),
            use_hybrid,
            use_reranking,
            round(self.alpha, 3),
            self.vector_store.version,
        )

        if self.enable_cache:
            with self._cache_lock:
                cached = self._cache.get(cache_key)
                if cached is not None:
                    self._cache.move_to_end(cache_key)
                    self._hits += 1
                    elapsed_ms = (time.perf_counter() - start) * 1000.0
                    return RetrievalResult(
                        chunks=cached.chunks,
                        retrieval_time_ms=round(elapsed_ms, 2),
                        cache_hit=True,
                        below_threshold_count=cached.below_threshold_count,
                        top_raw_score=cached.top_raw_score,
                    )
                self._misses += 1

        candidate_k = max(top_k * 3, 12)
        query_embedding = self.embedding_service.embed_query(normalized_query)
        dense_hits = self.vector_store.query_similar(query_embedding, top_k=candidate_k)

        merged_map: dict[str, dict[str, Any]] = {}
        for chunk in dense_hits:
            merged_map[chunk.chunk_id] = {
                "chunk": chunk,
                "semantic": chunk.semantic_score,
                "keyword": 0.0,
            }

        if use_hybrid:
            bm25_index, all_chunks = self._ensure_bm25_index()
            if bm25_index is not None and all_chunks:
                q_tokens = _bm25_tokenize(normalized_query)
                if q_tokens:
                    scores = bm25_index.get_scores(q_tokens)
                    max_score = float(max(scores)) if len(scores) > 0 else 0.0
                    if max_score > 0.0:
                        # Take top candidate_k lexical matches
                        top_indices = sorted(
                            range(len(scores)),
                            key=lambda idx: scores[idx],
                            reverse=True,
                        )[:candidate_k]
                        for idx in top_indices:
                            raw_s = float(scores[idx])
                            if raw_s <= 0.0:
                                continue
                            norm_kw = min(1.0, raw_s / max_score)
                            c = all_chunks[idx]
                            if c.chunk_id not in merged_map:
                                merged_map[c.chunk_id] = {
                                    "chunk": c,
                                    "semantic": 0.0,
                                    "keyword": round(norm_kw, 4),
                                }
                            else:
                                merged_map[c.chunk_id]["keyword"] = round(norm_kw, 4)
                    else:
                        # Tiny-corpus fallback when BM25 IDF is 0 (e.g., 1-2 chunks total)
                        q_set = set(q_tokens)
                        for c in all_chunks:
                            c_set = set(_bm25_tokenize(c.text))
                            overlap = len(q_set & c_set) / max(1, len(q_set))
                            if overlap > 0.0:
                                if c.chunk_id not in merged_map:
                                    merged_map[c.chunk_id] = {
                                        "chunk": c,
                                        "semantic": 0.0,
                                        "keyword": round(overlap, 4),
                                    }
                                else:
                                    merged_map[c.chunk_id]["keyword"] = round(overlap, 4)

        candidates: list[RankedChunk] = []
        for entry in merged_map.values():
            sem = float(entry["semantic"])
            kw = float(entry["keyword"])
            fused = (self.alpha * sem + (1.0 - self.alpha) * kw) if use_hybrid else sem
            fused = max(0.0, min(1.0, round(fused, 4)))
            candidates.append(
                RankedChunk(
                    chunk=entry["chunk"],
                    semantic_score=round(sem, 4),
                    keyword_score=round(kw, 4),
                    fused_score=fused,
                    rerank_score=fused,
                    final_score=fused,
                )
            )

        if use_reranking:
            ranked = self.reranker.rerank(normalized_query, candidates, top_k=candidate_k)
        else:
            candidates.sort(key=lambda c: c.final_score, reverse=True)
            ranked = candidates[:candidate_k]

        top_raw = ranked[0].final_score if ranked else 0.0
        filtered = [c for c in ranked if c.final_score >= similarity_threshold][:top_k]
        below_count = max(0, len(ranked) - len(filtered))
        elapsed_ms = (time.perf_counter() - start) * 1000.0

        result = RetrievalResult(
            chunks=filtered,
            retrieval_time_ms=round(elapsed_ms, 2),
            cache_hit=False,
            below_threshold_count=below_count,
            top_raw_score=round(top_raw, 4),
        )

        if self.enable_cache:
            with self._cache_lock:
                self._cache[cache_key] = result
                self._cache.move_to_end(cache_key)
                if len(self._cache) > self.cache_max_size:
                    self._cache.popitem(last=False)

        return result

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
