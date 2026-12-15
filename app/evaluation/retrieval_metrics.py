"""Retrieval evaluation metrics: Precision@K, Recall@K, MRR, HitRate@K, and latency."""

from dataclasses import dataclass


@dataclass
class RetrievalQueryEval:
    """Single-query retrieval evaluation result."""

    query: str
    expected_docs: list[str]
    retrieved_docs: list[str]
    precision_at_k: float
    recall_at_k: float
    reciprocal_rank: float
    hit: bool
    latency_ms: float


def compute_precision_at_k(retrieved_docs: list[str], relevant_docs: list[str], k: int) -> float:
    """Fraction of top-K retrieved unique documents that are relevant."""
    if k <= 0 or not retrieved_docs:
        return 0.0
    top_k_docs = list(dict.fromkeys(retrieved_docs[:k]))
    if not top_k_docs:
        return 0.0
    relevant_set = set(relevant_docs)
    hits = sum(1 for d in top_k_docs if d in relevant_set)
    return round(hits / len(top_k_docs), 4)


def compute_recall_at_k(retrieved_docs: list[str], relevant_docs: list[str], k: int) -> float:
    """Fraction of expected relevant documents found in top-K retrieved results."""
    if not relevant_docs:
        return 1.0 if not retrieved_docs else 0.0
    top_k_set = set(retrieved_docs[:k])
    relevant_set = set(relevant_docs)
    hits = len(top_k_set & relevant_set)
    return round(hits / len(relevant_set), 4)


def compute_reciprocal_rank(retrieved_docs: list[str], relevant_docs: list[str]) -> float:
    """1 / rank of first relevant document (1-indexed), or 0.0 if none found."""
    relevant_set = set(relevant_docs)
    for rank, doc in enumerate(retrieved_docs, start=1):
        if doc in relevant_set:
            return round(1.0 / rank, 4)
    return 0.0


def aggregate_retrieval_metrics(results: list[RetrievalQueryEval]) -> dict[str, float | int]:
    """Compute macro-averaged Precision@K, Recall@K, MRR, HitRate, and latency."""
    if not results:
        return {
            "num_queries": 0,
            "precision_at_k": 0.0,
            "recall_at_k": 0.0,
            "mrr": 0.0,
            "hit_rate": 0.0,
            "avg_latency_ms": 0.0,
        }
    n = len(results)
    return {
        "num_queries": n,
        "precision_at_k": round(sum(r.precision_at_k for r in results) / n, 4),
        "recall_at_k": round(sum(r.recall_at_k for r in results) / n, 4),
        "mrr": round(sum(r.reciprocal_rank for r in results) / n, 4),
        "hit_rate": round(sum(1 for r in results if r.hit) / n, 4),
        "avg_latency_ms": round(sum(r.latency_ms for r in results) / n, 2),
    }
