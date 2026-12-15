"""Relevance-based reranking and near-duplicate chunk removal."""

import re
from dataclasses import dataclass

from app.core.vector_store import StoredChunk


@dataclass
class RankedChunk:
    """Retrieved chunk enriched with semantic, lexical, fused, and rerank scores."""

    chunk: StoredChunk
    semantic_score: float
    keyword_score: float
    fused_score: float
    rerank_score: float
    final_score: float


def _tokenize(text: str) -> set[str]:
    return set(re.findall(r"[a-z0-9_]+", text.lower()))


def _jaccard_similarity(a: set[str], b: set[str]) -> float:
    if not a or not b:
        return 0.0
    return len(a & b) / len(a | b)


class RelevanceReranker:
    """Reranks candidate chunks by multi-signal technical relevance and removes duplicates."""

    _STOPWORDS = {
        "the", "is", "are", "a", "an", "to", "of", "in", "for", "on", "with",
        "and", "or", "how", "do", "i", "what", "why", "am", "getting", "can",
        "you", "explain", "resolve", "fix", "issue", "problem", "using",
    }

    def __init__(self, duplicate_jaccard_threshold: float = 0.82) -> None:
        self.duplicate_jaccard_threshold = duplicate_jaccard_threshold

    def rerank(
        self,
        query: str,
        candidates: list[RankedChunk],
        top_k: int = 5,
    ) -> list[RankedChunk]:
        """Score candidates using exact technical matches, section alignment, and deduplication."""
        if not candidates:
            return []

        raw_tokens = _tokenize(query)
        query_terms = {t for t in raw_tokens if t not in self._STOPWORDS and len(t) > 1}
        # Capture CamelCase error names or backticked identifiers verbatim
        exact_symbols = set(
            re.findall(r"\b[A-Z][A-Za-z0-9]*(?:Error|Exception|Warning)\b", query)
        )

        rescored: list[RankedChunk] = []
        for item in candidates:
            chunk = item.chunk
            chunk_tokens = _tokenize(chunk.text)
            section_tokens = _tokenize(f"{chunk.doc_name} {chunk.section or ''}")

            term_coverage = (
                len(query_terms & chunk_tokens) / max(1, len(query_terms))
                if query_terms
                else 0.0
            )
            section_match = (
                len(query_terms & section_tokens) / max(1, len(query_terms))
                if query_terms
                else 0.0
            )
            exact_symbol_hit = (
                1.0
                if exact_symbols and any(sym in chunk.text for sym in exact_symbols)
                else 0.0
            )
            has_code = 1.0 if ("```" in chunk.text or ">>>" in chunk.text or "pip " in chunk.text) else 0.0

            # Weighted rerank signal bounded in [0, 1]
            rerank_signal = (
                0.55 * item.fused_score
                + 0.25 * term_coverage
                + 0.10 * section_match
                + 0.07 * exact_symbol_hit
                + 0.03 * has_code
            )
            rerank_signal = max(0.0, min(1.0, round(rerank_signal, 4)))

            # Blend fused score and rerank signal so semantic meaning stays dominant
            final_score = max(
                0.0,
                min(1.0, round(0.60 * item.fused_score + 0.40 * rerank_signal, 4)),
            )

            rescored.append(
                RankedChunk(
                    chunk=chunk,
                    semantic_score=item.semantic_score,
                    keyword_score=item.keyword_score,
                    fused_score=item.fused_score,
                    rerank_score=rerank_signal,
                    final_score=final_score,
                )
            )

        rescored.sort(key=lambda r: r.final_score, reverse=True)

        # Deduplicate near-identical chunks while keeping top-ranked representative
        deduped: list[RankedChunk] = []
        seen_token_sets: list[set[str]] = []
        for candidate in rescored:
            toks = _tokenize(candidate.chunk.text)
            if any(
                _jaccard_similarity(toks, prev) >= self.duplicate_jaccard_threshold
                for prev in seen_token_sets
            ):
                continue
            seen_token_sets.append(toks)
            deduped.append(candidate)
            if len(deduped) >= top_k:
                break

        return deduped
