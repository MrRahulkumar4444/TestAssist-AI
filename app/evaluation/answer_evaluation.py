"""Answer evaluation metrics: relevance, groundedness, citation coverage, and abstention."""

import re
from dataclasses import dataclass

_STOPWORDS = {
    "the", "is", "are", "was", "were", "a", "an", "to", "of", "in", "for",
    "on", "with", "and", "or", "not", "this", "that", "it", "you", "your",
    "can", "from", "by", "as", "be", "if", "when", "using", "use", "mode",
    "source", "retrieved", "facts", "solution", "references", "note",
}


def _content_tokens(text: str) -> set[str]:
    return {
        t
        for t in re.findall(r"[a-z0-9_]+", text.lower())
        if len(t) > 2 and t not in _STOPWORDS
    }


@dataclass
class AnswerQueryEval:
    """Evaluation scores for a single generated answer."""

    query: str
    should_abstain: bool
    abstained: bool
    answer_relevance: float
    groundedness: float
    citation_coverage: float
    abstention_correct: bool


def score_answer_relevance(
    query: str, answer: str, expected_keywords: list[str]
) -> float:
    """Measure overlap with expected technical keywords and query terms."""
    answer_lower = answer.lower()
    if expected_keywords:
        matched = sum(1 for kw in expected_keywords if kw.lower() in answer_lower)
        return round(matched / len(expected_keywords), 4)

    q_tokens = _content_tokens(query)
    a_tokens = _content_tokens(answer)
    if not q_tokens:
        return 0.0
    return round(len(q_tokens & a_tokens) / len(q_tokens), 4)


def score_groundedness(answer: str, context_texts: list[str]) -> float:
    """Estimate fraction of non-boilerplate answer terms grounded in retrieved context."""
    if not context_texts:
        return 0.0
    # Strip boilerplate UI headings/notes from fallback or prompt formatting
    cleaned_answer = re.sub(r"> \*Note:.*?\*", "", answer, flags=re.DOTALL)
    cleaned_answer = re.sub(r"###\s+.*", "", cleaned_answer)
    answer_tokens = _content_tokens(cleaned_answer)
    if not answer_tokens:
        return 0.0

    context_tokens: set[str] = set()
    for ctx in context_texts:
        context_tokens.update(_content_tokens(ctx))

    if not context_tokens:
        return 0.0
    grounded_count = len(answer_tokens & context_tokens)
    return round(grounded_count / len(answer_tokens), 4)


def score_citation_coverage(answer: str, retrieved_doc_names: list[str]) -> float:
    """Measure whether retrieved source document names are cited in the answer."""
    unique_docs = list(dict.fromkeys(retrieved_doc_names))
    if not unique_docs:
        return 0.0
    answer_lower = answer.lower()
    cited = sum(1 for doc in unique_docs if doc.lower() in answer_lower)
    # Also reward explicit [Source: ...] citation presence even if only top docs cited
    if cited == 0 and "[source:" in answer_lower:
        return 0.5
    return round(min(1.0, cited / min(len(unique_docs), 2)), 4)


def aggregate_answer_metrics(results: list[AnswerQueryEval]) -> dict[str, float | int]:
    """Compute aggregate answer relevance, groundedness, citation coverage, and abstention accuracy."""
    if not results:
        return {
            "num_queries": 0,
            "avg_answer_relevance": 0.0,
            "avg_groundedness": 0.0,
            "avg_citation_coverage": 0.0,
            "abstention_accuracy": 0.0,
        }
    in_domain = [r for r in results if not r.should_abstain]
    n_all = len(results)
    n_in = max(1, len(in_domain))

    return {
        "num_queries": n_all,
        "in_domain_queries": len(in_domain),
        "out_of_domain_queries": n_all - len(in_domain),
        "avg_answer_relevance": round(
            sum(r.answer_relevance for r in in_domain) / n_in, 4
        )
        if in_domain
        else 0.0,
        "avg_groundedness": round(
            sum(r.groundedness for r in in_domain) / n_in, 4
        )
        if in_domain
        else 0.0,
        "avg_citation_coverage": round(
            sum(r.citation_coverage for r in in_domain) / n_in, 4
        )
        if in_domain
        else 0.0,
        "abstention_accuracy": round(
            sum(1 for r in results if r.abstention_correct) / n_all, 4
        ),
    }
