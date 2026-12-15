"""CLI and programmatic runner for TechAssist AI retrieval and answer evaluation."""

import json
from pathlib import Path
from typing import Any

from app.config import get_settings
from app.core.pipeline import RAGPipeline
from app.evaluation.answer_evaluation import (
    AnswerQueryEval,
    aggregate_answer_metrics,
    score_answer_relevance,
    score_citation_coverage,
    score_groundedness,
)
from app.evaluation.retrieval_metrics import (
    RetrievalQueryEval,
    aggregate_retrieval_metrics,
    compute_precision_at_k,
    compute_recall_at_k,
    compute_reciprocal_rank,
)
from app.schemas import ChatRequest


def run_full_evaluation(
    *,
    pipeline: RAGPipeline,
    dataset_path: Path | str = Path("evaluation/test_queries.json"),
    k: int = 5,
) -> dict[str, Any]:
    """Evaluate retrieval and answer quality on a labeled JSON query suite."""
    path = Path(dataset_path)
    cases = json.loads(path.read_text(encoding="utf-8"))

    retrieval_evals: list[RetrievalQueryEval] = []
    answer_evals: list[AnswerQueryEval] = []
    details: list[dict[str, Any]] = []

    for case in cases:
        query = case["query"]
        expected_docs: list[str] = case.get("expected_docs", [])
        expected_keywords: list[str] = case.get("expected_keywords", [])
        should_abstain: bool = bool(case.get("should_abstain", False))

        response = pipeline.answer_query(
            ChatRequest(query=query, session_id="eval_runner", top_k=k)
        )
        retrieved_docs = [s.doc_name for s in response.sources]

        if not should_abstain:
            p_at_k = compute_precision_at_k(retrieved_docs, expected_docs, k)
            r_at_k = compute_recall_at_k(retrieved_docs, expected_docs, k)
            rr = compute_reciprocal_rank(retrieved_docs, expected_docs)
            hit = rr > 0.0
            retrieval_evals.append(
                RetrievalQueryEval(
                    query=query,
                    expected_docs=expected_docs,
                    retrieved_docs=retrieved_docs,
                    precision_at_k=p_at_k,
                    recall_at_k=r_at_k,
                    reciprocal_rank=rr,
                    hit=hit,
                    latency_ms=response.metrics.retrieval_time_ms,
                )
            )

        if should_abstain:
            rel_score = 1.0 if response.abstained else 0.0
            ground_score = 1.0 if response.abstained else 0.0
            cit_score = 1.0 if response.abstained else 0.0
        else:
            rel_score = score_answer_relevance(query, response.answer, expected_keywords)
            ground_score = score_groundedness(
                response.answer, [s.snippet for s in response.sources]
            )
            cit_score = score_citation_coverage(response.answer, retrieved_docs)

        abstention_ok = response.abstained == should_abstain
        answer_evals.append(
            AnswerQueryEval(
                query=query,
                should_abstain=should_abstain,
                abstained=response.abstained,
                answer_relevance=rel_score,
                groundedness=ground_score,
                citation_coverage=cit_score,
                abstention_correct=abstention_ok,
            )
        )

        details.append(
            {
                "query": query,
                "should_abstain": should_abstain,
                "abstained": response.abstained,
                "expected_docs": expected_docs,
                "retrieved_docs": list(dict.fromkeys(retrieved_docs)),
                "top_relevance_score": response.metrics.top_relevance_score,
                "retrieval_time_ms": response.metrics.retrieval_time_ms,
                "llm_mode": response.metrics.llm_mode,
                "answer_relevance": rel_score,
                "groundedness": ground_score,
                "citation_coverage": cit_score,
                "abstention_correct": abstention_ok,
            }
        )

    return {
        "k": k,
        "retrieval_metrics": aggregate_retrieval_metrics(retrieval_evals),
        "answer_metrics": aggregate_answer_metrics(answer_evals),
        "details": details,
    }


if __name__ == "__main__":
    settings = get_settings()
    pipe = RAGPipeline(settings)
    pipe.ingestion_service.ingest_directory()
    report = run_full_evaluation(pipeline=pipe)
    print(json.dumps(report, indent=2))
