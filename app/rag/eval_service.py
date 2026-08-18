from __future__ import annotations

from app.rag.eval_models import (
    RAGEvalCase,
    RAGEvalResult,
    RetrievedDocument,
)
from app.rag.retrieval_metrics import (
    evaluate_retrieval,
)

def build_retrieval_eval_result(
    case: RAGEvalCase,
    documents: list[RetrievedDocument],
    k: int,
    latency_ms: float = 0.0,
    total_tokens: int = 0,
) -> RAGEvalResult:
    """构建一条仅包含检索指标的 RAG 评测结果。"""

    if k < 1:
        raise ValueError(
            "k must be greater than zero"
        )

    if latency_ms < 0:
        raise ValueError(
            "latency_ms must not be negative"
        )

    if total_tokens < 0:
        raise ValueError(
            "total_tokens must not be negative"
        )

    ordered_documents = sorted(
        documents,
        key=lambda document: document.rank,
    )

    hit, rank_score = evaluate_retrieval(
        documents=ordered_documents,
        expected_source_ids=(
            case.expected_source_ids
        ),
        k=k,
    )

    return RAGEvalResult(
        case_id=case.case_id,
        question=case.question,
        case_type=case.case_type,
        retrieved_documents=ordered_documents,
        answer=None,
        hit_at_k=hit,
        reciprocal_rank=rank_score,
        is_refusal=False,
        is_grounded=False,
        latency_ms=latency_ms,
        total_tokens=total_tokens,
        error_type=None,
        error=None,
    )

def build_failed_retrieval_eval_result(
    case: RAGEvalCase,
    error: Exception,
    latency_ms: float = 0.0,
) -> RAGEvalResult:
    """构建一条检索执行失败的 RAG 评测结果。"""

    if latency_ms < 0:
        raise ValueError(
            "latency_ms must not be negative"
        )

    error_message = str(error).strip()

    if not error_message:
        error_message = type(error).__name__

    return RAGEvalResult(
        case_id=case.case_id,
        question=case.question,
        case_type=case.case_type,
        retrieved_documents=[],
        answer=None,
        hit_at_k=False,
        reciprocal_rank=0.0,
        is_refusal=False,
        is_grounded=False,
        latency_ms=latency_ms,
        total_tokens=0,
        error_type=type(error).__name__,
        error=error_message,
    )