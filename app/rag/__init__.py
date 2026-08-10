"""RAG evaluation components."""

from app.rag.eval_models import (
    RAGEvalCase,
    RAGEvalResult,
    RetrievalEvaluationSummary,
    RetrievedDocument,
)
from app.rag.eval_service import (
    build_retrieval_eval_result,
)
from app.rag.retrieval_metrics import (
    evaluate_retrieval,
    hit_at_k,
    reciprocal_rank,
)
from app.rag.retrieval_summary import (
    build_retrieval_summary,
)

__all__ = [
    "RAGEvalCase",
    "RAGEvalResult",
    "RetrievalEvaluationSummary",
    "RetrievedDocument",
    "build_retrieval_eval_result",
    "build_retrieval_summary",
    "evaluate_retrieval",
    "hit_at_k",
    "reciprocal_rank",
]