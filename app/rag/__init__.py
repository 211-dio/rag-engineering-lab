"""RAG evaluation components."""

from app.rag.eval_models import (
    RAGEvalCase,
    RAGEvalResult,
    RetrievalEvaluationOutput,
    RetrievalEvaluationSummary,
    RetrievedDocument,
)
from app.rag.eval_runner import (
    run_retrieval_evaluation,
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
from app.rag.retrievers import (
    MockRetriever,
    Retriever,
)
from app.rag.dataset import (
    load_eval_cases,
)

__all__ = [
    "MockRetriever",
    "RAGEvalCase",
    "RAGEvalResult",
    "RetrievalEvaluationOutput",
    "RetrievalEvaluationSummary",
    "RetrievedDocument",
    "Retriever",
    "build_retrieval_eval_result",
    "build_retrieval_summary",
    "evaluate_retrieval",
    "hit_at_k",
    "reciprocal_rank",
    "run_retrieval_evaluation",
    "load_eval_cases",
]