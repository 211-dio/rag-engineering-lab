"""RAG evaluation components."""

from app.rag.dataset import (
    load_eval_cases,
)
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
    build_failed_retrieval_eval_result,
    build_retrieval_eval_result,
)
from app.rag.offline_eval import (
    build_demo_retriever,
    run_offline_retrieval_evaluation,
    save_retrieval_evaluation,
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

__all__ = [
    "MockRetriever",
    "RAGEvalCase",
    "RAGEvalResult",
    "RetrievalEvaluationOutput",
    "RetrievalEvaluationSummary",
    "RetrievedDocument",
    "Retriever",
    "build_demo_retriever",
    "build_failed_retrieval_eval_result",
    "build_retrieval_eval_result",
    "build_retrieval_summary",
    "evaluate_retrieval",
    "hit_at_k",
    "load_eval_cases",
    "reciprocal_rank",
    "run_offline_retrieval_evaluation",
    "run_retrieval_evaluation",
    "save_retrieval_evaluation",
]