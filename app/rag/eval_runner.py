from __future__ import annotations

import logging
import time
from collections.abc import Callable

from app.rag.eval_models import (
    RAGEvalCase,
    RetrievalEvaluationOutput,
    RetrievedDocument,
)
from app.rag.eval_service import (
    build_failed_retrieval_eval_result,
    build_retrieval_eval_result,
)
from app.rag.retrieval_summary import (
    build_retrieval_summary,
)
from app.rag.retrievers.base import Retriever

logger = logging.getLogger(__name__)

def _validate_unique_case_ids(
    cases: list[RAGEvalCase],
) -> None:
    """确保批次内的评测样例 ID 唯一。"""

    seen_case_ids: set[str] = set()

    for case in cases:
        if case.case_id in seen_case_ids:
            raise ValueError(
                f"Duplicate case_id: {case.case_id}"
            )

        seen_case_ids.add(case.case_id)

def run_retrieval_evaluation(
    cases: list[RAGEvalCase],
    retriever: Retriever,
    k: int,
    clock: Callable[[], float] = (
        time.perf_counter
    ),
) -> RetrievalEvaluationOutput:
    """
    执行一次批量检索评测。

    单条样例检索失败不会中断整个批次：
    该样例记录 error_type 与 error，
    并以 hit=False、RR=0 计入指标分母。
    """

    if k < 1:
        raise ValueError(
            "k must be greater than zero"
        )

    _validate_unique_case_ids(cases)

    results = []

    retrieved_documents_by_case: dict[
        str,
        list[RetrievedDocument],
    ] = {}

    failed_case_ids: set[str] = set()

    for case in cases:
        started_at = clock()

        try:
            documents = retriever.retrieve(
                query=case.question,
                k=k,
            )

        except Exception as exc:
            latency_ms = max(
                (clock() - started_at) * 1000,
                0.0,
            )

            logger.exception(
                (
                    "Retrieval evaluation case "
                    "failed case_id=%s "
                    "error_type=%s"
                ),
                case.case_id,
                type(exc).__name__,
            )

            failed_case_ids.add(case.case_id)

            retrieved_documents_by_case[
                case.case_id
            ] = []

            results.append(
                build_failed_retrieval_eval_result(
                    case=case,
                    error=exc,
                    latency_ms=latency_ms,
                )
            )

            continue

        finished_at = clock()

        latency_ms = (
            finished_at - started_at
        ) * 1000

        if latency_ms < 0:
            raise ValueError(
                "clock must not move backwards"
            )

        retrieved_documents_by_case[
            case.case_id
        ] = documents

        result = build_retrieval_eval_result(
            case=case,
            documents=documents,
            k=k,
            latency_ms=latency_ms,
            total_tokens=0,
        )

        results.append(result)

    summary = build_retrieval_summary(
        cases=cases,
        retrieved_documents_by_case=(
            retrieved_documents_by_case
        ),
        k=k,
        failed_case_ids=failed_case_ids,
    )

    return RetrievalEvaluationOutput(
        summary=summary,
        results=results,
    )