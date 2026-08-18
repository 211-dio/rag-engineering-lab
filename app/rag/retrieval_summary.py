from __future__ import annotations

from app.rag.eval_models import (
    RAGEvalCase,
    RetrievalEvaluationSummary,
    RetrievedDocument,
)
from app.rag.retrieval_metrics import (
    evaluate_retrieval,
)

def build_retrieval_summary(
    cases: list[RAGEvalCase],
    retrieved_documents_by_case: dict[
        str,
        list[RetrievedDocument],
    ],
    k: int,
    failed_case_ids: set[str] | None = None,
) -> RetrievalEvaluationSummary:
    """
    汇总批量检索指标。

    只有 expected_source_ids 非空的样例
    才参与 Hit@K 和 MRR 计算。

    检索失败的样例不会从分母中剔除，
    以避免虚高 Hit Rate 与 MRR。
    """

    if k < 1:
        raise ValueError(
            "k must be greater than zero"
        )

    failed_ids = failed_case_ids or set()

    total_cases = len(cases)
    evaluated_cases = 0
    hit_count = 0
    reciprocal_rank_total = 0.0
    retrieval_failed_cases = 0

    seen_case_ids: set[str] = set()

    for case in cases:
        if case.case_id in seen_case_ids:
            raise ValueError(
                f"Duplicate case_id: {case.case_id}"
            )

        seen_case_ids.add(case.case_id)

        if case.case_id in failed_ids:
            retrieval_failed_cases += 1

        if not case.expected_source_ids:
            continue

        evaluated_cases += 1

        documents = retrieved_documents_by_case.get(
            case.case_id,
            [],
        )

        hit, mrr = evaluate_retrieval(
            documents=documents,
            expected_source_ids=(
                case.expected_source_ids
            ),
            k=k,
        )

        if hit:
            hit_count += 1

        reciprocal_rank_total += mrr

    if evaluated_cases == 0:
        hit_rate_at_k = 0.0
        mean_reciprocal_rank = 0.0
    else:
        hit_rate_at_k = (
            hit_count / evaluated_cases
        )
        mean_reciprocal_rank = (
            reciprocal_rank_total / evaluated_cases
        )

    return RetrievalEvaluationSummary(
        total_cases=total_cases,
        evaluated_cases=evaluated_cases,
        hit_count=hit_count,
        hit_rate_at_k=hit_rate_at_k,
        mean_reciprocal_rank=mean_reciprocal_rank,
        retrieval_failed_cases=(
            retrieval_failed_cases
        ),
        k=k,
    )