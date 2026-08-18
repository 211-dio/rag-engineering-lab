import pytest

from app.rag.eval_models import (
    RAGEvalCase,
    RetrievedDocument,
)
from app.rag.eval_runner import (
    run_retrieval_evaluation,
)

class PartiallyFailingRetriever:
    """在指定问题上抛出异常的确定性检索器。"""

    def __init__(
        self,
        failing_questions: set[str],
    ) -> None:
        self._failing_questions = (
            failing_questions
        )
        self.calls: list[str] = []

    def retrieve(
        self,
        query: str,
        k: int,
    ) -> list[RetrievedDocument]:
        self.calls.append(query)

        if query in self._failing_questions:
            raise RuntimeError(
                "simulated retrieval failure"
            )

        return [
            RetrievedDocument(
                document_id="doc-hit",
                content="命中文档",
                score=0.9,
                rank=1,
            )
        ]

def build_case(
    case_id: str,
    question: str,
    expected_source_ids: list[str] | None = None,
) -> RAGEvalCase:
    if expected_source_ids is None:
        expected_source_ids = ["doc-hit"]

    return RAGEvalCase(
        case_id=case_id,
        question=question,
        case_type="answerable",
        expected_source_ids=expected_source_ids,
        should_refuse=False,
    )

def test_single_case_failure_is_isolated() -> None:
    cases = [
        build_case("c1", "第一个问题"),
        build_case("c2", "失败问题"),
        build_case("c3", "第三个问题"),
    ]

    retriever = PartiallyFailingRetriever(
        failing_questions={"失败问题"},
    )

    output = run_retrieval_evaluation(
        cases=cases,
        retriever=retriever,
        k=3,
    )

    # 异常之后的样例仍然被检索
    assert len(retriever.calls) == 3

    summary = output.summary

    assert summary.total_cases == 3
    assert summary.evaluated_cases == 3
    assert summary.retrieval_failed_cases == 1
    assert summary.hit_count == 2

    assert (
        summary.hit_rate_at_k
        == pytest.approx(2 / 3)
    )
    assert (
        summary.mean_reciprocal_rank
        == pytest.approx(2 / 3)
    )

    assert len(output.results) == 3

    failed_result = output.results[1]

    assert failed_result.case_id == "c2"
    assert failed_result.hit_at_k is False
    assert failed_result.reciprocal_rank == 0.0
    assert failed_result.retrieved_documents == []
    assert (
        failed_result.error_type
        == "RuntimeError"
    )
    assert (
        failed_result.error
        == "simulated retrieval failure"
    )

    assert output.results[0].hit_at_k is True
    assert output.results[0].error_type is None

    assert output.results[2].hit_at_k is True
    assert output.results[2].error is None

def test_all_cases_failing_report_zero_metrics() -> None:
    cases = [
        build_case("c1", "失败一"),
        build_case("c2", "失败二"),
    ]

    retriever = PartiallyFailingRetriever(
        failing_questions={
            "失败一",
            "失败二",
        },
    )

    output = run_retrieval_evaluation(
        cases=cases,
        retriever=retriever,
        k=3,
    )

    summary = output.summary

    assert summary.evaluated_cases == 2
    assert summary.retrieval_failed_cases == 2
    assert summary.hit_count == 0
    assert summary.hit_rate_at_k == 0.0
    assert summary.mean_reciprocal_rank == 0.0

    assert all(
        result.error_type == "RuntimeError"
        for result in output.results
    )

def test_unlabeled_failure_counts_only_as_failure() -> None:
    cases = [
        build_case("c1", "第一个问题"),
        build_case(
            "c2",
            "失败问题",
            expected_source_ids=[],
        ),
    ]

    retriever = PartiallyFailingRetriever(
        failing_questions={"失败问题"},
    )

    output = run_retrieval_evaluation(
        cases=cases,
        retriever=retriever,
        k=3,
    )

    summary = output.summary

    # 无标注样例不进入 Hit@K 分母，
    # 但仍要计入检索失败数
    assert summary.total_cases == 2
    assert summary.evaluated_cases == 1
    assert summary.retrieval_failed_cases == 1
    assert summary.hit_rate_at_k == 1.0