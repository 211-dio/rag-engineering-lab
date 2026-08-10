import json
from pathlib import Path

import pytest

from app.exceptions import (
    InputFileError,
)
from app.rag.offline_eval import (
    build_demo_retriever,
    run_offline_retrieval_evaluation,
)

def write_cases(path: Path) -> None:
    payload = [
        {
            "case_id": "rag-basic-001",
            "question": "什么是检索增强生成？",
            "case_type": "answerable",
            "expected_source_ids": [
                "doc-rag-intro"
            ],
            "should_refuse": False,
        },
        {
            "case_id": "rag-basic-002",
            "question": "RAG 为什么需要向量检索？",
            "case_type": "answerable",
            "expected_source_ids": [
                "doc-vector-search"
            ],
            "should_refuse": False,
        },
        {
            "case_id": "rag-unknown-001",
            "question": "知识库中不存在的测试问题",
            "case_type": "unanswerable",
            "expected_source_ids": [],
            "should_refuse": True,
        },
    ]

    path.write_text(
        json.dumps(
            payload,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

def test_demo_retriever_returns_expected_documents() -> None:
    retriever = build_demo_retriever()

    rag_documents = retriever.retrieve(
        query="什么是检索增强生成？",
        k=3,
    )

    vector_documents = retriever.retrieve(
        query="RAG 为什么需要向量检索？",
        k=3,
    )

    assert (
        rag_documents[0].document_id
        == "doc-rag-intro"
    )

    assert [
        document.document_id
        for document in vector_documents
    ] == [
        "doc-keyword-search",
        "doc-vector-search",
    ]

def test_offline_evaluation_saves_result(
    tmp_path: Path,
) -> None:
    input_path = tmp_path / "cases.json"
    output_path = (
        tmp_path
        / "results"
        / "evaluation.json"
    )

    write_cases(input_path)

    output = run_offline_retrieval_evaluation(
        input_path=input_path,
        output_path=output_path,
        k=3,
    )

    assert output_path.exists()

    assert output.summary.k == 3
    assert output.summary.total_cases == 3
    assert output.summary.evaluated_cases == 2
    assert output.summary.hit_count == 2
    assert output.summary.hit_rate_at_k == 1.0

    assert (
            output.summary.mean_reciprocal_rank
            == pytest.approx(0.75)
    )

    assert len(output.results) == 3

    payload = json.loads(
        output_path.read_text(
            encoding="utf-8",
        )
    )

    assert payload["summary"]["total_cases"] == 3
    assert payload["summary"]["evaluated_cases"] == 2
    assert payload["summary"]["hit_count"] == 2

    assert len(payload["results"]) == 3
    assert (
        payload["results"][0]["case_id"]
        == "rag-basic-001"
    )

def test_offline_evaluation_respects_k(
    tmp_path: Path,
) -> None:
    input_path = tmp_path / "cases.json"
    output_path = tmp_path / "evaluation.json"

    write_cases(input_path)

    output = run_offline_retrieval_evaluation(
        input_path=input_path,
        output_path=output_path,
        k=1,
    )

    assert output.summary.k == 1
    assert output.summary.hit_count == 1
    assert output.summary.hit_rate_at_k == 0.5

    assert output.results[0].reciprocal_rank == 1.0
    assert output.results[1].reciprocal_rank == 0.0

    assert (
            output.summary.mean_reciprocal_rank
            == pytest.approx(0.5)
    )

def test_missing_input_file_is_rejected(
    tmp_path: Path,
) -> None:
    with pytest.raises(InputFileError):
        run_offline_retrieval_evaluation(
            input_path=tmp_path / "missing.json",
            output_path=tmp_path / "output.json",
            k=3,
        )

@pytest.mark.parametrize("invalid_k", [0, -1])
def test_invalid_k_is_rejected(
    tmp_path: Path,
    invalid_k: int,
) -> None:
    input_path = tmp_path / "cases.json"
    write_cases(input_path)

    output_path = tmp_path / "output.json"

    with pytest.raises(
        ValueError,
        match="greater than zero",
    ):
        run_offline_retrieval_evaluation(
            input_path=input_path,
            output_path=output_path,
            k=invalid_k,
        )

    assert not output_path.exists()