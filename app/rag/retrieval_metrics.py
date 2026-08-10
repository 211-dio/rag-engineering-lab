from __future__ import annotations

from collections.abc import Iterable

from app.rag.eval_models import RetrievedDocument

def _normalize_source_ids(
    expected_source_ids: Iterable[str],
) -> set[str]:
    """清理并标准化期望文档 ID。"""

    return {
        source_id.strip()
        for source_id in expected_source_ids
        if source_id and source_id.strip()
    }

def _validate_k(k: int) -> None:
    if k < 1:
        raise ValueError("k must be greater than zero")

def hit_at_k(
    documents: list[RetrievedDocument],
    expected_source_ids: Iterable[str],
    k: int,
) -> bool:
    """判断期望文档是否出现在前 K 个检索结果中。"""

    _validate_k(k)

    expected_ids = _normalize_source_ids(
        expected_source_ids
    )

    if not expected_ids:
        return False

    top_k_documents = documents[:k]

    return any(
        document.document_id in expected_ids
        for document in top_k_documents
    )

def reciprocal_rank(
    documents: list[RetrievedDocument],
    expected_source_ids: Iterable[str],
) -> float:
    """
    计算第一个正确文档的倒数排名。

    例如：
    - 正确文档在第 1 位，返回 1.0
    - 正确文档在第 2 位，返回 0.5
    - 正确文档在第 3 位，返回 0.333...
    - 没有命中，返回 0.0
    """

    expected_ids = _normalize_source_ids(
        expected_source_ids
    )

    if not expected_ids:
        return 0.0

    for index, document in enumerate(documents, start=1):
        if document.document_id in expected_ids:
            return 1.0 / index

    return 0.0

def evaluate_retrieval(
    documents: list[RetrievedDocument],
    expected_source_ids: Iterable[str],
    k: int,
) -> tuple[bool, float]:
    """同时计算 Hit@K 和 MRR。"""

    return (
        hit_at_k(
            documents=documents,
            expected_source_ids=expected_source_ids,
            k=k,
        ),
        reciprocal_rank(
            documents=documents,
            expected_source_ids=expected_source_ids,
        ),
    )