from __future__ import annotations

from typing import Protocol

from app.rag.eval_models import RetrievedDocument

class Retriever(Protocol):
    """统一的 RAG 检索器接口。"""

    def retrieve(
        self,
        query: str,
        k: int,
    ) -> list[RetrievedDocument]:
        """根据查询返回前 K 个检索结果。"""
        ...