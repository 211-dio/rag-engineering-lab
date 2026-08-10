from __future__ import annotations

from collections.abc import Mapping, Sequence

from app.rag.eval_models import RetrievedDocument

class MockRetriever:
    """用于测试和离线评测的确定性检索器。"""

    def __init__(
        self,
        responses_by_query: Mapping[
            str,
            Sequence[RetrievedDocument],
        ],
    ) -> None:
        self._responses_by_query: dict[
            str,
            tuple[RetrievedDocument, ...],
        ] = {}

        self._calls: list[tuple[str, int]] = []

        for raw_query, documents in (
            responses_by_query.items()
        ):
            query = raw_query.strip()

            if not query:
                raise ValueError(
                    "Mock retrieval query must not be empty"
                )

            if query in self._responses_by_query:
                raise ValueError(
                    "Duplicate normalized mock query: "
                    f"{query}"
                )

            ordered_documents = sorted(
                documents,
                key=lambda document: document.rank,
            )

            self._responses_by_query[query] = tuple(
                document.model_copy(deep=True)
                for document in ordered_documents
            )

    @property
    def calls(self) -> tuple[tuple[str, int], ...]:
        """返回检索调用记录的只读副本。"""

        return tuple(self._calls)

    def retrieve(
        self,
        query: str,
        k: int,
    ) -> list[RetrievedDocument]:
        """按预设数据返回确定性的 Top-K 文档。"""

        cleaned_query = query.strip()

        if not cleaned_query:
            raise ValueError(
                "query must not be empty"
            )

        if k < 1:
            raise ValueError(
                "k must be greater than zero"
            )

        self._calls.append(
            (cleaned_query, k)
        )

        documents = self._responses_by_query.get(
            cleaned_query,
            (),
        )

        return [
            document.model_copy(deep=True)
            for document in documents[:k]
        ]