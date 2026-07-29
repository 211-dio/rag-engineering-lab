from dataclasses import dataclass
from pathlib import Path

from app.rag.schemas import Chunk
from app.rag.vector_store import VectorStore

@dataclass(frozen=True)
class RetrievalResult:
    """One normalized retrieval result."""

    chunk: Chunk
    score: float
    rank: int

class Retriever:
    """
    Retrieve relevant chunks from a vector store.

    Supports:
    - cosine similarity threshold
    - metadata filtering
    - source deduplication
    - Top-K limiting
    """

    def __init__(
        self,
        vector_store: VectorStore,
        default_top_k: int = 3,
        default_min_score: float = 0.0,
        deduplicate_sources: bool = False,
    ) -> None:
        if default_top_k <= 0:
            raise ValueError(
                "default_top_k must be greater than zero"
            )

        if not -1 <= default_min_score <= 1:
            raise ValueError(
                "default_min_score must be between "
                "-1 and 1"
            )

        self._vector_store = vector_store
        self._default_top_k = default_top_k
        self._default_min_score = (
            default_min_score
        )
        self._deduplicate_sources = (
            deduplicate_sources
        )

    def retrieve(
        self,
        query: str,
        top_k: int | None = None,
        min_score: float | None = None,
        metadata_filter: (
            dict[str, str] | None
        ) = None,
        deduplicate_sources: (
            bool | None
        ) = None,
    ) -> list[RetrievalResult]:
        """Retrieve filtered and ranked chunks."""

        if not query.strip():
            raise ValueError(
                "query must not be empty"
            )

        effective_top_k = (
            self._default_top_k
            if top_k is None
            else top_k
        )

        effective_min_score = (
            self._default_min_score
            if min_score is None
            else min_score
        )

        effective_deduplication = (
            self._deduplicate_sources
            if deduplicate_sources is None
            else deduplicate_sources
        )

        if effective_top_k <= 0:
            raise ValueError(
                "top_k must be greater than zero"
            )

        if not -1 <= effective_min_score <= 1:
            raise ValueError(
                "min_score must be between -1 and 1"
            )

        normalized_filter = (
            self._normalize_metadata_filter(
                metadata_filter
            )
        )

        # 当前是小规模 NumPy 索引，因此先召回全部结果，
        # 再执行元数据过滤和来源去重。
        # 后续切换 Milvus/pgvector 时，应把过滤下推。
        raw_results = self._vector_store.search(
            query=query,
            top_k=len(
                self._vector_store.chunks
            ),
        )

        selected: list[
            tuple[Chunk, float]
        ] = []

        seen_sources: set[str] = set()

        for result in raw_results:
            chunk = result.chunk
            score = result.score

            if score < effective_min_score:
                continue

            if not self._matches_metadata(
                chunk=chunk,
                metadata_filter=normalized_filter,
            ):
                continue

            if effective_deduplication:
                source_key = (
                    self._normalize_source(
                        chunk.source
                    )
                )

                if source_key in seen_sources:
                    continue

                seen_sources.add(source_key)

            selected.append(
                (
                    chunk,
                    score,
                )
            )

            if len(selected) >= effective_top_k:
                break

        return [
            RetrievalResult(
                chunk=chunk,
                score=score,
                rank=index,
            )
            for index, (
                chunk,
                score,
            ) in enumerate(
                selected,
                start=1,
            )
        ]

    @staticmethod
    def _normalize_metadata_filter(
        metadata_filter: (
            dict[str, str] | None
        ),
    ) -> dict[str, str]:
        if metadata_filter is None:
            return {}

        normalized: dict[str, str] = {}

        for key, value in metadata_filter.items():
            cleaned_key = key.strip()
            cleaned_value = value.strip()

            if not cleaned_key:
                raise ValueError(
                    "metadata filter key must not "
                    "be empty"
                )

            if not cleaned_value:
                raise ValueError(
                    "metadata filter value must not "
                    "be empty"
                )

            normalized[cleaned_key] = cleaned_value

        return normalized

    @staticmethod
    def _matches_metadata(
        chunk: Chunk,
        metadata_filter: dict[str, str],
    ) -> bool:
        for key, expected_value in (
            metadata_filter.items()
        ):
            actual_value = chunk.metadata.get(key)

            if actual_value != expected_value:
                return False

        return True

    @staticmethod
    def _normalize_source(source: str) -> str:
        """Normalize a source path for deduplication."""

        return str(Path(source)).replace(
            "\\",
            "/",
        ).lower()