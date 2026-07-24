import json
from pathlib import Path
from typing import Any

import numpy as np

from app.rag.embeddings import EmbeddingModel
from app.rag.schemas import Chunk

INDEX_VERSION = 1

class SearchResult:
    """One vector search result."""

    def __init__(
        self,
        chunk: Chunk,
        score: float,
    ) -> None:
        self.chunk = chunk
        self.score = score

class VectorStore:
    """Small persistent NumPy vector store."""

    def __init__(
        self,
        embedding_model: EmbeddingModel,
        chunks: list[Chunk] | None = None,
        embeddings: np.ndarray | None = None,
    ) -> None:
        self.embedding_model = embedding_model
        self.chunks = chunks or []

        if embeddings is None:
            self.embeddings = np.empty(
                (0, 0),
                dtype=np.float32,
            )
        else:
            self.embeddings = np.asarray(
                embeddings,
                dtype=np.float32,
            )

        self._validate_state()

    def _validate_state(self) -> None:
        if self.embeddings.ndim != 2:
            raise ValueError(
                "embeddings must be a 2D array"
            )

        if len(self.chunks) != len(self.embeddings):
            raise ValueError(
                "chunk and embedding counts differ"
            )

    def build(
        self,
        chunks: list[Chunk],
    ) -> None:
        """Create an index from document chunks."""

        if not chunks:
            raise ValueError(
                "chunks must not be empty"
            )

        texts = [
            chunk.content
            for chunk in chunks
        ]

        embeddings = (
            self.embedding_model.embed_documents(
                texts
            )
        )

        if embeddings.ndim != 2:
            raise ValueError(
                "embedding model must return a 2D array"
            )

        if len(embeddings) != len(chunks):
            raise ValueError(
                "embedding count does not match chunks"
            )

        self.chunks = list(chunks)
        self.embeddings = np.asarray(
            embeddings,
            dtype=np.float32,
        )

        self._validate_state()

    def search(
        self,
        query: str,
        top_k: int = 5,
    ) -> list[SearchResult]:
        """Search chunks by cosine similarity."""

        if not query.strip():
            raise ValueError(
                "query must not be empty"
            )

        if top_k <= 0:
            raise ValueError(
                "top_k must be greater than zero"
            )

        if not self.chunks:
            return []

        query_vector = np.asarray(
            self.embedding_model.embed_query(query),
            dtype=np.float32,
        )

        if query_vector.ndim != 1:
            raise ValueError(
                "query embedding must be one-dimensional"
            )

        if query_vector.shape[0] != self.embeddings.shape[1]:
            raise ValueError(
                "query embedding dimension does not "
                "match the index"
            )

        query_norm = np.linalg.norm(query_vector)
        document_norms = np.linalg.norm(
            self.embeddings,
            axis=1,
        )

        denominators = document_norms * query_norm

        scores = np.divide(
            self.embeddings @ query_vector,
            denominators,
            out=np.zeros(
                len(self.embeddings),
                dtype=np.float32,
            ),
            where=denominators != 0,
        )

        result_count = min(
            top_k,
            len(self.chunks),
        )

        indices = np.argsort(-scores)[
            :result_count
        ]

        return [
            SearchResult(
                chunk=self.chunks[int(index)],
                score=float(scores[int(index)]),
            )
            for index in indices
        ]

    def save(
        self,
        directory: Path,
    ) -> None:
        """Persist index data to one directory."""

        if not self.chunks:
            raise ValueError(
                "cannot save an empty vector store"
            )

        directory.mkdir(
            parents=True,
            exist_ok=True,
        )

        chunks_payload = [
            chunk.model_dump()
            for chunk in self.chunks
        ]

        manifest: dict[str, Any] = {
            "version": INDEX_VERSION,
            "embedding_model": (
                self.embedding_model.model_name
            ),
            "chunk_count": len(self.chunks),
            "dimension": int(
                self.embeddings.shape[1]
            ),
        }

        (directory / "chunks.json").write_text(
            json.dumps(
                chunks_payload,
                ensure_ascii=False,
                indent=2,
            ),
            encoding="utf-8",
        )

        (directory / "manifest.json").write_text(
            json.dumps(
                manifest,
                ensure_ascii=False,
                indent=2,
            ),
            encoding="utf-8",
        )

        np.save(
            directory / "embeddings.npy",
            self.embeddings,
            allow_pickle=False,
        )

    @classmethod
    def load(
        cls,
        directory: Path,
        embedding_model: EmbeddingModel,
    ) -> "VectorStore":
        """Load and validate a persisted index."""

        manifest_path = directory / "manifest.json"
        chunks_path = directory / "chunks.json"
        embeddings_path = directory / "embeddings.npy"

        required_paths = [
            manifest_path,
            chunks_path,
            embeddings_path,
        ]

        if any(
            not path.exists()
            for path in required_paths
        ):
            raise FileNotFoundError(
                f"Vector index is incomplete: {directory}"
            )

        manifest = json.loads(
            manifest_path.read_text(
                encoding="utf-8"
            )
        )

        if manifest.get("version") != INDEX_VERSION:
            raise ValueError(
                "unsupported vector index version"
            )

        if (
            manifest.get("embedding_model")
            != embedding_model.model_name
        ):
            raise ValueError(
                "embedding model does not match index"
            )

        chunks_payload = json.loads(
            chunks_path.read_text(
                encoding="utf-8"
            )
        )

        chunks = [
            Chunk.model_validate(item)
            for item in chunks_payload
        ]

        embeddings = np.load(
            embeddings_path,
            allow_pickle=False,
        ).astype(np.float32)

        if len(chunks) != manifest.get("chunk_count"):
            raise ValueError(
                "stored chunk count is invalid"
            )

        if (
            embeddings.ndim != 2
            or embeddings.shape[1]
            != manifest.get("dimension")
        ):
            raise ValueError(
                "stored embedding dimension is invalid"
            )

        return cls(
            embedding_model=embedding_model,
            chunks=chunks,
            embeddings=embeddings,
        )