from typing import Protocol

import numpy as np

class EmbeddingModel(Protocol):
    """Common interface for embedding models."""

    @property
    def model_name(self) -> str:
        ...

    def embed_documents(
        self,
        texts: list[str],
    ) -> np.ndarray:
        ...

    def embed_query(
        self,
        text: str,
    ) -> np.ndarray:
        ...

class SentenceTransformerEmbedding:
    """Local sentence-transformers embedding model."""

    def __init__(
        self,
        model_name: str = "BAAI/bge-small-zh-v1.5",
        batch_size: int = 32,
        device: str | None = None,
        local_files_only: bool = False,
    ) -> None:
        if not model_name.strip():
            raise ValueError(
                "model_name must not be empty"
            )

        if batch_size <= 0:
            raise ValueError(
                "batch_size must be greater than zero"
            )

        from sentence_transformers import (
            SentenceTransformer,
        )

        self._model_name = model_name
        self._batch_size = batch_size
        self._model = SentenceTransformer(
            model_name,
            device=device,
            local_files_only=local_files_only,
        )

    @property
    def model_name(self) -> str:
        return self._model_name

    def embed_documents(
        self,
        texts: list[str],
    ) -> np.ndarray:
        if not texts:
            raise ValueError(
                "texts must not be empty"
            )

        if any(not text.strip() for text in texts):
            raise ValueError(
                "texts must not contain empty items"
            )

        embeddings = self._model.encode(
            texts,
            batch_size=self._batch_size,
            convert_to_numpy=True,
            normalize_embeddings=True,
            show_progress_bar=False,
        )

        return np.asarray(
            embeddings,
            dtype=np.float32,
        )

    def embed_query(
        self,
        text: str,
    ) -> np.ndarray:
        if not text.strip():
            raise ValueError(
                "query text must not be empty"
            )

        return self.embed_documents([text])[0]