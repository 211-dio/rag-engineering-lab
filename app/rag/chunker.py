import hashlib
import re

from app.rag.schemas import Chunk, Document

def normalize_text(text: str) -> str:
    """Normalize line endings and excessive whitespace."""

    text = text.replace("\r\n", "\n")
    text = text.replace("\r", "\n")
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()

def split_document(
    document: Document,
    chunk_size: int = 500,
    overlap: int = 80,
) -> list[Chunk]:
    """
    Split a document into overlapping character windows.

    This is the first simple implementation. It will be
    upgraded to paragraph/token-aware splitting later.
    """

    if chunk_size <= 0:
        raise ValueError(
            "chunk_size must be greater than zero"
        )

    if overlap < 0:
        raise ValueError(
            "overlap must not be negative"
        )

    if overlap >= chunk_size:
        raise ValueError(
            "overlap must be smaller than chunk_size"
        )

    text = normalize_text(document.content)

    if not text:
        return []

    chunks: list[Chunk] = []
    start = 0
    position = 0

    while start < len(text):
        end = min(
            start + chunk_size,
            len(text),
        )

        content = text[start:end].strip()

        if content:
            raw_id = (
                f"{document.document_id}:"
                f"{position}:{content}"
            )

            chunk_id = hashlib.sha256(
                raw_id.encode("utf-8")
            ).hexdigest()[:20]

            chunks.append(
                Chunk(
                    chunk_id=chunk_id,
                    document_id=document.document_id,
                    source=document.source,
                    content=content,
                    position=position,
                    metadata=document.metadata.copy(),
                )
            )

            position += 1

        if end >= len(text):
            break

        start = end - overlap

    return chunks