import pytest

from app.rag.chunker import (
    normalize_text,
    split_document,
)
from app.rag.schemas import Document

def make_document(content: str) -> Document:
    return Document(
        document_id="doc-1",
        source="test.md",
        content=content,
    )

def test_normalize_text() -> None:
    text = "A\r\n\r\n\r\nB   C"

    assert normalize_text(text) == "A\n\nB C"

def test_short_document_produces_one_chunk() -> None:
    chunks = split_document(
        make_document("什么是 RAG？"),
        chunk_size=100,
        overlap=20,
    )

    assert len(chunks) == 1
    assert chunks[0].position == 0

def test_long_document_produces_overlapping_chunks() -> None:
    chunks = split_document(
        make_document("A" * 250),
        chunk_size=100,
        overlap=20,
    )

    assert len(chunks) == 3
    assert chunks[0].content[-20:] == (
        chunks[1].content[:20]
    )

def test_invalid_chunk_size_is_rejected() -> None:
    with pytest.raises(ValueError):
        split_document(
            make_document("test"),
            chunk_size=0,
            overlap=0,
        )

def test_invalid_overlap_is_rejected() -> None:
    with pytest.raises(ValueError):
        split_document(
            make_document("test"),
            chunk_size=100,
            overlap=100,
        )