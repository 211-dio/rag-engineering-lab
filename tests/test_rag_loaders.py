from pathlib import Path

import pytest

from app.exceptions import InputFileError
from app.rag.loaders import (
    load_documents,
    load_text_document,
)

def test_load_text_document(tmp_path: Path) -> None:
    path = tmp_path / "guide.md"
    path.write_text(
        "# RAG\n\n检索增强生成。",
        encoding="utf-8",
    )

    document = load_text_document(path)

    assert document.content.startswith("# RAG")
    assert document.metadata["filename"] == "guide.md"
    assert document.document_id

def test_empty_document_is_rejected(
    tmp_path: Path,
) -> None:
    path = tmp_path / "empty.txt"
    path.write_text("   ", encoding="utf-8")

    with pytest.raises(InputFileError):
        load_text_document(path)

def test_unsupported_document_is_rejected(
    tmp_path: Path,
) -> None:
    path = tmp_path / "data.csv"
    path.write_text("a,b", encoding="utf-8")

    with pytest.raises(InputFileError):
        load_text_document(path)

def test_load_documents_is_deterministic(
    tmp_path: Path,
) -> None:
    (tmp_path / "b.txt").write_text(
        "B",
        encoding="utf-8",
    )
    (tmp_path / "a.md").write_text(
        "A",
        encoding="utf-8",
    )

    documents = load_documents(tmp_path)

    assert [
        document.metadata["filename"]
        for document in documents
    ] == ["a.md", "b.txt"]