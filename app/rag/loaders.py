import hashlib
from pathlib import Path

from app.exceptions import InputFileError
from app.rag.schemas import Document

SUPPORTED_SUFFIXES = {".txt", ".md"}

def build_document_id(path: Path) -> str:
    normalized = str(path.resolve()).encode("utf-8")
    return hashlib.sha256(normalized).hexdigest()[:16]

def load_text_document(path: Path) -> Document:
    """Load one UTF-8 TXT or Markdown document."""

    if path.suffix.lower() not in SUPPORTED_SUFFIXES:
        raise InputFileError(
            f"Unsupported document type: {path.suffix}"
        )

    try:
        content = path.read_text(encoding="utf-8").strip()
    except OSError as exc:
        raise InputFileError(
            f"Unable to read document: {path}"
        ) from exc

    if not content:
        raise InputFileError(
            f"Document must not be empty: {path}"
        )

    return Document(
        document_id=build_document_id(path),
        source=str(path),
        content=content,
        metadata={
            "filename": path.name,
            "suffix": path.suffix.lower(),
        },
    )

def load_documents(directory: Path) -> list[Document]:
    """Load all supported documents in one directory."""

    if not directory.exists() or not directory.is_dir():
        raise InputFileError(
            f"Knowledge directory is invalid: {directory}"
        )

    paths = sorted(
        path
        for path in directory.rglob("*")
        if path.is_file()
        and path.suffix.lower() in SUPPORTED_SUFFIXES
    )

    if not paths:
        raise InputFileError(
            f"No supported documents found: {directory}"
        )

    return [load_text_document(path) for path in paths]