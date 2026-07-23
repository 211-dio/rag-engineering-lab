import hashlib
from pathlib import Path

from app.exceptions import InputFileError
from app.rag.schemas import Document

SUPPORTED_SUFFIXES = {".txt", ".md"}

def build_document_id(path: Path) -> str:
    """Build a stable ID from the absolute file path."""

    normalized = str(path.resolve()).encode("utf-8")
    return hashlib.sha256(normalized).hexdigest()[:16]

def load_text_document(path: Path) -> Document:
    """Load one UTF-8 TXT or Markdown document."""

    if path.suffix.lower() not in SUPPORTED_SUFFIXES:
        raise InputFileError(
            f"Unsupported document type: {path.suffix}"
        )

    try:
        content = path.read_text(
            encoding="utf-8"
        ).strip()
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
    """Load all supported documents recursively."""

    if not directory.exists():
        raise InputFileError(
            f"Knowledge directory does not exist: {directory}"
        )

    if not directory.is_dir():
        raise InputFileError(
            f"Knowledge path is not a directory: {directory}"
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

    return [
        load_text_document(path)
        for path in paths
    ]