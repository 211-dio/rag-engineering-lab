from pathlib import Path

from app.rag.chunker import split_document
from app.rag.loaders import load_documents

def main() -> None:
    documents = load_documents(
        Path("data/knowledge")
    )

    for document in documents:
        chunks = split_document(document)

        print(
            f"\nSource: {document.source}"
        )
        print(
            f"Document ID: {document.document_id}"
        )
        print(
            f"Chunk count: {len(chunks)}"
        )

        for chunk in chunks:
            preview = chunk.content[:80].replace(
                "\n",
                " ",
            )
            print(
                f"  [{chunk.position}] "
                f"{chunk.chunk_id} "
                f"{preview}"
            )

if __name__ == "__main__":
    main()