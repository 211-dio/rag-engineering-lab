import argparse
from pathlib import Path

from app.rag.chunker import split_document
from app.rag.embeddings import (
    SentenceTransformerEmbedding,
)
from app.rag.loaders import load_documents
from app.rag.schemas import Chunk
from app.rag.vector_store import VectorStore

def build_index(
    knowledge_dir: Path,
    output_dir: Path,
    model_name: str,
    chunk_size: int,
    overlap: int,
) -> None:
    documents = load_documents(
        knowledge_dir
    )

    chunks: list[Chunk] = []

    for document in documents:
        chunks.extend(
            split_document(
                document=document,
                chunk_size=chunk_size,
                overlap=overlap,
            )
        )

    embedding_model = (
        SentenceTransformerEmbedding(
            model_name=model_name
        )
    )

    vector_store = VectorStore(
        embedding_model=embedding_model
    )

    vector_store.build(chunks)
    vector_store.save(output_dir)

    print("===== Index Build Summary =====")
    print(f"Documents: {len(documents)}")
    print(f"Chunks: {len(chunks)}")
    print(f"Embedding model: {model_name}")
    print(
        "Embedding dimension: "
        f"{vector_store.embeddings.shape[1]}"
    )
    print(f"Output: {output_dir}")

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Build a local RAG vector index."
        )
    )

    parser.add_argument(
        "--knowledge-dir",
        type=Path,
        default=Path("data/knowledge"),
    )

    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("data/indexes/default"),
    )

    parser.add_argument(
        "--model",
        default="BAAI/bge-small-zh-v1.5",
    )

    parser.add_argument(
        "--chunk-size",
        type=int,
        default=500,
    )

    parser.add_argument(
        "--overlap",
        type=int,
        default=80,
    )

    return parser.parse_args()

def main() -> None:
    args = parse_args()

    build_index(
        knowledge_dir=args.knowledge_dir,
        output_dir=args.output_dir,
        model_name=args.model,
        chunk_size=args.chunk_size,
        overlap=args.overlap,
    )

if __name__ == "__main__":
    main()