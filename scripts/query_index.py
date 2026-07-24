import argparse
from pathlib import Path

from app.rag.embeddings import (
    SentenceTransformerEmbedding,
)
from app.rag.vector_store import VectorStore

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Query the local vector index."
    )

    parser.add_argument("query")

    parser.add_argument(
        "--index-dir",
        type=Path,
        default=Path("data/indexes/default"),
    )

    parser.add_argument(
        "--model",
        default="BAAI/bge-small-zh-v1.5",
    )

    parser.add_argument(
        "--top-k",
        type=int,
        default=3,
    )

    return parser.parse_args()

def main() -> None:
    args = parse_args()

    embedding_model = (
        SentenceTransformerEmbedding(
            model_name=args.model
        )
    )

    vector_store = VectorStore.load(
        directory=args.index_dir,
        embedding_model=embedding_model,
    )

    results = vector_store.search(
        query=args.query,
        top_k=args.top_k,
    )

    print("===== Search Results =====")

    for position, result in enumerate(
        results,
        start=1,
    ):
        print()
        print(
            f"[{position}] "
            f"score={result.score:.4f}"
        )
        print(f"source={result.chunk.source}")
        print(
            f"chunk_id={result.chunk.chunk_id}"
        )
        print(result.chunk.content)

if __name__ == "__main__":
    main()