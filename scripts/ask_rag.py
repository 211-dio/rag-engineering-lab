import argparse
from pathlib import Path

from app.clients.factory import (
    create_llm_client,
)
from app.config import get_settings
from app.rag.embeddings import (
    SentenceTransformerEmbedding,
)
from app.rag.qa import answer_question
from app.rag.retriever import Retriever
from app.rag.vector_store import VectorStore

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Answer a question using the local "
            "RAG knowledge base."
        )
    )

    parser.add_argument(
        "question",
        help="Question to answer",
    )

    parser.add_argument(
        "--index-dir",
        type=Path,
        default=Path(
            "data/indexes/default"
        ),
    )

    parser.add_argument(
        "--embedding-model",
        default=(
            "BAAI/bge-small-zh-v1.5"
        ),
    )

    parser.add_argument(
        "--top-k",
        type=int,
        default=2,
    )

    parser.add_argument(
        "--min-score",
        type=float,
        default=0.45,
    )

    parser.add_argument(
        "--local-files-only",
        action="store_true",
    )

    return parser.parse_args()

def create_retriever(
    local_files_only: bool = False,
    index_dir: Path = Path(
        "data/indexes/default"
    ),
    embedding_model_name: str = (
        "BAAI/bge-small-zh-v1.5"
    ),
    top_k: int = 2,
    min_score: float = 0.45,
) -> Retriever:
    embedding_model = (
        SentenceTransformerEmbedding(
            model_name=embedding_model_name,
            local_files_only=local_files_only,
        )
    )

    vector_store = VectorStore.load(
        directory=index_dir,
        embedding_model=embedding_model,
    )

    return Retriever(
        vector_store=vector_store,
        default_top_k=top_k,
        default_min_score=min_score,
    )

def main() -> None:
    args = parse_args()
    settings = get_settings()

    retriever = create_retriever(
        local_files_only=args.local_files_only,
        index_dir=args.index_dir,
        embedding_model_name=args.embedding_model,
        top_k=args.top_k,
        min_score=args.min_score,
    )

    client = create_llm_client(settings)

    result = answer_question(
        question=args.question,
        retriever=retriever,
        client=client,
        settings=settings,
        top_k=args.top_k,
        min_score=args.min_score,
    )

    # 保留原来的打印代码

    print()
    print("===== RAG Answer =====")
    print(result.answer)

    if result.reason:
        print()
        print(f"Reason: {result.reason}")

    if result.sources:
        print()
        print("===== Sources =====")

        for source in result.sources:
            print(
                f"[{source.citation_id}] "
                f"{source.source}"
            )
            print(
                f"    score={source.score:.4f} "
                f"rank={source.rank} "
                f"chunk_id={source.chunk_id}"
            )

    print()
    print(f"Refused: {result.refused}")
    print(f"Model: {result.model}")
    print(
        "Network attempts: "
        f"{result.network_attempts}"
    )

if __name__ == "__main__":
    main()