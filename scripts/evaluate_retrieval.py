import argparse
import json
from pathlib import Path
from typing import Any

from pydantic import ValidationError

from app.rag.embeddings import (
    SentenceTransformerEmbedding,
)
from app.rag.evaluation import (
    RetrievalEvaluationCase,
    evaluate_retrieval,
)
from app.rag.retriever import Retriever
from app.rag.vector_store import VectorStore

def load_evaluation_cases(
    path: Path,
) -> list[RetrievalEvaluationCase]:
    """Load retrieval evaluation cases."""

    try:
        text = path.read_text(
            encoding="utf-8"
        )
    except OSError as exc:
        raise RuntimeError(
            f"Unable to read evaluation file: {path}"
        ) from exc

    try:
        payload: Any = json.loads(text)
    except json.JSONDecodeError as exc:
        raise ValueError(
            "Evaluation file is not valid JSON: "
            f"{exc}"
        ) from exc

    if not isinstance(payload, list):
        raise ValueError(
            "Evaluation JSON root must be a list"
        )

    try:
        cases = [
            RetrievalEvaluationCase.model_validate(
                item
            )
            for item in payload
        ]
    except ValidationError as exc:
        raise ValueError(
            "Evaluation case validation failed: "
            f"{exc}"
        ) from exc

    if not cases:
        raise ValueError(
            "Evaluation cases must not be empty"
        )

    return cases

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Evaluate the local RAG retriever."
        )
    )

    parser.add_argument(
        "--index-dir",
        type=Path,
        default=Path(
            "data/indexes/default"
        ),
    )

    parser.add_argument(
        "--evaluation-file",
        type=Path,
        default=Path(
            "data/evaluation/"
            "retrieval_questions.json"
        ),
    )

    parser.add_argument(
        "--model",
        default=(
            "BAAI/bge-small-zh-v1.5"
        ),
    )

    parser.add_argument(
        "--top-k",
        type=int,
        default=3,
    )

    parser.add_argument(
        "--min-score",
        type=float,
        default=0.45,
    )

    parser.add_argument(
        "--local-files-only",
        action="store_true",
        help=(
            "Load the embedding model only from "
            "the local Hugging Face cache."
        ),
    )

    parser.add_argument(
        "--output",
        type=Path,
        default=Path(
            "data/evaluation/generated/"
            "retrieval_results.json"
        ),
    )

    return parser.parse_args()

def main() -> None:
    args = parse_args()

    embedding_model = (
        SentenceTransformerEmbedding(
            model_name=args.model,
            local_files_only=(
                args.local_files_only
            ),
        )
    )

    vector_store = VectorStore.load(
        directory=args.index_dir,
        embedding_model=embedding_model,
    )

    retriever = Retriever(
        vector_store=vector_store,
        default_top_k=args.top_k,
        default_min_score=args.min_score,
    )

    cases = load_evaluation_cases(
        args.evaluation_file
    )

    output = evaluate_retrieval(
        retriever=retriever,
        cases=cases,
        top_k=args.top_k,
        min_score=args.min_score,
    )

    args.output.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    args.output.write_text(
        output.model_dump_json(
            indent=2,
        ),
        encoding="utf-8",
    )

    summary = output.summary

    print(
        "===== Retrieval Evaluation ====="
    )
    print(f"Total: {summary.total}")
    print(
        "Answerable: "
        f"{summary.answerable_total}"
    )
    print(
        "Answerable hits: "
        f"{summary.answerable_hits}"
    )
    print(
        f"Hit@{args.top_k}: "
        f"{summary.hit_at_k:.2%}"
    )
    print(f"MRR: {summary.mrr:.4f}")
    print(
        "Unanswerable: "
        f"{summary.unanswerable_total}"
    )
    print(
        "Correctly rejected: "
        f"{summary.correctly_rejected}"
    )
    print(
        "Rejection accuracy: "
        f"{summary.rejection_accuracy:.2%}"
    )
    print(
        "Overall accuracy: "
        f"{summary.overall_accuracy:.2%}"
    )

    print()
    print("===== Case Details =====")

    for result in output.results:
        status = (
            "PASS"
            if result.passed
            else "FAIL"
        )

        print()
        print(
            f"[{status}] "
            f"{result.case_id}"
        )
        print(f"Query: {result.query}")
        print(
            "Expected: "
            f"{result.expected_sources}"
        )
        print(
            "Retrieved: "
            f"{result.retrieved_sources}"
        )
        print(
            "First relevant rank: "
            f"{result.first_relevant_rank}"
        )

    print()
    print(f"Output: {args.output}")

if __name__ == "__main__":
    main()