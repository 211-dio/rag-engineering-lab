from __future__ import annotations

import argparse
from pathlib import Path
from typing import Sequence

from app.exceptions import PlaygroundError
from app.rag.offline_eval import (
    run_offline_retrieval_evaluation,
)

DEFAULT_INPUT_PATH = Path(
    "data/rag_eval/retrieval_cases.json"
)

DEFAULT_OUTPUT_PATH = Path(
    "data/results/rag_retrieval_evaluation.json"
)

DEFAULT_K = 3

def parse_args(
    argv: Sequence[str] | None = None,
) -> argparse.Namespace:
    """解析离线 RAG 评测命令参数。"""

    parser = argparse.ArgumentParser(
        description=(
            "Run deterministic offline RAG "
            "retrieval evaluation."
        )
    )

    parser.add_argument(
        "--input",
        type=Path,
        default=DEFAULT_INPUT_PATH,
        help=(
            "RAG evaluation case JSON path "
            f"(default: {DEFAULT_INPUT_PATH})"
        ),
    )

    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_OUTPUT_PATH,
        help=(
            "Evaluation result JSON path "
            f"(default: {DEFAULT_OUTPUT_PATH})"
        ),
    )

    parser.add_argument(
        "-k",
        type=int,
        default=DEFAULT_K,
        help=(
            "Number of retrieved documents "
            f"(default: {DEFAULT_K})"
        ),
    )

    return parser.parse_args(argv)

def print_summary(
    total_cases: int,
    evaluated_cases: int,
    hit_count: int,
    hit_rate_at_k: float,
    mean_reciprocal_rank: float,
    retrieval_failed_cases: int,
    k: int,
    output_path: Path,
) -> None:
    """向控制台打印检索评测摘要。"""

    print()
    print("===== RAG Retrieval Evaluation =====")
    print(f"Total cases: {total_cases}")
    print(f"Evaluated cases: {evaluated_cases}")
    print(f"Hit count: {hit_count}")
    print(
        f"Hit Rate@{k}: "
        f"{hit_rate_at_k:.2%}"
    )
    print(
        "Mean Reciprocal Rank: "
        f"{mean_reciprocal_rank:.4f}"
    )
    print(
        "Retrieval failed cases: "
        f"{retrieval_failed_cases}"
    )
    print(f"Output: {output_path}")

def main(
    argv: Sequence[str] | None = None,
) -> int:
    """执行离线 RAG 检索评测命令。"""

    args = parse_args(argv)

    try:
        output = run_offline_retrieval_evaluation(
            input_path=args.input,
            output_path=args.output,
            k=args.k,
        )
    except (
        PlaygroundError,
        ValueError,
    ) as exc:
        print(
            "RAG retrieval evaluation failed: "
            f"{exc}"
        )
        print("Retrieval failed cases: 0")
        return 1

    summary = output.summary

    print_summary(
        total_cases=summary.total_cases,
        evaluated_cases=summary.evaluated_cases,
        hit_count=summary.hit_count,
        hit_rate_at_k=summary.hit_rate_at_k,
        mean_reciprocal_rank=(
            summary.mean_reciprocal_rank
        ),
        retrieval_failed_cases=(
            summary.retrieval_failed_cases
        ),
        k=summary.k,
        output_path=args.output,
    )

    return 0

if __name__ == "__main__":
    raise SystemExit(main())