import argparse
import json
from datetime import datetime
from pathlib import Path

from app.clients.factory import create_llm_client
from app.config import get_settings
from app.rag.qa_evaluation import (
    RagQaCase,
    build_summary,
    evaluate_case,
)
from scripts.ask_rag import create_retriever

def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--cases",
        type=Path,
        default=Path(
            "data/evaluation/rag_qa_cases.json"
        ),
    )
    parser.add_argument("--top-k", type=int, default=2)
    parser.add_argument(
        "--min-score",
        type=float,
    default=0.40,
    help="Minimum retrieval similarity score",
    )
    parser.add_argument(
        "--local-files-only",
        action="store_true",
    )
    args = parser.parse_args()

    settings = get_settings()
    client = create_llm_client(settings)
    retriever = create_retriever(
        local_files_only=args.local_files_only
    )

    payload = json.loads(
        args.cases.read_text(encoding="utf-8")
    )
    cases = [
        RagQaCase.model_validate(item)
        for item in payload
    ]

    results = []
    for case in cases:
        print(f"Evaluating {case.id}...")
        results.append(
            evaluate_case(
                case=case,
                retriever=retriever,
                client=client,
                settings=settings,
                top_k=args.top_k,
                min_score=args.min_score,
            )
        )

    summary = build_summary(results)
    output = {
        "generated_at": (
            datetime.now().astimezone().isoformat()
        ),
        "top_k": args.top_k,
        "min_score": args.min_score,
        "summary": summary.model_dump(),
        "results": [
            result.model_dump()
            for result in results
        ],
    }

    output_path = Path(
        "data/evaluation/generated"
    ) / (
        "rag_qa_results_"
        + datetime.now().strftime("%Y%m%d_%H%M%S")
        + ".json"
    )
    output_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )
    output_path.write_text(
        json.dumps(
            output,
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )

    print(summary.model_dump_json(indent=2))
    print(f"Output: {output_path}")

if __name__ == "__main__":
    main()