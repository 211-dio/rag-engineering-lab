import json
from pathlib import Path

from scripts.run_rag_retrieval_eval import (
    main,
    parse_args,
)

def write_cases(path: Path) -> None:
    payload = [
        {
            "case_id": "rag-basic-001",
            "question": "什么是检索增强生成？",
            "case_type": "answerable",
            "expected_source_ids": [
                "doc-rag-intro"
            ],
            "should_refuse": False,
        }
    ]

    path.write_text(
        json.dumps(
            payload,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

def test_parse_args_uses_defaults() -> None:
    args = parse_args([])

    assert (
        str(args.input)
        == "data\\rag_eval\\retrieval_cases.json"
        or str(args.input)
        == "data/rag_eval/retrieval_cases.json"
    )

    assert args.k == 3

def test_cli_runs_evaluation(
    tmp_path: Path,
    capsys,
) -> None:
    input_path = tmp_path / "cases.json"
    output_path = tmp_path / "output.json"

    write_cases(input_path)

    exit_code = main(
        [
            "--input",
            str(input_path),
            "--output",
            str(output_path),
            "-k",
            "3",
        ]
    )

    captured = capsys.readouterr()

    assert exit_code == 0
    assert output_path.exists()

    assert (
        "RAG Retrieval Evaluation"
        in captured.out
    )

    assert "Total cases: 1" in captured.out
    assert "Hit Rate@3: 100.00%" in captured.out

def test_cli_returns_failure_for_missing_input(
    tmp_path: Path,
    capsys,
) -> None:
    output_path = tmp_path / "output.json"

    exit_code = main(
        [
            "--input",
            str(tmp_path / "missing.json"),
            "--output",
            str(output_path),
        ]
    )

    captured = capsys.readouterr()

    assert exit_code == 1
    assert (
        "RAG retrieval evaluation failed"
        in captured.out
    )
    assert not output_path.exists()

def test_cli_returns_failure_for_invalid_k(
    tmp_path: Path,
    capsys,
) -> None:
    input_path = tmp_path / "cases.json"
    output_path = tmp_path / "output.json"

    write_cases(input_path)

    exit_code = main(
        [
            "--input",
            str(input_path),
            "--output",
            str(output_path),
            "-k",
            "0",
        ]
    )

    captured = capsys.readouterr()

    assert exit_code == 1
    assert "greater than zero" in captured.out
    assert not output_path.exists()

    assert (
            "Retrieval failed cases: 0"
            in captured.out
    )