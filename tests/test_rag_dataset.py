import json
from pathlib import Path

import pytest

from app.exceptions import (
    InputFileError,
    InputValidationError,
)
from app.rag.dataset import (
    load_eval_cases,
)

def write_json(
    path: Path,
    payload: object,
) -> None:
    path.write_text(
        json.dumps(
            payload,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

def make_case(
    case_id: str = "case-001",
) -> dict[str, object]:
    return {
        "case_id": case_id,
        "question": "什么是 RAG？",
        "case_type": "answerable",
        "expected_source_ids": [
            "doc-rag"
        ],
        "should_refuse": False,
    }

def test_load_eval_cases(tmp_path: Path) -> None:
    input_path = tmp_path / "cases.json"

    write_json(
        input_path,
        [
            make_case("case-001"),
            make_case("case-002"),
        ],
    )

    cases = load_eval_cases(input_path)

    assert len(cases) == 2
    assert cases[0].case_id == "case-001"
    assert cases[1].case_id == "case-002"
    assert cases[0].expected_source_ids == [
        "doc-rag"
    ]

def test_load_eval_cases_preserves_chinese(
    tmp_path: Path,
) -> None:
    input_path = tmp_path / "cases.json"

    payload = make_case()
    payload["question"] = "请解释检索增强生成的作用"
    write_json(input_path, [payload])

    cases = load_eval_cases(input_path)

    assert cases[0].question == (
        "请解释检索增强生成的作用"
    )

def test_missing_file_is_rejected(
    tmp_path: Path,
) -> None:
    with pytest.raises(InputFileError):
        load_eval_cases(
            tmp_path / "missing.json"
        )

def test_invalid_json_is_rejected(
    tmp_path: Path,
) -> None:
    input_path = tmp_path / "invalid.json"
    input_path.write_text(
        '{"case_id":',
        encoding="utf-8",
    )

    with pytest.raises(InputValidationError):
        load_eval_cases(input_path)

def test_root_must_be_a_list(
    tmp_path: Path,
) -> None:
    input_path = tmp_path / "cases.json"

    write_json(
        input_path,
        {"case_id": "case-001"},
    )

    with pytest.raises(
        InputValidationError,
        match="root must be a list",
    ):
        load_eval_cases(input_path)

def test_empty_case_list_is_rejected(
    tmp_path: Path,
) -> None:
    input_path = tmp_path / "cases.json"
    write_json(input_path, [])

    with pytest.raises(
        InputValidationError,
        match="must not be empty",
    ):
        load_eval_cases(input_path)

def test_invalid_case_is_rejected(
    tmp_path: Path,
) -> None:
    input_path = tmp_path / "cases.json"

    payload = make_case()
    payload["question"] = ""

    write_json(input_path, [payload])

    with pytest.raises(InputValidationError):
        load_eval_cases(input_path)

def test_duplicate_case_ids_are_rejected(
    tmp_path: Path,
) -> None:
    input_path = tmp_path / "cases.json"

    write_json(
        input_path,
        [
            make_case("duplicate"),
            make_case("duplicate"),
        ],
    )

    with pytest.raises(
        InputValidationError,
        match="IDs must be unique",
    ):
        load_eval_cases(input_path)