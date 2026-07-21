import json
from pathlib import Path

import pytest

from scripts.compare_models import (
    build_comparison_report,
    calculate_reduction,
    compare_models,
)

def make_result(
    model: str,
    average_latency_ms: float,
    average_total_tokens: float,
    total_tokens: int,
) -> dict:
    return {
        "generated_at": (
            "2026-07-21T12:00:00+08:00"
        ),
        "provider": "deepseek",
        "model": model,
        "prompt_name": "question_analysis",
        "prompt_version": "v1",
        "summary": {
            "total": 2,
            "success": 2,
            "failed": 0,
            "json_parse_success": 2,
            "schema_success": 2,
            "repair_used": 0,
            "repair_success": 0,
            "success_rate": 1.0,
            "json_parse_success_rate": 1.0,
            "schema_success_rate": 1.0,
            "repair_success_rate": 0.0,
            "average_latency_ms": (
                average_latency_ms
            ),
            "average_total_tokens": (
                average_total_tokens
            ),
            "total_tokens": total_tokens,
        },
        "results": [
            {
                "question_id": "q1",
                "status": "success",
                "parsed_answer": {
                    "topic": "测试",
                    "difficulty": "beginner",
                    "keywords": ["测试"],
                    "answer": "答案",
                },
            },
            {
                "question_id": "q2",
                "status": "success",
                "parsed_answer": {
                    "topic": "测试",
                    "difficulty": "advanced",
                    "keywords": ["测试"],
                    "answer": "答案",
                },
            },
        ],
    }

def test_build_comparison_report() -> None:
    chat = make_result(
        model="deepseek-chat",
        average_latency_ms=1584.64,
        average_total_tokens=362,
        total_tokens=3620,
    )

    reasoner = make_result(
        model="deepseek-reasoner",
        average_latency_ms=2155.91,
        average_total_tokens=452.1,
        total_tokens=4521,
    )

    report = build_comparison_report(
        first=chat,
        second=reasoner,
        first_source="chat.json",
        second_source="reasoner.json",
    )

    assert (
        "# DeepSeek 模型对比评测报告"
        in report
    )
    assert "deepseek-chat" in report
    assert "deepseek-reasoner" in report
    assert "100.00%" in report
    assert "1584.64" in report
    assert "2155.91" in report
    assert "更适合作为默认模型" in report
    assert "不能据此判断哪个模型推理能力更强" in report

def test_compare_models_creates_report(
    tmp_path: Path,
) -> None:
    chat_path = tmp_path / "chat.json"
    reasoner_path = tmp_path / "reasoner.json"
    output_path = (
        tmp_path
        / "reports"
        / "comparison.md"
    )

    chat_path.write_text(
        json.dumps(
            make_result(
                "deepseek-chat",
                1000,
                300,
                600,
            ),
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    reasoner_path.write_text(
        json.dumps(
            make_result(
                "deepseek-reasoner",
                2000,
                400,
                800,
            ),
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    result_path = compare_models(
        first_path=chat_path,
        second_path=reasoner_path,
        output_path=output_path,
    )

    assert result_path == output_path
    assert output_path.exists()

    report = output_path.read_text(
        encoding="utf-8",
    )

    assert "deepseek-chat" in report
    assert "deepseek-reasoner" in report

def test_same_model_is_rejected() -> None:
    first = make_result(
        "deepseek-chat",
        1000,
        300,
        600,
    )

    second = make_result(
        "deepseek-chat",
        2000,
        400,
        800,
    )

    with pytest.raises(
        ValueError,
        match="必须来自不同模型",
    ):
        build_comparison_report(
            first,
            second,
            "first.json",
            "second.json",
        )

def test_different_question_sets_are_rejected() -> None:
    first = make_result(
        "deepseek-chat",
        1000,
        300,
        600,
    )

    second = make_result(
        "deepseek-reasoner",
        2000,
        400,
        800,
    )

    second["results"][1]["question_id"] = "q3"

    with pytest.raises(
        ValueError,
        match="问题集合不一致",
    ):
        build_comparison_report(
            first,
            second,
            "first.json",
            "second.json",
        )

def test_calculate_reduction() -> None:
    reduction = calculate_reduction(
        baseline=200,
        candidate=150,
    )

    assert reduction == 0.25

def test_zero_baseline_reduction() -> None:
    assert calculate_reduction(0, 0) == 0