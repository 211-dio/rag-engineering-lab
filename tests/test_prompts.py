import pytest

from app.exceptions import PromptBuildError
from app.prompts.question_analysis import (
    PROMPT_NAME,
    PROMPT_VERSION,
    build_analysis_prompt,
    build_repair_prompt,
)

def test_prompt_metadata() -> None:
    assert PROMPT_NAME == "question_analysis"
    assert PROMPT_VERSION == "v1"

def test_analysis_prompt_contains_question() -> None:
    prompt = build_analysis_prompt(
        "什么是RAG？"
    )

    assert "什么是RAG？" in prompt
    assert "difficulty" in prompt
    assert "keywords" in prompt

def test_empty_question_is_rejected() -> None:
    with pytest.raises(PromptBuildError):
        build_analysis_prompt("   ")

def test_repair_prompt_contains_error() -> None:
    prompt = build_repair_prompt(
        original_question="什么是RAG？",
        invalid_output="not json",
        validation_error="invalid JSON",
    )

    assert "什么是RAG？" in prompt
    assert "not json" in prompt
    assert "invalid JSON" in prompt