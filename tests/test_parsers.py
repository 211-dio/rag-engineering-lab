import pytest

from app.exceptions import (
    EmptyModelOutputError,
    JsonParseError,
    SchemaValidationError,
)
from app.parsers.question_analysis import (
    parse_question_analysis,
    strip_json_fence,
)
from app.schemas import Difficulty

VALID_JSON = """
{
  "topic": "RAG",
  "difficulty": "beginner",
  "keywords": ["检索", "生成"],
  "answer": "RAG是检索增强生成。"
}
""".strip()

def test_strip_json_fence() -> None:
    fenced = f"```json\n{VALID_JSON}\n```"

    assert strip_json_fence(fenced) == VALID_JSON

def test_parse_valid_json() -> None:
    result = parse_question_analysis(
        VALID_JSON
    )

    assert result.topic == "RAG"
    assert (
        result.difficulty
        == Difficulty.BEGINNER
    )

def test_parse_fenced_json() -> None:
    result = parse_question_analysis(
        f"```json\n{VALID_JSON}\n```"
    )

    assert result.answer

def test_empty_output_is_rejected() -> None:
    with pytest.raises(
        EmptyModelOutputError
    ):
        parse_question_analysis("   ")

def test_invalid_json_is_rejected() -> None:
    with pytest.raises(JsonParseError):
        parse_question_analysis(
            '{"topic": "RAG"'
        )

def test_json_array_is_rejected() -> None:
    with pytest.raises(JsonParseError):
        parse_question_analysis("[]")

def test_missing_field_is_rejected() -> None:
    content = """
    {
      "topic": "RAG",
      "difficulty": "beginner",
      "keywords": ["检索"]
    }
    """

    with pytest.raises(
        SchemaValidationError
    ):
        parse_question_analysis(content)

def test_invalid_difficulty_is_rejected() -> None:
    content = """
    {
      "topic": "RAG",
      "difficulty": "easy",
      "keywords": ["检索"],
      "answer": "测试"
    }
    """

    with pytest.raises(
        SchemaValidationError
    ):
        parse_question_analysis(content)

def test_empty_keywords_are_rejected() -> None:
    content = """
    {
      "topic": "RAG",
      "difficulty": "beginner",
      "keywords": [],
      "answer": "测试"
    }
    """

    with pytest.raises(
        SchemaValidationError
    ):
        parse_question_analysis(content)