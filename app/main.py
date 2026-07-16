import json
import logging
from pathlib import Path
from typing import Any

from app.config import BASE_DIR, settings
from app.llm_client import LLMClientError, MockLLMClient

DATA_DIR = BASE_DIR / "data"
LOG_DIR = BASE_DIR / "logs"

QUESTIONS_FILE = DATA_DIR / "questions.json"
RESULTS_FILE = DATA_DIR / "results.json"
LOG_FILE = LOG_DIR / "app.log"

def setup_logging() -> None:
    LOG_DIR.mkdir(parents=True, exist_ok=True)

    log_level = getattr(
        logging,
        settings.log_level.upper(),
        logging.INFO,
    )

    logging.basicConfig(
        level=log_level,
        format=(
            "%(asctime)s | %(levelname)s | "
            "%(name)s | %(message)s"
        ),
        handlers=[
            logging.StreamHandler(),
            logging.FileHandler(LOG_FILE, encoding="utf-8"),
        ],
        force=True,
    )

def load_questions(file_path: Path) -> list[dict[str, Any]]:
    if not file_path.exists():
        raise FileNotFoundError(f"问题文件不存在：{file_path}")

    try:
        with file_path.open(
            "r",
            encoding="utf-8",
        ) as file:
            questions = json.load(file)
    except json.JSONDecodeError as exc:
        raise ValueError(
            f"问题文件不是合法JSON：{exc}"
        ) from exc

    if not isinstance(questions, list):
        raise ValueError("问题文件的根节点必须是JSON数组")

    return questions

def save_results(
    results: list[dict[str, Any]],
    file_path: Path,
) -> None:
    file_path.parent.mkdir(parents=True, exist_ok=True)

    with file_path.open(
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(
            results,
            file,
            ensure_ascii=False,
            indent=2,
        )

def process_questions() -> None:
    logger = logging.getLogger(__name__)

    client = MockLLMClient(model=settings.llm_model)
    questions = load_questions(QUESTIONS_FILE)

    results: list[dict[str, Any]] = []

    logger.info(
        "开始处理问题，数量=%s，模型=%s",
        len(questions),
        settings.llm_model,
    )

    for item in questions:
        question_id = item.get("id")
        question = str(item.get("question", "")).strip()

        if not question:
            logger.warning(
                "跳过空问题，id=%s",
                question_id,
            )
            continue

        messages = [
            {
                "role": "system",
                "content": "你是一名AI学习助手。",
            },
            {
                "role": "user",
                "content": question,
            },
        ]

        try:
            response = client.chat(messages)

            result = {
                "id": question_id,
                "question": question,
                "status": "success",
                "response": response.to_dict(),
            }

            logger.info(
                "问题处理成功，id=%s，耗时=%ss",
                question_id,
                response.elapsed_seconds,
            )

        except LLMClientError as exc:
            logger.exception(
                "模型调用失败，id=%s",
                question_id,
            )

            result = {
                "id": question_id,
                "question": question,
                "status": "failed",
                "error": str(exc),
            }

        results.append(result)

    save_results(results, RESULTS_FILE)

    logger.info(
        "处理完成，结果文件=%s",
        RESULTS_FILE,
    )

def main() -> None:
    setup_logging()

    logger = logging.getLogger(__name__)

    try:
        process_questions()
    except (FileNotFoundError, ValueError) as exc:
        logger.error("程序启动失败：%s", exc)
    except Exception:
        logger.exception("发生未预期异常")

if __name__ == "__main__":
    main()