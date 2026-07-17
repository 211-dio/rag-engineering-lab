import logging
import time
from datetime import datetime

from app.clients.mock_client import MockLLMClient
from app.config import get_settings
from app.exceptions import ClientError, PlaygroundError
from app.io_utils import load_questions, save_results
from app.logging_config import setup_logging
from app.schemas import (
    BatchSummary,
    GenerationResult,
    Question,
    RunStatus,
)

logger = logging.getLogger(__name__)

def process_question(
    question: Question,
    client: MockLLMClient,
    timeout: float,
) -> GenerationResult:
    """Process one question and always return a structured result."""

    start_time = time.perf_counter()

    logger.info(
        "Processing question_id=%s",
        question.id,
    )

    try:
        answer = client.generate(
            prompt=question.question,
            timeout=timeout,
        )

        latency_ms = (
            time.perf_counter() - start_time
        ) * 1000

        logger.info(
            "Question completed question_id=%s latency_ms=%.2f",
            question.id,
            latency_ms,
        )

        return GenerationResult(
            question_id=question.id,
            question=question.question,
            answer=answer,
            status=RunStatus.SUCCESS,
            model=client.model_name,
            latency_ms=latency_ms,
            error=None,
        )

    except ClientError as exc:
        latency_ms = (
            time.perf_counter() - start_time
        ) * 1000

        logger.warning(
            "Question failed question_id=%s error=%s",
            question.id,
            str(exc),
        )

        return GenerationResult(
            question_id=question.id,
            question=question.question,
            answer=None,
            status=RunStatus.FAILED,
            model=client.model_name,
            latency_ms=latency_ms,
            error=str(exc),
        )

def build_summary(
    results: list[GenerationResult],
    total_latency_ms: float,
) -> BatchSummary:
    """Build a validated batch summary."""

    success_count = sum(
        result.status == RunStatus.SUCCESS
        for result in results
    )

    failed_count = sum(
        result.status == RunStatus.FAILED
        for result in results
    )

    return BatchSummary(
        total=len(results),
        success=success_count,
        failed=failed_count,
        total_latency_ms=total_latency_ms,
    )

def run() -> None:
    """Run one batch generation task."""

    settings = get_settings()

    setup_logging(
        log_level=settings.log_level,
        log_dir=settings.log_dir,
    )

    logger.info(
        "Starting LLM playground environment=%s model=%s",
        settings.app_env,
        settings.model_name,
    )

    questions = load_questions(settings.input_file)

    logger.info(
        "Loaded questions count=%d input_file=%s",
        len(questions),
        settings.input_file,
    )

    client = MockLLMClient(
        model_name=settings.model_name,
    )

    batch_start_time = time.perf_counter()

    results = [
        process_question(
            question=question,
            client=client,
            timeout=settings.request_timeout,
        )
        for question in questions
    ]

    total_latency_ms = (
        time.perf_counter() - batch_start_time
    ) * 1000

    summary = build_summary(
        results=results,
        total_latency_ms=total_latency_ms,
    )

    timestamp = datetime.now().strftime(
        "%Y%m%d_%H%M%S"
    )
    output_file = (
        settings.output_dir
        / f"results_{timestamp}.json"
    )

    save_results(
        path=output_file,
        results=results,
    )

    logger.info(
        (
            "Batch completed total=%d success=%d "
            "failed=%d total_latency_ms=%.2f output=%s"
        ),
        summary.total,
        summary.success,
        summary.failed,
        summary.total_latency_ms,
        output_file,
    )

def main() -> int:
    """
    Application entry point.

    Returns:
        0 when the batch succeeds at the application level.
        1 when a fatal application error occurs.
    """

    try:
        run()
        return 0
    except PlaygroundError:
        logger.exception(
            "Playground execution failed"
        )
        return 1
    except Exception:
        logger.exception(
            "Unexpected application error"
        )
        return 1

if __name__ == "__main__":
    raise SystemExit(main())