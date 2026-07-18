import logging
import time
from datetime import datetime

from app.clients.base import (
    LLMClient,
    LLMResponse,
)
from app.clients.factory import (
    create_llm_client,
)
from app.config import Settings, get_settings
from app.exceptions import (
    ClientError,
    PlaygroundError,
    RetryExhaustedError,
)
from app.io_utils import (
    load_questions,
    save_results,
)
from app.logging_config import setup_logging
from app.retry import call_with_retry
from app.schemas import (
    BatchSummary,
    GenerationResult,
    Question,
    RunStatus,
    TokenUsage,
)

logger = logging.getLogger(__name__)

def convert_usage(
    response: LLMResponse,
) -> TokenUsage:
    """Convert client usage to result usage."""

    return TokenUsage(
        prompt_tokens=(
            response.usage.prompt_tokens
        ),
        completion_tokens=(
            response.usage.completion_tokens
        ),
        total_tokens=(
            response.usage.total_tokens
        ),
    )

def process_question(
    question: Question,
    client: LLMClient,
    settings: Settings,
) -> GenerationResult:
    """Process one question with retry support."""

    start_time = time.perf_counter()

    logger.info(
        "Processing question_id=%s model=%s",
        question.id,
        client.model_name,
    )

    try:
        response, attempts = call_with_retry(
            operation=lambda: client.generate(
                prompt=question.question,
                timeout=settings.request_timeout,
            ),
            max_retries=settings.max_retries,
            base_delay=(
                settings.retry_base_delay
            ),
            max_delay=(
                settings.retry_max_delay
            ),
        )

        latency_ms = (
            time.perf_counter() - start_time
        ) * 1000

        logger.info(
            (
                "Question completed "
                "question_id=%s attempts=%d "
                "latency_ms=%.2f "
                "prompt_tokens=%d "
                "completion_tokens=%d "
                "total_tokens=%d"
            ),
            question.id,
            attempts,
            latency_ms,
            response.usage.prompt_tokens,
            response.usage.completion_tokens,
            response.usage.total_tokens,
        )

        return GenerationResult(
            question_id=question.id,
            question=question.question,
            answer=response.content,
            status=RunStatus.SUCCESS,
            model=response.model,
            latency_ms=latency_ms,
            attempts=attempts,
            usage=convert_usage(response),
            finish_reason=(
                response.finish_reason
            ),
            error=None,
        )

    except RetryExhaustedError as exc:
        latency_ms = (
            time.perf_counter() - start_time
        ) * 1000

        logger.warning(
            (
                "Question failed "
                "question_id=%s attempts=%d "
                "latency_ms=%.2f error=%s"
            ),
            question.id,
            exc.attempts,
            latency_ms,
            str(exc),
        )

        return GenerationResult(
            question_id=question.id,
            question=question.question,
            answer=None,
            status=RunStatus.FAILED,
            model=client.model_name,
            latency_ms=latency_ms,
            attempts=exc.attempts,
            usage=TokenUsage(),
            finish_reason=None,
            error=str(exc),
        )

    except ClientError as exc:
        latency_ms = (
            time.perf_counter() - start_time
        ) * 1000

        logger.warning(
            (
                "Question failed "
                "question_id=%s attempts=1 "
                "latency_ms=%.2f error=%s"
            ),
            question.id,
            latency_ms,
            str(exc),
        )

        return GenerationResult(
            question_id=question.id,
            question=question.question,
            answer=None,
            status=RunStatus.FAILED,
            model=client.model_name,
            latency_ms=latency_ms,
            attempts=1,
            usage=TokenUsage(),
            finish_reason=None,
            error=str(exc),
        )

def build_summary(
    results: list[GenerationResult],
    total_latency_ms: float,
) -> BatchSummary:
    """Build batch execution statistics."""

    success_count = sum(
        result.status == RunStatus.SUCCESS
        for result in results
    )

    failed_count = sum(
        result.status == RunStatus.FAILED
        for result in results
    )

    total_tokens = sum(
        result.usage.total_tokens
        for result in results
    )

    return BatchSummary(
        total=len(results),
        success=success_count,
        failed=failed_count,
        total_latency_ms=total_latency_ms,
        total_tokens=total_tokens,
    )

def run() -> None:
    """Run one batch task."""

    settings = get_settings()

    setup_logging(
        log_level=settings.log_level,
        log_dir=settings.log_dir,
    )

    logger.info(
        (
            "Starting LLM playground "
            "environment=%s provider=%s "
            "model=%s max_retries=%d "
            "timeout=%.2f"
        ),
        settings.app_env,
        settings.llm_provider,
        settings.model_name,
        settings.max_retries,
        settings.request_timeout,
    )

    questions = load_questions(
        settings.input_file
    )

    logger.info(
        "Loaded questions count=%d input_file=%s",
        len(questions),
        settings.input_file,
    )

    client = create_llm_client(settings)

    batch_start = time.perf_counter()

    results: list[GenerationResult] = []

    for question in questions:
        result = process_question(
            question=question,
            client=client,
            settings=settings,
        )

        results.append(result)

    total_latency_ms = (
        time.perf_counter() - batch_start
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
            "Batch completed "
            "total=%d success=%d failed=%d "
            "total_latency_ms=%.2f "
            "total_tokens=%d output=%s"
        ),
        summary.total,
        summary.success,
        summary.failed,
        summary.total_latency_ms,
        summary.total_tokens,
        output_file,
    )

def main() -> int:
    """Application entry point."""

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