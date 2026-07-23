import logging
import time

from concurrent.futures import (
    ThreadPoolExecutor,
)
from app.clients.base import (
    LLMClient,
    LLMResponse,
)
from app.config import Settings
from app.exceptions import (
    ClientError,
    RetryExhaustedError,
    StructuredOutputError,
)
from app.parsers.question_analysis import (
    parse_question_analysis,
)
from app.prompts.question_analysis import (
    PROMPT_NAME,
    PROMPT_VERSION,
    SYSTEM_PROMPT,
    build_analysis_prompt,
    build_repair_prompt,
)
from app.retry import call_with_retry
from app.schemas import (
    GenerationResult,
    Question,
    RunStatus,
    TokenUsage,
)

logger = logging.getLogger(__name__)


def convert_usage(
    response: LLMResponse,
) -> TokenUsage:
    """Convert provider usage into result usage."""

    return TokenUsage(
        prompt_tokens=(response.usage.prompt_tokens),
        completion_tokens=(response.usage.completion_tokens),
        total_tokens=(response.usage.total_tokens),
    )


def request_model(
    client: LLMClient,
    system_prompt: str,
    user_prompt: str,
    settings: Settings,
) -> tuple[LLMResponse, int]:
    """Send one logical model request."""

    return call_with_retry(
        operation=lambda: client.generate(
            system_prompt=system_prompt,
            user_prompt=user_prompt,
            timeout=settings.request_timeout,
            json_mode=True,
        ),
        max_retries=settings.max_retries,
        base_delay=settings.retry_base_delay,
        max_delay=settings.retry_max_delay,
    )


def process_question(
    question: Question,
    client: LLMClient,
    settings: Settings,
) -> GenerationResult:
    """Process one question with one repair loop."""

    start_time = time.perf_counter()

    raw_answer: str | None = None
    repair_raw_answer: str | None = None

    network_attempts = 0
    repair_attempts = 0

    total_usage = TokenUsage()
    finish_reason: str | None = None

    logger.info(
        ("Processing question question_id=%s model=%s prompt=%s prompt_version=%s"),
        question.id,
        client.model_name,
        PROMPT_NAME,
        PROMPT_VERSION,
    )

    try:
        user_prompt = build_analysis_prompt(question.question)

        response, attempts = request_model(
            client=client,
            system_prompt=SYSTEM_PROMPT,
            user_prompt=user_prompt,
            settings=settings,
        )

        network_attempts += attempts
        raw_answer = response.content
        finish_reason = response.finish_reason

        total_usage = total_usage.add(convert_usage(response))

        try:
            parsed_answer = parse_question_analysis(raw_answer)

        except StructuredOutputError as exc:
            if settings.max_repair_attempts <= 0:
                raise

            repair_attempts = 1

            logger.warning(
                (
                    "Structured output validation "
                    "failed question_id=%s "
                    "repair_attempt=%d error=%s"
                ),
                question.id,
                repair_attempts,
                str(exc),
            )

            repair_prompt = build_repair_prompt(
                original_question=question.question,
                invalid_output=raw_answer,
                validation_error=str(exc),
            )

            repair_response, repair_network_attempts = request_model(
                client=client,
                system_prompt=SYSTEM_PROMPT,
                user_prompt=repair_prompt,
                settings=settings,
            )

            network_attempts += repair_network_attempts

            repair_raw_answer = repair_response.content

            finish_reason = repair_response.finish_reason

            total_usage = total_usage.add(convert_usage(repair_response))

            parsed_answer = parse_question_analysis(repair_raw_answer)

        latency_ms = (time.perf_counter() - start_time) * 1000

        logger.info(
            (
                "Question completed "
                "question_id=%s "
                "network_attempts=%d "
                "repair_attempts=%d "
                "latency_ms=%.2f "
                "total_tokens=%d"
            ),
            question.id,
            network_attempts,
            repair_attempts,
            latency_ms,
            total_usage.total_tokens,
        )

        return GenerationResult(
            question_id=question.id,
            question=question.question,
            status=RunStatus.SUCCESS,
            model=client.model_name,
            prompt_name=PROMPT_NAME,
            prompt_version=PROMPT_VERSION,
            raw_answer=raw_answer,
            repair_raw_answer=(repair_raw_answer),
            parsed_answer=parsed_answer,
            network_attempts=max(
                network_attempts,
                1,
            ),
            repair_attempts=repair_attempts,
            latency_ms=latency_ms,
            usage=total_usage,
            finish_reason=finish_reason,
            error_type=None,
            error=None,
        )

    except (
        RetryExhaustedError,
        ClientError,
        StructuredOutputError,
    ) as exc:
        latency_ms = (time.perf_counter() - start_time) * 1000

        if isinstance(
            exc,
            RetryExhaustedError,
        ):
            network_attempts += exc.attempts

        logger.warning(
            (
                "Question failed "
                "question_id=%s "
                "network_attempts=%d "
                "repair_attempts=%d "
                "latency_ms=%.2f "
                "error_type=%s error=%s"
            ),
            question.id,
            max(network_attempts, 1),
            repair_attempts,
            latency_ms,
            type(exc).__name__,
            str(exc),
        )

        return GenerationResult(
            question_id=question.id,
            question=question.question,
            status=RunStatus.FAILED,
            model=client.model_name,
            prompt_name=PROMPT_NAME,
            prompt_version=PROMPT_VERSION,
            raw_answer=raw_answer,
            repair_raw_answer=(repair_raw_answer),
            parsed_answer=None,
            network_attempts=max(
                network_attempts,
                1,
            ),
            repair_attempts=repair_attempts,
            latency_ms=latency_ms,
            usage=total_usage,
            finish_reason=finish_reason,
            error_type=type(exc).__name__,
            error=str(exc),
        )

def process_questions(
    questions: list[Question],
    client: LLMClient,
    settings: Settings,
) -> list[GenerationResult]:
    """
    Concurrently process one batch of questions.

    The result order remains consistent with the
    input question order.
    """

    if not questions:
        return []

    worker_count = min(
        settings.max_concurrency,
        len(questions),
    )

    with ThreadPoolExecutor(
        max_workers=worker_count,
        thread_name_prefix="llm-worker",
    ) as executor:
        results = list(
            executor.map(
                lambda question: process_question(
                    question=question,
                    client=client,
                    settings=settings,
                ),
                questions,
            )
        )

    return results
