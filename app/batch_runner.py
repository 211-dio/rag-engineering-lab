import logging
from concurrent.futures import (
    Future,
    ThreadPoolExecutor,
    as_completed,
)

from app.clients.base import LLMClient
from app.config import Settings
from app.schemas import (
    GenerationResult,
    Question,
)
from app.service import process_question

logger = logging.getLogger(__name__)

def process_questions(
    questions: list[Question],
    client: LLMClient,
    settings: Settings,
) -> list[GenerationResult]:
    """
    Process questions with bounded concurrency.

    Results retain the same order as input questions.
    """

    if not questions:
        return []

    if settings.max_workers == 1:
        return [
            process_question(
                question=question,
                client=client,
                settings=settings,
            )
            for question in questions
        ]

    worker_count = min(
        settings.max_workers,
        len(questions),
    )

    logger.info(
        (
            "Starting concurrent batch "
            "questions=%d workers=%d"
        ),
        len(questions),
        worker_count,
    )

    ordered_results: list[
        GenerationResult | None
    ] = [None] * len(questions)

    with ThreadPoolExecutor(
        max_workers=worker_count,
        thread_name_prefix="llm-worker",
    ) as executor:
        future_to_index: dict[
            Future[GenerationResult],
            int,
        ] = {}

        for index, question in enumerate(
            questions
        ):
            future = executor.submit(
                process_question,
                question=question,
                client=client,
                settings=settings,
            )

            future_to_index[future] = index

        completed = 0

        for future in as_completed(
            future_to_index
        ):
            index = future_to_index[future]
            result = future.result()

            ordered_results[index] = result
            completed += 1

            logger.info(
                (
                    "Batch progress completed=%d/%d "
                    "question_id=%s status=%s"
                ),
                completed,
                len(questions),
                result.question_id,
                result.status.value,
            )

    # 理论上不会出现 None。显式检查是为了防止
    # 以后修改并发代码时静默丢失结果。
    if any(
        result is None
        for result in ordered_results
    ):
        raise RuntimeError(
            "Concurrent batch lost one or more results"
        )

    return [
        result
        for result in ordered_results
        if result is not None
    ]