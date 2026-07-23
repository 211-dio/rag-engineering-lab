import logging
from datetime import datetime
from pathlib import Path
import time

from app.batch_runner import process_questions

from app.clients.factory import (
    create_llm_client,
)
from app.config import get_settings
from app.evaluator import (
    build_evaluation_summary,
)
from app.exceptions import PlaygroundError
from app.io_utils import (
    load_questions,
    save_batch_output,
)
from app.logging_config import setup_logging
from app.prompts.question_analysis import (
    PROMPT_NAME,
    PROMPT_VERSION,
)
from app.schemas import BatchOutput
from app.service import process_questions

logger = logging.getLogger(__name__)


def run() -> Path:
    """Execute one structured-output batch."""

    settings = get_settings()

    setup_logging(
        log_level=settings.log_level,
        log_dir=settings.log_dir,
    )

    logger.info(
        (
            "Starting structured output batch "
            "environment=%s provider=%s "
            "model=%s input=%s"
        ),
        settings.app_env,
        settings.llm_provider,
        settings.model_name,
        settings.input_file,
    )

    questions = load_questions(settings.input_file)

    logger.info(
        "Loaded questions count=%d",
        len(questions),
    )

    client = create_llm_client(settings)

    batch_start_time = time.perf_counter()

    results = process_questions(
        questions=questions,
        client=client,
        settings=settings,
    )

    batch_latency_ms = (
                               time.perf_counter() - batch_start_time
                       ) * 1000

    summary = build_evaluation_summary(
        results=results,
        batch_latency_ms=batch_latency_ms,
    )
    generated_at = datetime.now().astimezone()

    output = BatchOutput(
        generated_at=generated_at.isoformat(),
        provider=settings.llm_provider,
        model=settings.model_name,
        prompt_name=PROMPT_NAME,
        prompt_version=PROMPT_VERSION,
        summary=summary,
        results=results,
    )

    filename = "structured_results_" + generated_at.strftime("%Y%m%d_%H%M%S") + ".json"

    output_path = settings.output_dir / filename

    save_batch_output(
        path=output_path,
        output=output,
    )

    logger.info(
        (
            "Batch completed "
            "total=%d success=%d failed=%d "
            "success_rate=%.2f "
            "repair_used=%d "
            "repair_success=%d "
            "average_latency_ms=%.2f "
            "batch_latency_ms=%.2f "
            "throughput=%.2f "
            "total_tokens=%d "
            "output=%s"
        ),
        summary.total,
        summary.success,
        summary.failed,
        summary.success_rate,
        summary.repair_used,
        summary.repair_success,
        summary.average_latency_ms,
        summary.batch_latency_ms,
        summary.throughput_per_second,
        summary.total_tokens,
        output_path,
    )
    print()
    print("===== Evaluation Summary =====")
    print(f"Total: {summary.total}")
    print(f"Success: {summary.success}")
    print(f"Failed: {summary.failed}")

    print(
        "Success rate: "
        f"{summary.success_rate:.2%}"
    )

    print(
        "JSON parse success rate: "
        f"{summary.json_parse_success_rate:.2%}"
    )

    print(
        "Schema success rate: "
        f"{summary.schema_success_rate:.2%}"
    )

    print(
        "Repair success rate: "
        f"{summary.repair_success_rate:.2%}"
    )

    print(
        "Average latency: "
        f"{summary.average_latency_ms:.2f} ms"
    )

    print(
        "Average tokens: "
        f"{summary.average_total_tokens:.2f}"
    )

    print(
        "Batch latency: "
        f"{summary.batch_latency_ms:.2f} ms"
    )

    print(
        "Throughput: "
        f"{summary.throughput_per_second:.2f} "
        "questions/second"
    )

    print(f"Output: {output_path}")
    return output_path


def main() -> int:
    """Application entry point."""

    try:
        run()
        return 0

    except PlaygroundError:
        logger.exception("Application execution failed")
        return 1

    except Exception:
        logger.exception("Unexpected application error")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
