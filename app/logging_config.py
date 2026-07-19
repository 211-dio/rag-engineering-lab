import logging
from pathlib import Path

def setup_logging(
    log_level: str,
    log_dir: Path,
) -> None:
    """Configure console and file logging."""

    log_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    formatter = logging.Formatter(
        (
            "%(asctime)s | %(levelname)s | "
            "%(name)s | %(message)s"
        )
    )

    console_handler = logging.StreamHandler()
    console_handler.setFormatter(formatter)

    file_handler = logging.FileHandler(
        log_dir / "playground.log",
        encoding="utf-8",
    )
    file_handler.setFormatter(formatter)

    root_logger = logging.getLogger()
    root_logger.setLevel(log_level)

    root_logger.handlers.clear()
    root_logger.addHandler(console_handler)
    root_logger.addHandler(file_handler)