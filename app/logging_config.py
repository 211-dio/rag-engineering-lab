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

    log_file = log_dir / "playground.log"

    formatter = logging.Formatter(
        fmt=(
            "%(asctime)s | "
            "%(levelname)-8s | "
            "%(name)s | "
            "%(message)s"
        ),
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    console_handler = logging.StreamHandler()
    console_handler.setFormatter(formatter)

    file_handler = logging.FileHandler(
        filename=log_file,
        encoding="utf-8",
    )
    file_handler.setFormatter(formatter)

    root_logger = logging.getLogger()
    root_logger.setLevel(
        getattr(logging, log_level.upper(), logging.INFO)
    )

    # Prevent duplicate handlers when setup_logging is called repeatedly.
    root_logger.handlers.clear()
    root_logger.addHandler(console_handler)
    root_logger.addHandler(file_handler)