import logging

# Module-level logger
logger = logging.getLogger("ai_review")

# Handler setup - will be configured in CLI entry point
handler = logging.StreamHandler()
handler.setLevel(logging.INFO)

# Formatters
detailed_formatter = logging.Formatter(
    "%(asctime)s | %(name)s | %(levelname)s | %(filename)s:%(lineno)d | %(message)s"
)
simple_formatter = logging.Formatter("%(levelname)s | %(message)s")

handler.setFormatter(simple_formatter)
logger.addHandler(handler)
logger.setLevel(logging.INFO)


def set_level(level: str) -> None:
    """Set logging level from string."""
    levels = {
        "DEBUG": logging.DEBUG,
        "INFO": logging.INFO,
        "WARNING": logging.WARNING,
        "ERROR": logging.ERROR,
        "CRITICAL": logging.CRITICAL,
    }
    level = levels.get(level.upper(), logging.INFO)
    logger.setLevel(level)
    handler.setLevel(level)