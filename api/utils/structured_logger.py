from __future__ import annotations

import json
import logging
from logging.handlers import RotatingFileHandler
from pathlib import Path
from typing import Any, Dict


_LOGGER: logging.Logger | None = None


def get_visual_logger() -> logging.Logger:
    global _LOGGER
    if _LOGGER is not None:
        return _LOGGER
    logger = logging.getLogger("visual")
    logger.setLevel(logging.INFO)
    # Avoid duplicate handlers in debug reloads
    if not logger.handlers:
        log_dir = Path("api/logs")
        log_dir.mkdir(parents=True, exist_ok=True)
        fh = RotatingFileHandler(str(log_dir / "visual.log"), maxBytes=5_000_000, backupCount=3)
        fmt = logging.Formatter("%(asctime)s %(levelname)s %(message)s")
        fh.setFormatter(fmt)
        logger.addHandler(fh)
    _LOGGER = logger
    return logger


def log_frame_event(fields: Dict[str, Any]) -> None:
    logger = get_visual_logger()
    try:
        logger.info(json.dumps(fields, ensure_ascii=False))
    except Exception:
        # Fallback to a basic repr to avoid breaking request flow
        logger.info(str(fields))

