"""Shared transformer pipeline loader.

Centralised so we only emit one log line per missing model, and so the
``rules`` fallback can be forced from a single place (``NLU_BACKEND=rules``).
"""

from __future__ import annotations

import logging
import threading
from typing import Any

from ..config import get_settings

log = logging.getLogger(__name__)

_PIPELINE_CACHE: dict[tuple[str, str], Any] = {}
_PIPELINE_LOCK = threading.Lock()


def use_transformers() -> bool:
    backend = get_settings().nlu_backend
    if backend == "rules":
        return False
    if backend == "transformers":
        return True
    # auto: enable only if torch + transformers are importable.
    try:
        import torch  # noqa: F401
        import transformers  # noqa: F401

        return True
    except ImportError:
        return False


def get_pipeline(task: str, model: str, **kwargs: Any):
    """Return a cached ``transformers.pipeline``. ``None`` if unavailable."""

    if not use_transformers():
        return None
    key = (task, model)
    with _PIPELINE_LOCK:
        cached = _PIPELINE_CACHE.get(key)
        if cached is not None:
            return cached
        try:
            from transformers import pipeline

            log.info("loading hf pipeline task=%s model=%s", task, model)
            pipe = pipeline(task, model=model, **kwargs)
            _PIPELINE_CACHE[key] = pipe
            return pipe
        except Exception as exc:  # broad: many failure modes (network, dtype, OOM)
            log.warning("failed to load %s/%s, falling back to rules: %s", task, model, exc)
            _PIPELINE_CACHE[key] = None
            return None
