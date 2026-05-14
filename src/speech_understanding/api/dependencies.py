"""Singletons exposed via FastAPI dependency injection."""

from __future__ import annotations

from functools import lru_cache

from ..asr import Transcriber
from ..config import get_settings
from ..nlu import NLUPipeline
from ..pipeline import JobQueue, Orchestrator
from ..storage import ResultStore


@lru_cache(maxsize=1)
def get_store() -> ResultStore:
    return ResultStore(get_settings().store_path)


@lru_cache(maxsize=1)
def get_transcriber() -> Transcriber:
    return Transcriber.shared()


@lru_cache(maxsize=1)
def get_nlu() -> NLUPipeline:
    return NLUPipeline()


@lru_cache(maxsize=1)
def get_orchestrator() -> Orchestrator:
    return Orchestrator(
        transcriber=get_transcriber(),
        nlu=get_nlu(),
        store=get_store(),
    )


@lru_cache(maxsize=1)
def get_job_queue() -> JobQueue:
    return JobQueue(workers=2)
