"""In-process job queue for async batch operations.

Designed for the FastAPI batch endpoint: enqueue an audio payload, return
an ID, and let the caller poll status. A worker thread drains the queue.
Swap with Celery/RQ for multi-process scaling.
"""

from __future__ import annotations

import logging
import queue
import threading
import time
import uuid
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Callable

log = logging.getLogger(__name__)


class JobStatus(str, Enum):
    PENDING = "pending"
    RUNNING = "running"
    DONE = "done"
    FAILED = "failed"


@dataclass
class Job:
    id: str
    fn: Callable[[], Any]
    status: JobStatus = JobStatus.PENDING
    result: Any | None = None
    error: str | None = None
    created_at: float = field(default_factory=time.time)
    started_at: float | None = None
    finished_at: float | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "status": self.status.value,
            "error": self.error,
            "created_at": self.created_at,
            "started_at": self.started_at,
            "finished_at": self.finished_at,
            "result": self.result if isinstance(self.result, (dict, list, str, int, float, type(None))) else None,
        }


class JobQueue:
    def __init__(self, workers: int = 2) -> None:
        self._jobs: dict[str, Job] = {}
        self._q: queue.Queue[str] = queue.Queue()
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._threads: list[threading.Thread] = []
        for i in range(workers):
            t = threading.Thread(target=self._worker, name=f"jobworker-{i}", daemon=True)
            t.start()
            self._threads.append(t)

    def submit(self, fn: Callable[[], Any]) -> str:
        job = Job(id=uuid.uuid4().hex, fn=fn)
        with self._lock:
            self._jobs[job.id] = job
        self._q.put(job.id)
        return job.id

    def get(self, job_id: str) -> Job | None:
        with self._lock:
            return self._jobs.get(job_id)

    def list(self) -> list[Job]:
        with self._lock:
            return list(self._jobs.values())

    def stop(self) -> None:
        self._stop.set()
        for _ in self._threads:
            self._q.put("__sentinel__")

    def _worker(self) -> None:
        while not self._stop.is_set():
            try:
                job_id = self._q.get(timeout=0.2)
            except queue.Empty:
                continue
            if job_id == "__sentinel__":
                return
            with self._lock:
                job = self._jobs.get(job_id)
            if job is None:
                continue
            job.status = JobStatus.RUNNING
            job.started_at = time.time()
            try:
                job.result = job.fn()
                job.status = JobStatus.DONE
            except Exception as exc:  # pragma: no cover - exercised by failure test
                log.exception("job %s failed", job_id)
                job.error = repr(exc)
                job.status = JobStatus.FAILED
            finally:
                job.finished_at = time.time()
