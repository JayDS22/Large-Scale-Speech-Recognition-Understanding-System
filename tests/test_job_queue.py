import time

from speech_understanding.pipeline import JobQueue, JobStatus


def test_job_runs_to_completion():
    queue = JobQueue(workers=1)
    job_id = queue.submit(lambda: {"answer": 42})
    deadline = time.time() + 5
    while time.time() < deadline:
        job = queue.get(job_id)
        if job and job.status == JobStatus.DONE:
            break
        time.sleep(0.05)
    job = queue.get(job_id)
    assert job is not None
    assert job.status == JobStatus.DONE
    assert job.result == {"answer": 42}
    queue.stop()


def test_failed_job_records_error():
    queue = JobQueue(workers=1)

    def _boom() -> None:
        raise ValueError("nope")

    job_id = queue.submit(_boom)
    deadline = time.time() + 5
    while time.time() < deadline:
        job = queue.get(job_id)
        if job and job.status in {JobStatus.DONE, JobStatus.FAILED}:
            break
        time.sleep(0.05)
    job = queue.get(job_id)
    assert job is not None
    assert job.status == JobStatus.FAILED
    assert "nope" in (job.error or "")
    queue.stop()
