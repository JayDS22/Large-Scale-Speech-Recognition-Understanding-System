"""HTTP routes."""

from __future__ import annotations

import logging
from typing import Any

from fastapi import APIRouter, Depends, File, Form, HTTPException, UploadFile

from .. import __version__
from ..asr.audio_io import load_audio
from ..config import get_settings
from ..pipeline import JobQueue, Orchestrator
from ..storage import ResultStore
from .dependencies import get_job_queue, get_nlu, get_orchestrator, get_store
from .schemas import (
    BatchJobSubmission,
    HealthResponse,
    JobStatusResponse,
    PipelineResponse,
    TextOnlyRequest,
    TextOnlyResponse,
    TranscriptListItem,
    TranscriptListResponse,
)

log = logging.getLogger(__name__)
router = APIRouter()


@router.get("/health", response_model=HealthResponse)
def health() -> HealthResponse:
    settings = get_settings()
    return HealthResponse(
        asr_model=settings.asr_model,
        nlu_backend=settings.nlu_backend,
        dataset=settings.dataset_name,
        dataset_config=settings.dataset_config,
        version=__version__,
    )


@router.post("/transcribe", response_model=PipelineResponse)
async def transcribe(
    audio: UploadFile = File(..., description="WAV/FLAC/OGG/MP3 audio payload."),
    reference: str | None = Form(default=None),
    orchestrator: Orchestrator = Depends(get_orchestrator),
) -> PipelineResponse:
    settings = get_settings()
    payload = await audio.read()
    if not payload:
        raise HTTPException(status_code=400, detail="empty audio payload")
    try:
        buffer = load_audio(payload, target_sr=settings.sample_rate)
    except Exception as exc:
        log.exception("failed to decode audio")
        raise HTTPException(status_code=400, detail=f"audio decode failed: {exc}") from exc

    if buffer.duration > settings.max_audio_seconds:
        raise HTTPException(
            status_code=413,
            detail=f"audio too long ({buffer.duration:.1f}s, max {settings.max_audio_seconds}s)",
        )

    result = orchestrator.process(buffer, source=audio.filename or "upload", reference=reference)
    return PipelineResponse(
        id=result.record.id,
        source=result.record.source,
        transcription=result.transcription.to_dict(),
        nlu=result.nlu.to_dict(),
        wer=result.record.wer,
    )


@router.post("/nlu", response_model=TextOnlyResponse)
def nlu(request: TextOnlyRequest, pipeline=Depends(get_nlu)) -> TextOnlyResponse:
    result = pipeline.run(request.text)
    return TextOnlyResponse(nlu=result.to_dict())


@router.get("/transcripts", response_model=TranscriptListResponse)
def list_transcripts(
    limit: int = 50,
    offset: int = 0,
    store: ResultStore = Depends(get_store),
) -> TranscriptListResponse:
    items = store.list(limit=limit, offset=offset)
    return TranscriptListResponse(
        items=[
            TranscriptListItem(
                id=r.id,
                source=r.source,
                created_at=r.created_at,
                duration=r.duration,
                text=r.text,
                language=r.language,
            )
            for r in items
        ]
    )


@router.get("/transcripts/{transcript_id}")
def get_transcript(transcript_id: str, store: ResultStore = Depends(get_store)) -> dict[str, Any]:
    record = store.get(transcript_id)
    if record is None:
        raise HTTPException(status_code=404, detail="transcript not found")
    return record.to_dict()


@router.post("/batch", response_model=BatchJobSubmission)
async def submit_batch(
    audio: UploadFile = File(...),
    orchestrator: Orchestrator = Depends(get_orchestrator),
    queue: JobQueue = Depends(get_job_queue),
) -> BatchJobSubmission:
    payload = await audio.read()
    filename = audio.filename or "upload"

    def _run() -> dict[str, Any]:
        buffer = load_audio(payload, target_sr=get_settings().sample_rate)
        return orchestrator.process(buffer, source=filename).to_dict()

    job_id = queue.submit(_run)
    return BatchJobSubmission(job_id=job_id)


@router.get("/jobs/{job_id}", response_model=JobStatusResponse)
def job_status(job_id: str, queue: JobQueue = Depends(get_job_queue)) -> JobStatusResponse:
    job = queue.get(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail="job not found")
    payload = job.to_dict()
    return JobStatusResponse(**payload)
