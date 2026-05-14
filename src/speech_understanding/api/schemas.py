"""Pydantic models exposed by the HTTP API."""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field


class HealthResponse(BaseModel):
    status: str = "ok"
    asr_model: str
    nlu_backend: str
    dataset: str
    dataset_config: str
    version: str


class EntitySchema(BaseModel):
    text: str
    label: str
    start: int
    end: int
    score: float


class KeywordSchema(BaseModel):
    text: str
    score: float


class IntentSchema(BaseModel):
    label: str
    score: float
    all_scores: dict[str, float]


class SentimentSchema(BaseModel):
    label: str
    score: float


class NLUSchema(BaseModel):
    intent: IntentSchema
    sentiment: SentimentSchema
    entities: list[EntitySchema] = Field(default_factory=list)
    keywords: list[KeywordSchema] = Field(default_factory=list)
    summary: str = ""


class SegmentSchema(BaseModel):
    start: float
    end: float
    text: str
    avg_logprob: float | None = None
    no_speech_prob: float | None = None


class TranscriptionSchema(BaseModel):
    text: str
    language: str | None = None
    duration: float = 0.0
    inference_seconds: float = 0.0
    rtf: float = 0.0
    model: str | None = None
    segments: list[SegmentSchema] = Field(default_factory=list)


class PipelineResponse(BaseModel):
    id: str
    source: str
    transcription: TranscriptionSchema
    nlu: NLUSchema
    wer: float | None = None


class TextOnlyRequest(BaseModel):
    text: str


class TextOnlyResponse(BaseModel):
    nlu: NLUSchema


class TranscriptListItem(BaseModel):
    id: str
    source: str
    created_at: float
    duration: float
    text: str
    language: str | None = None


class TranscriptListResponse(BaseModel):
    items: list[TranscriptListItem]


class BatchJobSubmission(BaseModel):
    job_id: str


class JobStatusResponse(BaseModel):
    id: str
    status: str
    error: str | None = None
    created_at: float
    started_at: float | None = None
    finished_at: float | None = None
    result: Any | None = None
