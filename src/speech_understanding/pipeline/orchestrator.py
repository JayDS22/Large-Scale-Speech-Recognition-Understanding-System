"""Joins ASR and NLU into a single call surface used by every entrypoint."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from ..asr import AudioBuffer, Transcriber, TranscriptionResult
from ..config import Settings, get_settings
from ..nlu import NLUPipeline, NLUResult
from ..storage import ResultStore, TranscriptRecord


@dataclass
class PipelineResult:
    record: TranscriptRecord
    transcription: TranscriptionResult
    nlu: NLUResult

    def to_dict(self) -> dict[str, Any]:
        data = self.record.to_dict()
        data["transcription"] = self.transcription.to_dict()
        data["nlu"] = self.nlu.to_dict()
        return data


@dataclass
class Orchestrator:
    transcriber: Transcriber = field(default_factory=Transcriber.shared)
    nlu: NLUPipeline = field(default_factory=NLUPipeline)
    store: ResultStore | None = None
    settings: Settings = field(default_factory=get_settings)

    def process(
        self,
        buffer: AudioBuffer,
        *,
        source: str = "upload",
        reference: str | None = None,
        persist: bool = True,
        extra: dict[str, Any] | None = None,
    ) -> PipelineResult:
        transcription = self.transcriber.transcribe(buffer)
        nlu = self.nlu.run(transcription.text)

        wer = _compute_wer(reference, transcription.text) if reference else None
        record = TranscriptRecord(
            source=source,
            duration=transcription.duration,
            language=transcription.language,
            model=transcription.model,
            text=transcription.text,
            segments=[s.to_dict() for s in transcription.segments],
            nlu=nlu.to_dict(),
            reference=reference,
            wer=wer,
            rtf=transcription.rtf,
            extra=extra,
        )
        if persist:
            store = self.store or ResultStore(self.settings.store_path)
            store.add(record)
        return PipelineResult(record=record, transcription=transcription, nlu=nlu)


def _compute_wer(reference: str, hypothesis: str) -> float | None:
    try:
        from jiwer import wer

        return float(wer(reference, hypothesis))
    except Exception:  # pragma: no cover - jiwer is in requirements but be defensive
        return None
