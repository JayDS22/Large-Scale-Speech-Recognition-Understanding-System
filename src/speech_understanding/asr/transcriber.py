"""ASR wrapper around faster-whisper.

``Transcriber`` is the single entry-point used by the API, batch CLI and
evaluation harness. It hides the model singleton, language hint, beam-search
parameters and partial/segment streaming behind two methods:

    transcribe(buffer)              -> TranscriptionResult
    transcribe_stream(iter_chunks)  -> Iterator[PartialTranscript]

When ``SU_ASR_DUMMY=1`` (or ``settings.asr_dummy``) a deterministic
silence-based stub is used. This is what the test suite and the
docker-image smoke test rely on; it allows the rest of the pipeline to be
exercised without downloading 244 MB of weights.
"""

from __future__ import annotations

import logging
import threading
import time
from dataclasses import dataclass, field
from typing import Iterable, Iterator

import numpy as np

from ..config import Settings, get_settings
from .audio_io import AudioBuffer

log = logging.getLogger(__name__)


@dataclass
class Segment:
    start: float
    end: float
    text: str
    avg_logprob: float | None = None
    no_speech_prob: float | None = None

    def to_dict(self) -> dict:
        return {
            "start": round(self.start, 3),
            "end": round(self.end, 3),
            "text": self.text.strip(),
            "avg_logprob": self.avg_logprob,
            "no_speech_prob": self.no_speech_prob,
        }


@dataclass
class TranscriptionResult:
    text: str
    segments: list[Segment] = field(default_factory=list)
    language: str | None = None
    duration: float = 0.0
    inference_seconds: float = 0.0
    model: str | None = None

    @property
    def rtf(self) -> float:
        if self.duration <= 0:
            return 0.0
        return self.inference_seconds / self.duration

    def to_dict(self) -> dict:
        return {
            "text": self.text,
            "language": self.language,
            "duration": round(self.duration, 3),
            "inference_seconds": round(self.inference_seconds, 3),
            "rtf": round(self.rtf, 3),
            "model": self.model,
            "segments": [s.to_dict() for s in self.segments],
        }


@dataclass
class PartialTranscript:
    text: str
    is_final: bool
    offset: float


class Transcriber:
    _instance: "Transcriber | None" = None
    _lock = threading.Lock()

    def __init__(self, settings: Settings | None = None) -> None:
        self.settings = settings or get_settings()
        self._model = None
        self._model_lock = threading.Lock()
        self._dummy = self.settings.asr_dummy

    @classmethod
    def shared(cls) -> "Transcriber":
        with cls._lock:
            if cls._instance is None:
                cls._instance = cls()
            return cls._instance

    # ------------------------------------------------------------------ model

    def _ensure_model(self):
        if self._dummy:
            return None
        if self._model is not None:
            return self._model
        with self._model_lock:
            if self._model is not None:
                return self._model
            try:
                from faster_whisper import WhisperModel
            except ImportError as exc:
                log.warning(
                    "faster-whisper is not installed; falling back to dummy ASR (%s)", exc
                )
                self._dummy = True
                return None
            device = self.settings.asr_device
            if device == "auto":
                device = _detect_device()
            log.info(
                "loading whisper model=%s device=%s compute_type=%s",
                self.settings.asr_model,
                device,
                self.settings.asr_compute_type,
            )
            self._model = WhisperModel(
                self.settings.asr_model,
                device=device,
                compute_type=self.settings.asr_compute_type,
                download_root=str(self.settings.models_dir),
            )
            return self._model

    # ----------------------------------------------------------------- single

    def transcribe(self, buffer: AudioBuffer) -> TranscriptionResult:
        start = time.perf_counter()
        if self._dummy or self._ensure_model() is None:
            return self._dummy_transcribe(buffer, start)

        model = self._model
        segments, info = model.transcribe(
            buffer.samples,
            language=self.settings.asr_language,
            beam_size=self.settings.asr_beam_size,
            vad_filter=self.settings.asr_vad_filter,
        )
        out_segments: list[Segment] = []
        text_parts: list[str] = []
        for seg in segments:
            out_segments.append(
                Segment(
                    start=float(seg.start or 0.0),
                    end=float(seg.end or 0.0),
                    text=seg.text or "",
                    avg_logprob=getattr(seg, "avg_logprob", None),
                    no_speech_prob=getattr(seg, "no_speech_prob", None),
                )
            )
            text_parts.append(seg.text or "")
        elapsed = time.perf_counter() - start
        return TranscriptionResult(
            text=" ".join(p.strip() for p in text_parts).strip(),
            segments=out_segments,
            language=getattr(info, "language", None) or self.settings.asr_language,
            duration=buffer.duration,
            inference_seconds=elapsed,
            model=self.settings.asr_model,
        )

    # --------------------------------------------------------------- streaming

    def transcribe_stream(
        self, chunks: Iterable[AudioBuffer]
    ) -> Iterator[PartialTranscript]:
        """Yield partial transcripts as audio chunks arrive.

        The implementation is simple by design: we accumulate samples and
        re-run inference per chunk. For very long sessions a real streaming
        decoder (e.g. wav2vec2 with chunked attention) would be appropriate,
        but Whisper inference is fast enough for clip-by-clip operation.
        """

        accumulated = np.zeros(0, dtype=np.float32)
        sample_rate = self.settings.sample_rate
        offset = 0.0
        for chunk in chunks:
            if chunk.sample_rate != sample_rate:
                raise ValueError(
                    f"stream chunk sample-rate {chunk.sample_rate} does not match {sample_rate}"
                )
            accumulated = np.concatenate([accumulated, chunk.samples])
            buffer = AudioBuffer(samples=accumulated, sample_rate=sample_rate)
            result = self.transcribe(buffer)
            yield PartialTranscript(text=result.text, is_final=False, offset=offset)
            offset = buffer.duration
        # Final flush. Same content, but flagged for the consumer.
        final = self.transcribe(
            AudioBuffer(samples=accumulated, sample_rate=sample_rate)
        )
        yield PartialTranscript(text=final.text, is_final=True, offset=offset)

    # --------------------------------------------------------------- internals

    def _dummy_transcribe(
        self, buffer: AudioBuffer, start: float
    ) -> TranscriptionResult:
        """Energy-based stub: returns the duration and an empty transcript.

        Useful for end-to-end tests and as a sanity check that the audio
        pipeline (loading, resampling, VAD) is wired correctly.
        """

        energy = float(np.sqrt(np.mean(buffer.samples**2) + 1e-12))
        text = "" if energy < 1e-3 else f"[audio:{buffer.duration:.2f}s rms={energy:.4f}]"
        elapsed = time.perf_counter() - start
        return TranscriptionResult(
            text=text,
            segments=[Segment(start=0.0, end=buffer.duration, text=text)] if text else [],
            language=self.settings.asr_language,
            duration=buffer.duration,
            inference_seconds=elapsed,
            model="dummy",
        )


def _detect_device() -> str:
    try:
        import torch

        if torch.cuda.is_available():
            return "cuda"
        if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
            # faster-whisper does not currently support MPS; CPU + int8 is faster anyway.
            return "cpu"
    except ImportError:
        pass
    return "cpu"
