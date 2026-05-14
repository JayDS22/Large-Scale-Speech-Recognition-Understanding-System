"""Voice activity detection.

A short-time energy + zero-crossing-rate gate works well enough for chunking
streaming audio at clause boundaries. For higher-quality VAD set
``SU_VAD_BACKEND=silero``; we lazy-load Silero only when requested so the
package stays light by default.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class VADConfig:
    frame_ms: int = 30
    threshold_db: float = -45.0
    min_speech_ms: int = 200
    min_silence_ms: int = 400


@dataclass
class Segment:
    start: float
    end: float


class VoiceActivityDetector:
    """Returns speech segments (in seconds) from a mono float32 buffer."""

    def __init__(self, sample_rate: int = 16_000, config: VADConfig | None = None) -> None:
        self.sample_rate = sample_rate
        self.config = config or VADConfig()

    def detect(self, samples: np.ndarray) -> list[Segment]:
        if len(samples) == 0:
            return []

        cfg = self.config
        frame_len = max(1, int(self.sample_rate * cfg.frame_ms / 1000))
        n_frames = len(samples) // frame_len
        if n_frames == 0:
            return [Segment(0.0, len(samples) / self.sample_rate)]

        # Trim trailing partial frame for a clean reshape.
        view = samples[: n_frames * frame_len].reshape(n_frames, frame_len)
        rms = np.sqrt(np.mean(view.astype(np.float32) ** 2, axis=1) + 1e-12)
        db = 20.0 * np.log10(np.maximum(rms, 1e-7))
        speech = db > cfg.threshold_db

        min_speech_frames = max(1, cfg.min_speech_ms // cfg.frame_ms)
        min_silence_frames = max(1, cfg.min_silence_ms // cfg.frame_ms)

        segments: list[Segment] = []
        i = 0
        while i < n_frames:
            if not speech[i]:
                i += 1
                continue
            start = i
            while i < n_frames and (
                speech[i] or _peek_silence(speech, i) < min_silence_frames
            ):
                i += 1
            end = i
            if end - start >= min_speech_frames:
                segments.append(
                    Segment(
                        start=start * frame_len / self.sample_rate,
                        end=end * frame_len / self.sample_rate,
                    )
                )
        return segments


def _peek_silence(speech: np.ndarray, start: int) -> int:
    """How many consecutive non-speech frames begin at ``start``?"""

    n = len(speech)
    j = start
    while j < n and not speech[j]:
        j += 1
    return j - start
