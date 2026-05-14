"""Audio loading, resampling and lightweight buffer utilities.

We deliberately keep dependencies minimal: numpy + soundfile cover most
of the real-world container formats (WAV, FLAC, OGG). MP3/M4A flow through
librosa, which lazily pulls in audioread / ffmpeg.
"""

from __future__ import annotations

import io
import wave
from dataclasses import dataclass
from pathlib import Path

import numpy as np

TARGET_SR = 16_000
PCM_MAX = 32_767


@dataclass
class AudioBuffer:
    samples: np.ndarray  # float32, mono, [-1, 1]
    sample_rate: int

    @property
    def duration(self) -> float:
        if self.sample_rate <= 0:
            return 0.0
        return float(len(self.samples)) / float(self.sample_rate)

    def to_int16(self) -> np.ndarray:
        clipped = np.clip(self.samples, -1.0, 1.0)
        return (clipped * PCM_MAX).astype(np.int16)


def load_audio(source: str | Path | bytes, target_sr: int = TARGET_SR) -> AudioBuffer:
    """Read an audio source into a mono float32 buffer at ``target_sr``.

    Accepts a path or in-memory bytes (so the API can receive multipart
    uploads without writing them to disk first).
    """

    samples, sr = _read(source)
    samples = _to_mono(samples)
    if sr != target_sr:
        samples = resample(samples, sr, target_sr)
        sr = target_sr
    return AudioBuffer(samples=samples.astype(np.float32, copy=False), sample_rate=sr)


def _read(source: str | Path | bytes) -> tuple[np.ndarray, int]:
    try:
        import soundfile as sf
    except ImportError as exc:  # pragma: no cover - exercised only without soundfile
        raise RuntimeError("soundfile is required to read audio inputs") from exc

    if isinstance(source, (str, Path)):
        data, sr = sf.read(str(source), dtype="float32", always_2d=False)
        return data, sr

    if isinstance(source, (bytes, bytearray, memoryview)):
        buf = io.BytesIO(bytes(source))
        try:
            data, sr = sf.read(buf, dtype="float32", always_2d=False)
            return data, sr
        except RuntimeError:
            buf.seek(0)
            return _read_with_librosa(buf)

    raise TypeError(f"Unsupported audio source type: {type(source)!r}")


def _read_with_librosa(buf: io.BytesIO) -> tuple[np.ndarray, int]:
    import librosa  # heavy import; only used as fallback

    data, sr = librosa.load(buf, sr=None, mono=False)
    return data.T if data.ndim > 1 else data, int(sr)


def _to_mono(samples: np.ndarray) -> np.ndarray:
    if samples.ndim == 1:
        return samples
    return samples.mean(axis=-1)


def resample(samples: np.ndarray, source_sr: int, target_sr: int) -> np.ndarray:
    """Polyphase resample. Falls back to linear interpolation for small buffers."""

    if source_sr == target_sr or len(samples) == 0:
        return samples
    try:
        from scipy.signal import resample_poly

        from math import gcd

        g = gcd(source_sr, target_sr)
        up = target_sr // g
        down = source_sr // g
        return resample_poly(samples, up, down).astype(np.float32, copy=False)
    except ImportError:
        new_len = int(round(len(samples) * target_sr / source_sr))
        x_old = np.linspace(0.0, 1.0, num=len(samples), endpoint=False)
        x_new = np.linspace(0.0, 1.0, num=new_len, endpoint=False)
        return np.interp(x_new, x_old, samples).astype(np.float32, copy=False)


def write_wav(path: str | Path, buffer: AudioBuffer) -> None:
    """Write a 16-bit PCM WAV. Avoids pulling soundfile when not necessary."""

    pcm = buffer.to_int16()
    with wave.open(str(path), "wb") as fh:
        fh.setnchannels(1)
        fh.setsampwidth(2)
        fh.setframerate(buffer.sample_rate)
        fh.writeframes(pcm.tobytes())


def pcm16_to_float(samples: bytes | np.ndarray) -> np.ndarray:
    """Convert little-endian PCM16 bytes (as produced by browsers) to float32."""

    if isinstance(samples, (bytes, bytearray, memoryview)):
        arr = np.frombuffer(samples, dtype="<i2")
    else:
        arr = samples.astype(np.int16, copy=False)
    return (arr.astype(np.float32) / float(PCM_MAX)).clip(-1.0, 1.0)
