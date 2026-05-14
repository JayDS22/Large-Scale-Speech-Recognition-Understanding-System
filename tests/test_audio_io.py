"""Audio I/O utilities."""

from __future__ import annotations

import numpy as np

from speech_understanding.asr.audio_io import (
    AudioBuffer,
    load_audio,
    pcm16_to_float,
    resample,
    write_wav,
)


def test_write_and_load_roundtrip(tmp_path, sine_audio):
    path = tmp_path / "out.wav"
    write_wav(path, sine_audio)
    buffer = load_audio(path, target_sr=sine_audio.sample_rate)
    assert buffer.sample_rate == sine_audio.sample_rate
    assert abs(buffer.duration - sine_audio.duration) < 0.01


def test_resample_to_target_sr(tmp_path):
    sr_in = 8_000
    sr_out = 16_000
    samples = np.sin(np.linspace(0, 2 * np.pi * 440, sr_in)).astype(np.float32)
    out = resample(samples, sr_in, sr_out)
    assert abs(len(out) - 2 * len(samples)) <= 2


def test_pcm16_to_float_range():
    pcm = (np.array([32_767, -32_768, 0, 16_000], dtype=np.int16)).tobytes()
    floats = pcm16_to_float(pcm)
    assert -1.0 <= floats.min() <= floats.max() <= 1.0
    assert floats[2] == 0.0


def test_audio_buffer_duration():
    sr = 16_000
    buffer = AudioBuffer(samples=np.zeros(sr * 3, dtype=np.float32), sample_rate=sr)
    assert buffer.duration == 3.0
