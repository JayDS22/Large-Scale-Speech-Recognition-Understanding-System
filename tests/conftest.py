"""Pytest fixtures.

The test suite is designed to run offline:

- `SU_ASR_DUMMY=1` forces the energy-based stub transcriber.
- `SU_NLU_BACKEND=rules` skips transformer downloads.
- A tmp_path-backed SQLite store is injected per-test.

Synthetic audio (sine waves + silence) is the only audio source.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

os.environ.setdefault("ASR_DUMMY", "1")
os.environ.setdefault("NLU_BACKEND", "rules")


@pytest.fixture(autouse=True)
def _isolate_store(tmp_path, monkeypatch):
    monkeypatch.setenv("STORE_PATH", str(tmp_path / "su.db"))
    monkeypatch.setenv("SAMPLE_DIR", str(tmp_path / "samples"))
    monkeypatch.setenv("MODELS_DIR", str(tmp_path / "models"))
    from speech_understanding import config as cfg

    cfg.get_settings.cache_clear()
    yield
    cfg.get_settings.cache_clear()


@pytest.fixture
def sine_audio():
    from speech_understanding.asr.audio_io import AudioBuffer

    sr = 16_000
    t = np.linspace(0, 2.0, sr * 2, endpoint=False)
    samples = 0.3 * np.sin(2 * np.pi * 440 * t).astype(np.float32)
    return AudioBuffer(samples=samples, sample_rate=sr)


@pytest.fixture
def silence_audio():
    from speech_understanding.asr.audio_io import AudioBuffer

    sr = 16_000
    samples = np.zeros(sr, dtype=np.float32)
    return AudioBuffer(samples=samples, sample_rate=sr)
