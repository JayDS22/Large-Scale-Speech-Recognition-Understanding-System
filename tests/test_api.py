import io
import wave

import numpy as np
import pytest
from fastapi.testclient import TestClient

from speech_understanding.api import create_app


@pytest.fixture
def client():
    app = create_app()
    with TestClient(app) as c:
        yield c


def _wav_bytes(seconds: float = 1.0, freq: float = 440.0, sr: int = 16_000) -> bytes:
    t = np.linspace(0, seconds, int(sr * seconds), endpoint=False)
    samples = (0.3 * np.sin(2 * np.pi * freq * t) * 32_767).astype(np.int16)
    buf = io.BytesIO()
    with wave.open(buf, "wb") as fh:
        fh.setnchannels(1)
        fh.setsampwidth(2)
        fh.setframerate(sr)
        fh.writeframes(samples.tobytes())
    return buf.getvalue()


def test_health(client):
    r = client.get("/api/health")
    assert r.status_code == 200
    payload = r.json()
    assert payload["status"] == "ok"
    assert payload["dataset"]
    assert payload["dataset_config"]


def test_transcribe(client):
    audio = _wav_bytes(1.5)
    r = client.post(
        "/api/transcribe",
        files={"audio": ("tone.wav", audio, "audio/wav")},
    )
    assert r.status_code == 200, r.text
    data = r.json()
    assert "transcription" in data
    assert data["transcription"]["duration"] >= 1.4
    assert "nlu" in data


def test_nlu_text_endpoint(client):
    r = client.post("/api/nlu", json={"text": "Please open the door."})
    assert r.status_code == 200
    payload = r.json()
    assert payload["nlu"]["intent"]["label"]


def test_transcript_list_after_upload(client):
    client.post(
        "/api/transcribe",
        files={"audio": ("a.wav", _wav_bytes(1.0), "audio/wav")},
    )
    r = client.get("/api/transcripts?limit=5")
    assert r.status_code == 200
    items = r.json()["items"]
    assert len(items) >= 1
