import numpy as np

from speech_understanding.asr.vad import VoiceActivityDetector


def test_detects_speech_segment():
    sr = 16_000
    silence = np.zeros(sr, dtype=np.float32)
    tone = 0.5 * np.sin(np.linspace(0, 2 * np.pi * 440, sr)).astype(np.float32)
    samples = np.concatenate([silence, tone, silence])
    detector = VoiceActivityDetector(sample_rate=sr)
    segments = detector.detect(samples)
    assert len(segments) >= 1
    assert any(0.8 <= s.start <= 1.2 for s in segments)


def test_silence_returns_no_segments():
    sr = 16_000
    detector = VoiceActivityDetector(sample_rate=sr)
    segments = detector.detect(np.zeros(sr * 2, dtype=np.float32))
    assert segments == []
