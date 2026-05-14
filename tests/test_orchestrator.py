from speech_understanding.pipeline import Orchestrator


def test_orchestrator_processes_audio(sine_audio):
    result = Orchestrator().process(sine_audio, source="unit")
    assert result.transcription.duration > 1.9
    assert result.record.id
    assert result.nlu.intent.label
    assert result.nlu.sentiment.label in {"POSITIVE", "NEGATIVE", "NEUTRAL"}


def test_orchestrator_wer_when_reference_provided(silence_audio):
    result = Orchestrator().process(silence_audio, reference="hello world", source="unit")
    # silence -> empty transcript, so WER == 1.0
    assert result.record.wer == 1.0
