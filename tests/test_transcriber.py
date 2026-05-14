from speech_understanding.asr.transcriber import Transcriber


def test_dummy_transcribe_sine(sine_audio):
    transcriber = Transcriber()
    result = transcriber.transcribe(sine_audio)
    assert result.model == "dummy"
    assert result.duration > 1.9
    # sine wave has non-trivial energy -> stub returns a marker token
    assert result.text.startswith("[audio:")


def test_dummy_transcribe_silence(silence_audio):
    transcriber = Transcriber()
    result = transcriber.transcribe(silence_audio)
    assert result.text == ""
    assert result.segments == []
