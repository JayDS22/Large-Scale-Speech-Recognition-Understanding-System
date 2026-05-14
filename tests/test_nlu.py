from speech_understanding.nlu import NLUPipeline
from speech_understanding.nlu.entities import EntityExtractor
from speech_understanding.nlu.intent import IntentClassifier
from speech_understanding.nlu.keywords import KeywordExtractor
from speech_understanding.nlu.sentiment import SentimentAnalyzer
from speech_understanding.nlu.summarizer import Summarizer


def test_intent_question():
    out = IntentClassifier().classify("What time is the meeting tomorrow?")
    assert out.label in {"question"}


def test_intent_greeting():
    out = IntentClassifier().classify("Hello, my name is Sarah.")
    assert out.label == "greeting"


def test_intent_instruction():
    out = IntentClassifier().classify("Open the kitchen lights please.")
    # rule patterns can match either instruction or request; both are acceptable
    assert out.label in {"instruction", "request"}


def test_sentiment_polarity():
    pos = SentimentAnalyzer().analyze("This is a great and wonderful day.")
    neg = SentimentAnalyzer().analyze("This experience was terrible and disappointing.")
    assert pos.label == "POSITIVE"
    assert neg.label == "NEGATIVE"


def test_sentiment_negation():
    out = SentimentAnalyzer().analyze("This is not good.")
    assert out.label == "NEGATIVE"


def test_entity_extraction_finds_email():
    text = "Reach me at jane.doe@example.com on 2024-05-12."
    out = EntityExtractor().extract(text)
    labels = {e.label for e in out}
    assert "EMAIL" in labels
    assert "DATE" in labels


def test_entity_extraction_finds_money():
    out = EntityExtractor().extract("It costs $1,200 and ships from Berlin.")
    labels = {e.label for e in out}
    assert "MONEY" in labels


def test_keywords_returns_top_terms():
    text = (
        "Large language models have become central to natural language processing. "
        "Speech recognition models such as Whisper convert audio into text, which "
        "language models can then reason about."
    )
    out = KeywordExtractor().extract(text)
    assert len(out) > 0
    assert all(kw.score >= 0 for kw in out)


def test_summarizer_extractive_fallback():
    text = (
        "Climate models indicate continued warming through the century. "
        "Sea levels are rising at an accelerating rate. "
        "Policy responses vary widely between countries. "
        "Mitigation strategies focus on emissions reduction. "
        "Adaptation strategies focus on resilience. "
        "Recent reports highlight the urgency of coordinated action."
    )
    summary = Summarizer().summarize(text)
    assert summary
    assert len(summary) < len(text)


def test_pipeline_smoke():
    text = "Please book a flight to Berlin on May 14th for under $400."
    result = NLUPipeline().run(text)
    assert result.intent.label
    assert result.sentiment.label in {"POSITIVE", "NEGATIVE", "NEUTRAL"}
    assert any(e.label in {"MONEY", "DATE", "PROPN"} for e in result.entities)
