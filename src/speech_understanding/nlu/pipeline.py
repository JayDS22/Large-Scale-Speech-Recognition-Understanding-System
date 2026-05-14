"""NLU orchestrator. Runs each annotator on a single transcript."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any

from .entities import Entity, EntityExtractor
from .intent import IntentClassifier, IntentPrediction
from .keywords import Keyword, KeywordExtractor
from .sentiment import SentimentAnalyzer, SentimentResult
from .summarizer import Summarizer


@dataclass
class NLUResult:
    intent: IntentPrediction
    sentiment: SentimentResult
    entities: list[Entity] = field(default_factory=list)
    keywords: list[Keyword] = field(default_factory=list)
    summary: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "intent": self.intent.to_dict(),
            "sentiment": self.sentiment.to_dict(),
            "entities": [e.to_dict() for e in self.entities],
            "keywords": [k.to_dict() for k in self.keywords],
            "summary": self.summary,
        }


class NLUPipeline:
    def __init__(
        self,
        intent: IntentClassifier | None = None,
        entities: EntityExtractor | None = None,
        sentiment: SentimentAnalyzer | None = None,
        keywords: KeywordExtractor | None = None,
        summarizer: Summarizer | None = None,
    ) -> None:
        self.intent = intent or IntentClassifier()
        self.entities = entities or EntityExtractor()
        self.sentiment = sentiment or SentimentAnalyzer()
        self.keywords = keywords or KeywordExtractor()
        self.summarizer = summarizer or Summarizer()

    def run(self, text: str) -> NLUResult:
        text = (text or "").strip()
        return NLUResult(
            intent=self.intent.classify(text),
            sentiment=self.sentiment.analyze(text),
            entities=self.entities.extract(text),
            keywords=self.keywords.extract(text),
            summary=self.summarizer.summarize(text),
        )
