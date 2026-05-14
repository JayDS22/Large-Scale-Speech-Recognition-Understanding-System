"""Sentence-level sentiment analysis."""

from __future__ import annotations

import re
from dataclasses import dataclass

from ._backend import get_pipeline

_DEFAULT_MODEL = "distilbert-base-uncased-finetuned-sst-2-english"

_POS = {
    "good", "great", "awesome", "amazing", "love", "loved", "excellent",
    "happy", "wonderful", "fantastic", "perfect", "best", "brilliant",
    "outstanding", "delightful", "enjoy", "enjoyed", "enjoyable",
}
_NEG = {
    "bad", "terrible", "awful", "hate", "hated", "worst", "broken",
    "disappointed", "frustrating", "frustrated", "poor", "useless",
    "horrible", "annoying", "angry", "sad", "buggy",
}
_NEGATION = {"not", "never", "no", "n't"}


@dataclass
class SentimentResult:
    label: str  # POSITIVE / NEGATIVE / NEUTRAL
    score: float

    def to_dict(self) -> dict:
        return {"label": self.label, "score": round(self.score, 4)}


class SentimentAnalyzer:
    def __init__(self, model: str = _DEFAULT_MODEL) -> None:
        self.model = model
        self._pipe = get_pipeline("sentiment-analysis", model)

    def analyze(self, text: str) -> SentimentResult:
        text = (text or "").strip()
        if not text:
            return SentimentResult("NEUTRAL", 0.0)
        if self._pipe is not None:
            try:
                out = self._pipe(text[:512])[0]
                return SentimentResult(label=str(out["label"]).upper(), score=float(out["score"]))
            except Exception:  # pragma: no cover
                pass
        return self._rule_based(text)

    def _rule_based(self, text: str) -> SentimentResult:
        tokens = re.findall(r"[A-Za-z']+", text.lower())
        pos = neg = 0
        for i, tok in enumerate(tokens):
            negated = i > 0 and tokens[i - 1] in _NEGATION
            if tok in _POS:
                neg += 1 if negated else 0
                pos += 0 if negated else 1
            elif tok in _NEG:
                pos += 1 if negated else 0
                neg += 0 if negated else 1
        total = pos + neg
        if total == 0:
            return SentimentResult("NEUTRAL", 0.5)
        if pos > neg:
            return SentimentResult("POSITIVE", round(pos / total, 4))
        if neg > pos:
            return SentimentResult("NEGATIVE", round(neg / total, 4))
        return SentimentResult("NEUTRAL", 0.5)
