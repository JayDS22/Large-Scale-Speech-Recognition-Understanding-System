"""Zero-shot intent classification with a hand-rolled keyword fallback."""

from __future__ import annotations

import re
from dataclasses import dataclass

from ..config import get_settings
from ._backend import get_pipeline

_DEFAULT_MODEL = "facebook/bart-large-mnli"

_RULES: list[tuple[str, re.Pattern[str]]] = [
    ("question", re.compile(r"\b(who|what|when|where|why|how|which|is|are|do|does|can|could|would|should)\b.*\?", re.I)),
    ("greeting", re.compile(r"^\s*(hi|hello|hey|good (morning|afternoon|evening))\b", re.I)),
    ("farewell", re.compile(r"\b(bye|goodbye|see you|talk to you later)\b", re.I)),
    ("request", re.compile(r"\b(please|could you|would you|can you)\b", re.I)),
    ("complaint", re.compile(r"\b(not working|broken|terrible|awful|disappointed|frustrat|complain)\w*\b", re.I)),
    ("instruction", re.compile(r"^\s*(open|close|start|stop|play|pause|set|turn|create|delete|remove|add)\b", re.I)),
]


@dataclass
class IntentPrediction:
    label: str
    score: float
    all_scores: dict[str, float]

    def to_dict(self) -> dict:
        return {"label": self.label, "score": round(self.score, 4), "all_scores": self.all_scores}


class IntentClassifier:
    def __init__(self, labels: list[str] | None = None, model: str = _DEFAULT_MODEL) -> None:
        settings = get_settings()
        self.labels = labels or settings.intent_labels
        self.model = model
        self._pipe = get_pipeline("zero-shot-classification", model)

    def classify(self, text: str) -> IntentPrediction:
        text = (text or "").strip()
        if not text:
            return IntentPrediction(label="statement", score=0.0, all_scores={})
        if self._pipe is not None:
            try:
                output = self._pipe(text, candidate_labels=self.labels, multi_label=False)
                scores = dict(zip(output["labels"], output["scores"]))
                top = max(scores.items(), key=lambda kv: kv[1])
                return IntentPrediction(
                    label=top[0],
                    score=float(top[1]),
                    all_scores={k: round(float(v), 4) for k, v in scores.items()},
                )
            except Exception:  # pragma: no cover - defensive
                pass
        return self._rule_based(text)

    def _rule_based(self, text: str) -> IntentPrediction:
        for label, pattern in _RULES:
            if pattern.search(text):
                return IntentPrediction(label=label, score=0.6, all_scores={label: 0.6})
        return IntentPrediction(label="statement", score=0.5, all_scores={"statement": 0.5})
