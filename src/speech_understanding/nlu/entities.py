"""Named-entity extraction.

The transformer path uses a small BERT-NER head; the fallback runs regex
patterns plus capitalised-token heuristics so the pipeline still surfaces
something useful when models are unavailable.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from ._backend import get_pipeline

_DEFAULT_MODEL = "dslim/bert-base-NER"

_EMAIL = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}")
_URL = re.compile(r"https?://[^\s]+")
_PHONE = re.compile(r"\b(?:\+?\d{1,3}[\s-]?)?(?:\(?\d{2,4}\)?[\s-]?){2,4}\d{2,4}\b")
_NUMBER = re.compile(r"\b\d+(?:\.\d+)?\b")
_DATE = re.compile(
    r"\b("
    r"\d{4}-\d{2}-\d{2}|"
    r"\d{1,2}/\d{1,2}/\d{2,4}|"
    r"(?:jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)[a-z]*\s+\d{1,2}(?:,\s*\d{4})?"
    r")\b",
    re.IGNORECASE,
)
_MONEY = re.compile(r"(?:\$|£|€|usd|eur|gbp)\s?\d+(?:[.,]\d+)?", re.IGNORECASE)
_PROPER_NOUN = re.compile(r"\b[A-Z][a-z]+(?:\s+[A-Z][a-z]+){0,3}\b")


@dataclass
class Entity:
    text: str
    label: str
    start: int
    end: int
    score: float = 1.0

    def to_dict(self) -> dict:
        return {
            "text": self.text,
            "label": self.label,
            "start": self.start,
            "end": self.end,
            "score": round(self.score, 4),
        }


class EntityExtractor:
    def __init__(self, model: str = _DEFAULT_MODEL) -> None:
        self.model = model
        self._pipe = get_pipeline("token-classification", model, aggregation_strategy="simple")

    def extract(self, text: str) -> list[Entity]:
        text = text or ""
        if not text.strip():
            return []
        if self._pipe is not None:
            try:
                spans = self._pipe(text)
                return [
                    Entity(
                        text=str(span["word"]).strip(),
                        label=str(span["entity_group"]),
                        start=int(span["start"]),
                        end=int(span["end"]),
                        score=float(span.get("score", 1.0)),
                    )
                    for span in spans
                    if str(span.get("word", "")).strip()
                ]
            except Exception:  # pragma: no cover
                pass
        return self._rule_based(text)

    def _rule_based(self, text: str) -> list[Entity]:
        found: list[Entity] = []
        for pattern, label in (
            (_EMAIL, "EMAIL"),
            (_URL, "URL"),
            (_DATE, "DATE"),
            (_MONEY, "MONEY"),
            (_PHONE, "PHONE"),
        ):
            for m in pattern.finditer(text):
                found.append(Entity(m.group(), label, m.start(), m.end(), score=0.9))
        for m in _PROPER_NOUN.finditer(text):
            span = m.group()
            if span.lower() in {"i"}:
                continue
            found.append(Entity(span, "PROPN", m.start(), m.end(), score=0.4))
        for m in _NUMBER.finditer(text):
            found.append(Entity(m.group(), "NUMBER", m.start(), m.end(), score=0.5))
        return _dedupe(found)


def _dedupe(entities: list[Entity]) -> list[Entity]:
    """Drop entities whose spans are subsumed by a higher-scoring sibling."""

    entities.sort(key=lambda e: (e.start, -e.score, -(e.end - e.start)))
    kept: list[Entity] = []
    for ent in entities:
        if any(_overlaps(ent, k) and ent.score <= k.score for k in kept):
            continue
        kept.append(ent)
    return kept


def _overlaps(a: Entity, b: Entity) -> bool:
    return not (a.end <= b.start or b.end <= a.start)
