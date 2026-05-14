"""Keyword extraction (YAKE with a frequency fallback)."""

from __future__ import annotations

import re
from collections import Counter
from dataclasses import dataclass

_STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "be", "but", "by", "for", "from",
    "had", "has", "have", "he", "her", "him", "his", "i", "in", "is", "it",
    "its", "of", "on", "or", "so", "that", "the", "this", "to", "was", "we",
    "were", "will", "with", "you", "your", "they", "them", "their", "what",
    "when", "where", "which", "who", "why", "how", "if", "than", "then",
    "there", "those", "these", "do", "does", "did", "not", "no", "yes",
}


@dataclass
class Keyword:
    text: str
    score: float

    def to_dict(self) -> dict:
        return {"text": self.text, "score": round(self.score, 4)}


class KeywordExtractor:
    """Top-n keyphrase extraction over a transcript."""

    def __init__(self, n: int = 10, ngram: int = 2) -> None:
        self.n = n
        self.ngram = ngram
        self._yake = self._init_yake()

    def _init_yake(self):
        try:
            import yake

            return yake.KeywordExtractor(lan="en", n=self.ngram, top=self.n)
        except ImportError:
            return None

    def extract(self, text: str) -> list[Keyword]:
        text = (text or "").strip()
        if not text:
            return []
        if self._yake is not None:
            try:
                # YAKE returns (keyword, score) where lower = better; invert for UI.
                pairs = self._yake.extract_keywords(text)
                if pairs:
                    max_score = max(s for _, s in pairs) or 1.0
                    return [
                        Keyword(text=str(k), score=round(1.0 - s / max_score, 4))
                        for k, s in pairs[: self.n]
                    ]
            except Exception:  # pragma: no cover
                pass
        return self._frequency_keywords(text)

    def _frequency_keywords(self, text: str) -> list[Keyword]:
        tokens = [t.lower() for t in re.findall(r"[A-Za-z][A-Za-z'-]+", text)]
        tokens = [t for t in tokens if t not in _STOPWORDS and len(t) > 2]
        if not tokens:
            return []
        unigrams = Counter(tokens)
        bigrams = Counter(zip(tokens, tokens[1:]))
        ranked: list[tuple[str, int]] = []
        ranked.extend((f"{a} {b}", c * 2) for (a, b), c in bigrams.most_common(self.n))
        ranked.extend((t, c) for t, c in unigrams.most_common(self.n))
        ranked.sort(key=lambda kv: -kv[1])
        max_count = ranked[0][1]
        seen: set[str] = set()
        out: list[Keyword] = []
        for term, count in ranked:
            if term in seen:
                continue
            seen.add(term)
            out.append(Keyword(text=term, score=round(count / max_count, 4)))
            if len(out) >= self.n:
                break
        return out
