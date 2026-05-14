"""Abstractive summarisation with an extractive fallback (TextRank-lite)."""

from __future__ import annotations

import re
from collections import Counter

from ._backend import get_pipeline
from .keywords import _STOPWORDS

_DEFAULT_MODEL = "sshleifer/distilbart-cnn-12-6"


class Summarizer:
    def __init__(self, model: str = _DEFAULT_MODEL, max_length: int = 130) -> None:
        self.model = model
        self.max_length = max_length
        self._pipe = get_pipeline("summarization", model)

    def summarize(self, text: str) -> str:
        text = (text or "").strip()
        if not text:
            return ""
        word_count = len(text.split())
        if word_count < 30:
            return text
        if self._pipe is not None:
            try:
                truncated = " ".join(text.split()[:1024])
                output = self._pipe(
                    truncated,
                    max_length=self.max_length,
                    min_length=min(30, self.max_length // 2),
                    do_sample=False,
                )[0]["summary_text"]
                return str(output).strip()
            except Exception:  # pragma: no cover
                pass
        return self._extractive(text)

    def _extractive(self, text: str) -> str:
        sentences = _split_sentences(text)
        if len(sentences) <= 2:
            return text
        words = [w.lower() for w in re.findall(r"[A-Za-z][A-Za-z'-]+", text) if w.lower() not in _STOPWORDS]
        freq = Counter(words)
        if not freq:
            return sentences[0]
        max_freq = freq.most_common(1)[0][1]
        for w in freq:
            freq[w] /= max_freq
        scored = []
        for idx, sent in enumerate(sentences):
            tokens = [t.lower() for t in re.findall(r"[A-Za-z][A-Za-z'-]+", sent)]
            score = sum(freq.get(t, 0.0) for t in tokens)
            # Slight bias to earlier sentences (lead bias).
            score *= 1.0 / (1.0 + 0.05 * idx)
            scored.append((idx, score, sent))
        target = max(1, min(3, len(sentences) // 4))
        top = sorted(scored, key=lambda s: -s[1])[:target]
        top.sort(key=lambda s: s[0])
        return " ".join(s for _, _, s in top)


def _split_sentences(text: str) -> list[str]:
    parts = re.split(r"(?<=[.!?])\s+", text.strip())
    return [p.strip() for p in parts if p.strip()]
