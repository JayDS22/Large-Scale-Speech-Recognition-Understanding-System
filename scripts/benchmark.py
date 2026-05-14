"""Quick WER + throughput benchmark.

Streams a slice of People's Speech, transcribes it with the current model,
and prints WER/CER plus mean real-time-factor.

    PYTHONPATH=src python scripts/benchmark.py --split validation --limit 200
"""

from __future__ import annotations

import argparse
import time

from speech_understanding.data import PeoplesSpeechLoader
from speech_understanding.data.peoples_speech import aggregate_wer
from speech_understanding.pipeline import Orchestrator


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", default="validation")
    parser.add_argument("--config", default=None)
    parser.add_argument("--limit", type=int, default=100)
    args = parser.parse_args()

    loader = PeoplesSpeechLoader(config=args.config, split=args.split)
    orchestrator = Orchestrator()

    pairs: list[tuple[str, str]] = []
    durations: list[float] = []
    inference_times: list[float] = []

    start = time.perf_counter()
    for example in loader.iter_examples(limit=args.limit):
        result = orchestrator.process(
            example.audio,
            source=f"peoples_speech:{example.id}",
            reference=example.text,
            persist=False,
        )
        pairs.append((example.text, result.transcription.text))
        durations.append(result.transcription.duration)
        inference_times.append(result.transcription.inference_seconds)

    elapsed = time.perf_counter() - start
    metrics = aggregate_wer(pairs)
    total_audio = sum(durations)
    total_inference = sum(inference_times)

    print(f"clips:     {len(pairs)}")
    print(f"audio:     {total_audio:.1f}s")
    print(f"decode:    {total_inference:.1f}s (mean RTF {total_inference / max(total_audio, 1e-9):.3f})")
    print(f"wall:      {elapsed:.1f}s")
    print(f"WER:       {metrics['wer']:.4f}")
    print(f"CER:       {metrics['cer']:.4f}")


if __name__ == "__main__":
    main()
