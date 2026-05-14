# Architecture

The project is a single Python service plus a thin browser UI. The HTTP
surface is FastAPI; under the hood every request flows through the
`Orchestrator`, which is a small dataclass that wires ASR to NLU and
persists the joint result.

```
+----------+      +---------------------+      +-----------------+
| Browser  | ---> |  FastAPI            | ---> | Orchestrator    |
|  (web/)  |      |  /api/transcribe    |      |  ASR -> NLU     |
+----------+      |  /api/nlu           |      |  -> ResultStore |
                  |  /ws/stream         |      +-----------------+
                  +---------------------+              |
                                                       v
                                                +-------------+
                                                |  SQLite     |
                                                |  data/su.db |
                                                +-------------+

+--------+   stream    +-------------------------+
| HF Hub | ----------> |  PeoplesSpeechLoader    | <-- evaluation / batch CLI
+--------+             |  (datasets, streaming)  |
                       +-------------------------+
```

## Module map

| Path | Responsibility |
|------|----------------|
| `asr/audio_io.py`        | Decode + resample any audio source to mono float32 @ 16 kHz. |
| `asr/vad.py`             | Energy/zero-crossing VAD. Silero is an opt-in. |
| `asr/transcriber.py`     | Wraps faster-whisper, exposes one method + a streaming generator. |
| `nlu/*`                  | Independent annotators (intent, entities, sentiment, keywords, summary). |
| `nlu/pipeline.py`        | Fan-out wrapper that runs all annotators on a transcript. |
| `pipeline/orchestrator.py` | Joins ASR + NLU, computes optional WER, persists. |
| `pipeline/job_queue.py`  | In-process queue for the `/api/batch` endpoint. |
| `storage/database.py`    | SQLite-backed `ResultStore`. |
| `data/peoples_speech.py` | Streaming dataset iterator + sample exporter + WER aggregator. |
| `api/`                   | FastAPI app, routes, websocket, schemas. |
| `cli.py`                 | Typer CLI: `serve / transcribe / pull-samples / batch / evaluate / export`. |
| `training/fine_tune.py`  | Whisper fine-tune on People's Speech (Hugging Face Trainer). |

## Fallback strategy

The system has two deliberately layered fallbacks so that a fresh checkout
never hard-fails:

1. **ASR**. If `faster-whisper` cannot load (missing package, no internet,
   no disk space for weights) the transcriber falls back to a deterministic
   energy-based stub that still emits duration + RTF, so the orchestrator
   and the rest of the pipeline can be exercised end-to-end. Set
   `ASR_DUMMY=1` to force this path.

2. **NLU**. Each annotator tries the configured transformer first; on any
   failure (import, network, OOM) it logs a warning and routes to a
   rule-based implementation that returns plausible output. Set
   `NLU_BACKEND=rules` to skip transformer downloads entirely.

The unit tests rely on both fallbacks so that `pytest` runs offline.

## Streaming pipeline

`/ws/stream` accepts PCM16 frames from the browser's MediaRecorder /
ScriptProcessor and re-runs Whisper inference every ~1.5 seconds of audio
on the accumulated buffer. This is intentionally simple; production
streaming would use a chunked-attention decoder (e.g. wav2vec2 + CTC) and
a session-aware language model, neither of which fits in a demo.

## Persistence

SQLite was picked because it is part of the Python standard library and
zero-ops for demo deployments. The store is append-only and schema-stable;
`ResultStore.export_jsonl` dumps the whole table for downstream analytics.
For multi-process or distributed deployments, swap the engine URL to
PostgreSQL: the SQLAlchemy core schema is engine-agnostic.

## Dataset

People's Speech is loaded with `streaming=True`, so the full 30,000-hour
corpus is never materialised on disk. The loader yields rows as
`SpeechExample` objects with the audio already resampled to 16 kHz, the
sampling rate Whisper expects. The `evaluate` command pairs each
hypothesis with the dataset's reference and aggregates corpus-level WER /
CER through `jiwer`.

## Fine-tuning

`training/fine_tune.py` is a standalone Hugging Face Trainer script. It
streams the dataset, applies the Whisper feature extractor on the fly, and
checkpoints into `runs/whisper-peoples-speech/`. Once trained, point
`ASR_MODEL` at the checkpoint directory and the service will pick it up
without further code changes.
