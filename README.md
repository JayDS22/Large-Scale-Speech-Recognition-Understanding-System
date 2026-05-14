# Large-Scale Speech Recognition and Understanding System

A speech-to-meaning pipeline that combines automatic speech recognition (ASR)
with downstream natural-language understanding (NLU) for transcripts at scale.
Built around the MLCommons People's Speech dataset (30,000+ hours of supervised
English audio) for evaluation, fine-tuning, and demo samples.

The system exposes:

- a REST + WebSocket API for single-clip and streaming transcription,
- a browser UI for live microphone capture and file upload,
- a batch CLI that ingests the People's Speech dataset directly via the
  Hugging Face `datasets` library and writes transcripts and NLU annotations
  to disk or SQLite,
- evaluation utilities that compute WER / CER against People's Speech
  references.

## Pipeline

```mermaid
flowchart LR
    classDef io      fill:#1e242c,stroke:#3a4554,stroke-width:1px,color:#e6edf3
    classDef asr     fill:#1d2a3a,stroke:#58a6ff,stroke-width:1.2px,color:#e6edf3
    classDef nlu     fill:#1f2a23,stroke:#3fb950,stroke-width:1.2px,color:#e6edf3
    classDef store   fill:#2a2520,stroke:#c9a227,stroke-width:1.2px,color:#e6edf3

    DS[(MLCommons/peoples_speech<br/>streaming via datasets)]:::io
    MIC[Microphone / Upload]:::io

    MIC --> CAP[Capture<br/>asr.audio_io]:::asr
    DS  --> CAP
    CAP --> VAD[VAD<br/>energy + zero-crossing]:::asr
    VAD --> ASR[ASR<br/>faster-whisper]:::asr

    ASR --> INT[Intent<br/>bart-mnli]:::nlu
    ASR --> ENT[Entities<br/>bert-ner]:::nlu
    ASR --> SEN[Sentiment<br/>distilbert]:::nlu
    ENT --> KW[Keywords<br/>YAKE]:::nlu
    ENT --> SUM[Summary<br/>distilbart]:::nlu

    INT --> ST[(SQLite Store<br/>storage.database)]:::store
    ENT --> ST
    SEN --> ST
    KW  --> ST
    SUM --> ST

    ST --> API[REST + WebSocket<br/>FastAPI]:::io
    ST --> EVAL[WER / CER<br/>jiwer]:::io
```

> The same diagram is rendered interactively in the browser demo
> (`Pipeline` card at `/`). Each node turns blue while running, green
> when done, and red on error; clicking a node opens a panel with the
> module path, last-run timing, and a sample of that stage's output.

ASCII fallback for viewers that don't render Mermaid:

```
                          +---------+
                          | dataset |
                          +----+----+
                               |
   +----------+        +-------v-------+        +-----+        +-----+
   | mic /    +------->+   Capture     +------->+ VAD +------->+ ASR |
   | upload   |        |  asr.audio_io |        +-----+        +--+--+
   +----------+        +---------------+                          |
                                                                  |
              +-------------+-----------+------------+------------+
              v             v           v            v            v
          +-------+    +--------+   +--------+   +--------+   +--------+
          |Intent |    |Entities|   |Sentmnt |   |Keywords|   |Summary |
          |  BART |    |BERT-NER|   |DistilBT|   |  YAKE  |   |DistilBT|
          +---+---+    +---+----+   +---+----+   +---+----+   +---+----+
              |            |            |             |            |
              +-----+------+-----+------+------+------+-----+------+
                    |            |             |            |
                    v            v             v            v
                          +---------------+
                          | SQLite store  |
                          +-------+-------+
                                  |
                       +----------+----------+
                       v                     v
                +-------------+        +-----------+
                | REST + WS   |        | WER / CER |
                | FastAPI     |        |  jiwer    |
                +-------------+        +-----------+
```

## Components

| Stage | Module | Default model |
|-------|------------------------------------|------------------------------------------------|
| VAD   | `speech_understanding.asr.vad`     | energy + zero-crossing gate (silero optional)  |
| ASR   | `speech_understanding.asr.transcriber` | `openai/whisper-small` via faster-whisper  |
| Intent | `speech_understanding.nlu.intent` | zero-shot `facebook/bart-large-mnli`           |
| Entities | `speech_understanding.nlu.entities` | `dslim/bert-base-NER`                      |
| Sentiment | `speech_understanding.nlu.sentiment` | `distilbert-base-uncased-finetuned-sst-2` |
| Keywords | `speech_understanding.nlu.keywords` | YAKE                                       |
| Summary  | `speech_understanding.nlu.summarizer` | `sshleifer/distilbart-cnn-12-6`           |

Every NLU stage has a lightweight rule-based fallback so the pipeline runs
without GPU and without downloading the full transformer models.

## Quickstart

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python -m speech_understanding.cli serve
```

Open `http://localhost:8000/` in a browser. Use the **Record** button to
capture from the microphone, or drag a `.wav`/`.mp3`/`.flac`/`.ogg` file onto
the drop zone. The **Pipeline** card animates each stage as a request flows
through the system; click any node to inspect its module, runtime, and raw
output.

### Docker

```bash
docker compose up --build
```

The image bundles `ffmpeg` and downloads the default Whisper checkpoint on
first run; the cache is persisted via the `models/` volume.

## People's Speech integration

The People's Speech dataset is loaded in streaming mode (so the 30k-hour
corpus is never fully materialised on disk).

```bash
# Pull 50 random clips into samples/ for the web demo.
python -m speech_understanding.cli pull-samples --split clean --count 50

# Evaluate WER on 1,000 clips from the validation split.
python -m speech_understanding.cli evaluate --split validation --limit 1000

# Run end-to-end transcription + NLU over a slice and write JSONL.
python -m speech_understanding.cli batch \
    --split clean --limit 5000 \
    --out runs/clean_first_5k.jsonl
```

The dataset config defaults to `clean`. Other configs supported by the
loader (`dirty`, `clean_sa`, `dirty_sa`, `microset`, `test`, `validation`)
are passed through unchanged.

## Configuration

Configuration is read from environment variables (or a `.env` file at the
project root). See `.env.example` for the full list. The defaults make the
service work end-to-end on a CPU-only laptop using the smaller Whisper
checkpoint and the rule-based NLU fallbacks.

| Variable | Default | Notes |
|----------|---------|-------|
| `ASR_MODEL` | `small` | `tiny`, `base`, `small`, `medium`, `large-v3`. |
| `ASR_COMPUTE_TYPE` | `int8` | `int8`, `int8_float16`, `float16`, `float32`. |
| `NLU_BACKEND` | `auto` | `auto`, `transformers`, `rules`. |
| `STORE_PATH` | `data/su.db` | SQLite location for transcripts and NLU output. |
| `DATASET_NAME` | `MLCommons/peoples_speech` | Override only when mirroring. |
| `DATASET_CONFIG` | `clean` | People's Speech config to stream. |

## Layout

```
src/speech_understanding/
    api/            FastAPI routes + WebSocket streaming endpoint
    asr/            VAD, audio I/O, Whisper wrapper
    nlu/            Intent, entities, sentiment, keywords, summary
    pipeline/       Orchestrator that joins ASR + NLU and persists results
    storage/        SQLite-backed result store
    data/           People's Speech loader + sample exporter
    training/       Fine-tuning entrypoint (Hugging Face Trainer)
web/                Static front-end (single page)
tests/              Pytest suite, runs without network/models
scripts/            Helper scripts (benchmarks, model downloads)
```

## Tests

```bash
pip install -r requirements-dev.txt
pytest
```

The suite uses synthetic audio and the rule-based NLU backends, so it does
not download model weights or hit the network.

## License

Apache 2.0. People's Speech audio is distributed under CC-BY-SA / CC-BY-4.0
by MLCommons; redistribute fine-tuned checkpoints accordingly.
