# HTTP API

OpenAPI docs are served at `/docs` when the service is running.

## Endpoints

### `GET /api/health`

Returns service status and the active configuration.

```json
{
  "status": "ok",
  "asr_model": "small",
  "nlu_backend": "auto",
  "dataset": "MLCommons/peoples_speech",
  "dataset_config": "clean",
  "version": "0.1.0"
}
```

### `POST /api/transcribe`

Multipart upload. Returns the full pipeline output.

```
curl -F 'audio=@clip.wav' -F 'reference=hello world' http://localhost:8000/api/transcribe
```

Response shape:

```json
{
  "id": "...",
  "source": "clip.wav",
  "transcription": {
    "text": "hello world",
    "language": "en",
    "duration": 1.2,
    "inference_seconds": 0.31,
    "rtf": 0.258,
    "model": "small",
    "segments": [{ "start": 0.0, "end": 1.2, "text": "hello world" }]
  },
  "nlu": {
    "intent": { "label": "statement", "score": 0.5, "all_scores": { } },
    "sentiment": { "label": "NEUTRAL", "score": 0.5 },
    "entities": [],
    "keywords": [],
    "summary": "hello world"
  },
  "wer": 0.0
}
```

### `POST /api/nlu`

Runs only the NLU pipeline (no audio decoding).

```json
POST { "text": "Book a flight to Berlin on May 14th for under $400." }
```

### `GET /api/transcripts`

Recent transcripts from the SQLite store. Query params: `limit`, `offset`.

### `GET /api/transcripts/{id}`

Full record for a given transcript ID.

### `POST /api/batch`

Same payload as `/api/transcribe` but returns a job ID; processing happens
in the background.

```json
{ "job_id": "abc123..." }
```

### `GET /api/jobs/{id}`

Poll the job status. Status transitions: `pending` -> `running` ->
`done` | `failed`.

## WebSocket: `/ws/stream`

1. Client opens the socket and sends a single JSON text frame:

   ```json
   { "sample_rate": 16000, "encoding": "pcm16" }
   ```

2. Client sends binary PCM16 little-endian frames of any size.

3. Server emits JSON `{ "type": "partial", "text": "...", "offset": <s> }`
   roughly every 1.5 seconds of received audio.

4. Client sends text `end` to flush; server replies with a final
   `{ "type": "final", ... }` message and closes the socket.
