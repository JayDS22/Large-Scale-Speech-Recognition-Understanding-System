# Development

## Layout

```
src/speech_understanding/    main package
web/                         static front-end served at /
tests/                       offline-friendly pytest suite
scripts/                     helper scripts (benchmark, model warmup)
docs/                        architecture / api / dataset notes
```

## Local setup

```
make dev          # creates .venv, installs dev requirements, installs package -e
make test         # runs the pytest suite
make serve        # runs uvicorn with --reload
```

The default settings run with the energy-only stub transcriber when
`ASR_DUMMY=1` is set in the environment, and with rule-based NLU when
`NLU_BACKEND=rules`. Both are forced inside `tests/conftest.py` so the
test suite has no network or model dependencies.

## Running with real models

```
export ASR_DUMMY=0
export ASR_MODEL=small
export NLU_BACKEND=auto
make serve
```

The first request downloads the Whisper checkpoint into `./models/` and
caches the transformers pipelines under `~/.cache/huggingface`.

## Project conventions

- Type annotations are required at module boundaries (function signatures
  and dataclasses). Internal helpers can elide annotations when obvious.
- Ruff handles style (`make format`, `make lint`).
- No new top-level packages without updating `docs/architecture.md`.
- Heavy imports (torch, transformers, datasets) belong inside the function
  that needs them. The package import surface should remain cheap.

## Adding a new NLU annotator

1. Drop a module in `src/speech_understanding/nlu/`.
2. Expose a small dataclass for the result and a class with one method.
3. Use `nlu._backend.get_pipeline(...)` for the transformer call, and
   write a rule-based fallback in the same file.
4. Wire it into `nlu/pipeline.py` and `api/schemas.py`.
5. Add a test that exercises the rule-based path.
