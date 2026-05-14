PYTHON ?= python3
VENV ?= .venv
PIP := $(VENV)/bin/pip
PY := $(VENV)/bin/python

.PHONY: venv install dev test lint typecheck format serve samples evaluate batch clean docker docker-run

venv:
	$(PYTHON) -m venv $(VENV)
	$(PIP) install --upgrade pip

install: venv
	$(PIP) install -r requirements.txt
	$(PIP) install -e .

dev: venv
	$(PIP) install -r requirements-dev.txt
	$(PIP) install -e .

test:
	$(PY) -m pytest

lint:
	$(VENV)/bin/ruff check src tests

format:
	$(VENV)/bin/ruff format src tests

typecheck:
	$(VENV)/bin/mypy src

serve:
	$(PY) -m speech_understanding.cli serve --reload

samples:
	$(PY) -m speech_understanding.cli pull-samples --count 20

evaluate:
	$(PY) -m speech_understanding.cli evaluate --split validation --limit 200

batch:
	$(PY) -m speech_understanding.cli batch --limit 50 --out runs/batch.jsonl

clean:
	rm -rf $(VENV) .pytest_cache .ruff_cache .mypy_cache **/__pycache__ runs

docker:
	docker compose build

docker-run:
	docker compose up
