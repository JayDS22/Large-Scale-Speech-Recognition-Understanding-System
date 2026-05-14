"""SQLite-backed store for transcripts and NLU annotations.

A thin wrapper over SQLAlchemy core. The schema is intentionally small;
the goal is to support replay of past runs and CSV/JSONL export for
downstream evaluation, not OLTP-style multi-tenant access.
"""

from __future__ import annotations

import json
import time
import uuid
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Iterable

from sqlalchemy import (
    JSON,
    Column,
    Float,
    Integer,
    MetaData,
    String,
    Table,
    Text,
    create_engine,
    select,
)
from sqlalchemy.engine import Engine

_metadata = MetaData()

_transcripts = Table(
    "transcripts",
    _metadata,
    Column("id", String, primary_key=True),
    Column("source", String, nullable=False),
    Column("created_at", Float, nullable=False),
    Column("duration", Float, nullable=False),
    Column("language", String, nullable=True),
    Column("model", String, nullable=True),
    Column("text", Text, nullable=False),
    Column("segments", JSON, nullable=False),
    Column("nlu", JSON, nullable=True),
    Column("reference", Text, nullable=True),
    Column("wer", Float, nullable=True),
    Column("rtf", Float, nullable=True),
    Column("extra", JSON, nullable=True),
)


@dataclass
class TranscriptRecord:
    id: str = field(default_factory=lambda: uuid.uuid4().hex)
    source: str = "upload"
    created_at: float = field(default_factory=time.time)
    duration: float = 0.0
    language: str | None = None
    model: str | None = None
    text: str = ""
    segments: list[dict[str, Any]] = field(default_factory=list)
    nlu: dict[str, Any] | None = None
    reference: str | None = None
    wer: float | None = None
    rtf: float | None = None
    extra: dict[str, Any] | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class ResultStore:
    """Append-only store. Safe for single-process use; suitable for demos."""

    def __init__(self, path: Path | str) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.engine: Engine = create_engine(
            f"sqlite:///{self.path}", future=True, connect_args={"check_same_thread": False}
        )
        _metadata.create_all(self.engine)

    def add(self, record: TranscriptRecord) -> str:
        with self.engine.begin() as conn:
            conn.execute(_transcripts.insert().values(**_row(record)))
        return record.id

    def add_many(self, records: Iterable[TranscriptRecord]) -> int:
        rows = [_row(r) for r in records]
        if not rows:
            return 0
        with self.engine.begin() as conn:
            conn.execute(_transcripts.insert(), rows)
        return len(rows)

    def get(self, transcript_id: str) -> TranscriptRecord | None:
        with self.engine.begin() as conn:
            row = conn.execute(
                select(_transcripts).where(_transcripts.c.id == transcript_id)
            ).mappings().first()
        return _from_row(row) if row else None

    def list(self, limit: int = 50, offset: int = 0) -> list[TranscriptRecord]:
        stmt = (
            select(_transcripts)
            .order_by(_transcripts.c.created_at.desc())
            .limit(limit)
            .offset(offset)
        )
        with self.engine.begin() as conn:
            rows = conn.execute(stmt).mappings().all()
        return [_from_row(r) for r in rows]

    def export_jsonl(self, out_path: Path | str) -> int:
        out = Path(out_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        count = 0
        with out.open("w", encoding="utf-8") as fh, self.engine.begin() as conn:
            for row in conn.execute(select(_transcripts)).mappings():
                fh.write(json.dumps(_from_row(row).to_dict(), ensure_ascii=False) + "\n")
                count += 1
        return count


def _row(record: TranscriptRecord) -> dict[str, Any]:
    data = record.to_dict()
    return data


def _from_row(row: Any) -> TranscriptRecord:
    return TranscriptRecord(
        id=row["id"],
        source=row["source"],
        created_at=row["created_at"],
        duration=row["duration"],
        language=row["language"],
        model=row["model"],
        text=row["text"],
        segments=row["segments"] or [],
        nlu=row["nlu"],
        reference=row["reference"],
        wer=row["wer"],
        rtf=row["rtf"],
        extra=row["extra"],
    )
