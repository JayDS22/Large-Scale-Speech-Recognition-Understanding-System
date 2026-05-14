"""Runtime configuration loaded from environment / .env."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

PROJECT_ROOT = Path(__file__).resolve().parents[2]


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=str(PROJECT_ROOT / ".env"),
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # API
    host: str = Field(default="0.0.0.0")
    port: int = Field(default=8000)
    cors_origins: list[str] = Field(default_factory=lambda: ["*"])

    # ASR
    asr_model: str = Field(default="small")
    asr_compute_type: str = Field(default="int8")
    asr_device: str = Field(default="auto")
    asr_language: str | None = Field(default="en")
    asr_beam_size: int = Field(default=5)
    asr_vad_filter: bool = Field(default=True)
    asr_dummy: bool = Field(default=False)

    # NLU
    nlu_backend: str = Field(default="auto")  # auto | transformers | rules
    intent_labels: list[str] = Field(
        default_factory=lambda: [
            "question",
            "request",
            "complaint",
            "instruction",
            "statement",
            "greeting",
            "farewell",
        ]
    )

    # Storage / data
    store_path: Path = Field(default=PROJECT_ROOT / "data" / "su.db")
    sample_dir: Path = Field(default=PROJECT_ROOT / "samples")
    web_dir: Path = Field(default=PROJECT_ROOT / "web")
    models_dir: Path = Field(default=PROJECT_ROOT / "models")

    # Dataset
    dataset_name: str = Field(default="MLCommons/peoples_speech")
    dataset_config: str = Field(default="clean")
    dataset_streaming: bool = Field(default=True)

    # Inference
    max_audio_seconds: int = Field(default=60 * 30)
    chunk_seconds: float = Field(default=20.0)
    sample_rate: int = Field(default=16000)

    def ensure_dirs(self) -> None:
        for path in (self.store_path.parent, self.sample_dir, self.models_dir):
            path.mkdir(parents=True, exist_ok=True)


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    settings = Settings()
    settings.ensure_dirs()
    return settings
