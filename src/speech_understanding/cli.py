"""Command-line interface.

    python -m speech_understanding.cli serve
    python -m speech_understanding.cli pull-samples
    python -m speech_understanding.cli batch --split clean --limit 100
    python -m speech_understanding.cli evaluate --split validation --limit 500
    python -m speech_understanding.cli transcribe path/to/clip.wav
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Optional

import typer
from rich.console import Console
from rich.progress import Progress, SpinnerColumn, TextColumn, TimeElapsedColumn
from rich.table import Table

from .asr.audio_io import load_audio
from .config import get_settings
from .data import PeoplesSpeechLoader
from .pipeline import Orchestrator

app = typer.Typer(add_completion=False, no_args_is_help=True)
console = Console()


def _configure_logging(verbose: bool) -> None:
    level = logging.DEBUG if verbose else logging.INFO
    logging.basicConfig(
        level=level,
        format="%(asctime)s %(levelname)-7s %(name)s :: %(message)s",
    )


@app.callback()
def main(verbose: bool = typer.Option(False, "--verbose", "-v", help="Enable debug logging.")) -> None:
    _configure_logging(verbose)


@app.command()
def serve(
    host: str = typer.Option(None, help="Bind host. Defaults to settings."),
    port: int = typer.Option(None, help="Bind port. Defaults to settings."),
    reload: bool = typer.Option(False, help="Enable hot-reload (development)."),
) -> None:
    """Run the FastAPI server."""

    import uvicorn

    settings = get_settings()
    uvicorn.run(
        "speech_understanding.main:app",
        host=host or settings.host,
        port=port or settings.port,
        reload=reload,
        log_level="info",
    )


@app.command("pull-samples")
def pull_samples(
    split: str = typer.Option("train", help="Dataset split: train / validation / test."),
    config: Optional[str] = typer.Option(None, help="Dataset config; defaults to settings.dataset_config."),
    count: int = typer.Option(20, help="Number of clips to export."),
    out: Path = typer.Option(None, help="Output directory; defaults to settings.sample_dir."),
) -> None:
    """Download a slice of People's Speech and write WAV + transcript pairs."""

    settings = get_settings()
    out_dir = out or settings.sample_dir
    loader = PeoplesSpeechLoader(config=config, split=split)
    with Progress(
        SpinnerColumn(),
        TextColumn("[progress.description]{task.description}"),
        TimeElapsedColumn(),
        console=console,
    ) as progress:
        task = progress.add_task(f"exporting {count} clips to {out_dir}", total=None)
        paths = loader.export_samples(out_dir, count=count)
        progress.update(task, completed=count, total=count)
    console.print(f"wrote {len(paths)} clips")


@app.command()
def transcribe(
    path: Path = typer.Argument(..., exists=True, readable=True, help="Audio file to transcribe."),
    persist: bool = typer.Option(True, help="Persist the result to the SQLite store."),
    reference: Optional[str] = typer.Option(None, help="Reference text for WER computation."),
    json_output: bool = typer.Option(False, "--json", help="Emit raw JSON instead of a table."),
) -> None:
    """Run the full pipeline on a local audio file."""

    settings = get_settings()
    buffer = load_audio(path, target_sr=settings.sample_rate)
    orchestrator = Orchestrator()
    result = orchestrator.process(buffer, source=str(path), persist=persist, reference=reference)
    if json_output:
        typer.echo(json.dumps(result.to_dict(), indent=2, ensure_ascii=False))
        return
    _render_result(result)


@app.command()
def batch(
    split: str = typer.Option("train"),
    config: Optional[str] = typer.Option(None),
    limit: int = typer.Option(100),
    out: Path = typer.Option(Path("runs") / "batch.jsonl", help="Output JSONL path."),
) -> None:
    """Stream the dataset and write per-clip transcription + NLU as JSONL."""

    out.parent.mkdir(parents=True, exist_ok=True)
    loader = PeoplesSpeechLoader(config=config, split=split)
    orchestrator = Orchestrator()
    written = 0
    with out.open("w", encoding="utf-8") as fh, Progress(
        SpinnerColumn(),
        TextColumn("[progress.description]{task.description}"),
        TimeElapsedColumn(),
        console=console,
    ) as progress:
        task = progress.add_task("processing", total=limit)
        for example in loader.iter_examples(limit=limit):
            result = orchestrator.process(
                example.audio,
                source=f"peoples_speech:{example.id}",
                reference=example.text,
                persist=False,
            )
            fh.write(json.dumps(result.to_dict(), ensure_ascii=False) + "\n")
            written += 1
            progress.advance(task)
    console.print(f"wrote {written} records to {out}")


@app.command()
def evaluate(
    split: str = typer.Option("validation"),
    config: Optional[str] = typer.Option(None),
    limit: int = typer.Option(500),
) -> None:
    """Compute WER/CER against the dataset references."""

    from .data.peoples_speech import aggregate_wer

    loader = PeoplesSpeechLoader(config=config, split=split)
    orchestrator = Orchestrator()
    pairs: list[tuple[str, str]] = []
    with Progress(
        SpinnerColumn(),
        TextColumn("[progress.description]{task.description}"),
        TimeElapsedColumn(),
        console=console,
    ) as progress:
        task = progress.add_task("decoding", total=limit)
        for example in loader.iter_examples(limit=limit):
            result = orchestrator.process(
                example.audio,
                source=f"peoples_speech:{example.id}",
                reference=example.text,
                persist=False,
            )
            pairs.append((example.text, result.transcription.text))
            progress.advance(task)
    metrics = aggregate_wer(pairs)

    table = Table(title=f"WER on {split} (n={metrics['count']})")
    table.add_column("metric")
    table.add_column("value")
    table.add_row("WER", f"{metrics['wer']:.4f}")
    table.add_row("CER", f"{metrics['cer']:.4f}")
    console.print(table)


@app.command()
def export(
    out: Path = typer.Option(Path("runs") / "transcripts.jsonl"),
) -> None:
    """Export the SQLite store to JSONL."""

    from .storage import ResultStore

    store = ResultStore(get_settings().store_path)
    count = store.export_jsonl(out)
    console.print(f"wrote {count} records to {out}")


def _render_result(result) -> None:
    record = result.record
    table = Table(title=f"Transcript {record.id[:8]}")
    table.add_column("field")
    table.add_column("value")
    table.add_row("duration", f"{record.duration:.2f}s")
    table.add_row("rtf", f"{record.rtf:.3f}" if record.rtf else "n/a")
    table.add_row("language", record.language or "n/a")
    table.add_row("intent", result.nlu.intent.label)
    table.add_row("sentiment", result.nlu.sentiment.label)
    if record.wer is not None:
        table.add_row("WER", f"{record.wer:.4f}")
    console.print(table)
    console.print()
    console.print(f"[bold]text[/bold]: {record.text or '<empty>'}")
    if result.nlu.summary:
        console.print()
        console.print(f"[bold]summary[/bold]: {result.nlu.summary}")
    if result.nlu.entities:
        console.print()
        console.print("[bold]entities[/bold]:")
        for ent in result.nlu.entities[:20]:
            console.print(f"  - {ent.label}: {ent.text}")


if __name__ == "__main__":
    app()
