"""Streaming WebSocket endpoint.

Protocol:
    -> client connects to /ws/stream
    -> client sends one JSON header   { "sample_rate": 16000, "encoding": "pcm16" }
    -> client sends binary PCM frames (any size)
    -> client sends text "end"        to flush and receive the final transcript

Server emits JSON messages of the form:
    { "type": "partial" | "final", "text": "...", "offset": float }
"""

from __future__ import annotations

import asyncio
import json
import logging

import numpy as np
from fastapi import FastAPI, WebSocket, WebSocketDisconnect

from ..asr.audio_io import AudioBuffer, pcm16_to_float, resample
from ..config import get_settings
from .dependencies import get_orchestrator

log = logging.getLogger(__name__)


def register_websocket(app: FastAPI) -> None:
    @app.websocket("/ws/stream")
    async def stream(ws: WebSocket) -> None:
        await ws.accept()
        try:
            header = await ws.receive_text()
            meta = json.loads(header)
            client_sr = int(meta.get("sample_rate", 16000))
            encoding = str(meta.get("encoding", "pcm16")).lower()
            if encoding != "pcm16":
                await ws.send_json({"type": "error", "message": "only pcm16 is supported"})
                await ws.close()
                return
        except (WebSocketDisconnect, json.JSONDecodeError, ValueError) as exc:
            log.warning("invalid stream header: %s", exc)
            await ws.close()
            return

        settings = get_settings()
        target_sr = settings.sample_rate
        accumulated: list[np.ndarray] = []
        bytes_received = 0
        last_emit_seconds = 0.0
        emit_every = 1.5  # seconds of audio between partials

        try:
            while True:
                message = await ws.receive()
                if "bytes" in message and message["bytes"] is not None:
                    chunk = pcm16_to_float(message["bytes"])
                    if client_sr != target_sr:
                        chunk = resample(chunk, client_sr, target_sr)
                    accumulated.append(chunk)
                    bytes_received += len(message["bytes"])
                    total_seconds = sum(len(c) for c in accumulated) / target_sr
                    if total_seconds - last_emit_seconds >= emit_every:
                        last_emit_seconds = total_seconds
                        text = await _transcribe(accumulated, target_sr)
                        await ws.send_json({"type": "partial", "text": text, "offset": total_seconds})
                elif "text" in message and message["text"] is not None:
                    if message["text"].strip().lower() == "end":
                        text = await _transcribe(accumulated, target_sr, final=True)
                        await ws.send_json(
                            {
                                "type": "final",
                                "text": text,
                                "offset": sum(len(c) for c in accumulated) / target_sr,
                            }
                        )
                        await ws.close()
                        return
        except WebSocketDisconnect:
            log.info("websocket disconnected (bytes=%d)", bytes_received)


async def _transcribe(accumulated: list[np.ndarray], sr: int, final: bool = False) -> str:
    if not accumulated:
        return ""
    samples = np.concatenate(accumulated)
    buffer = AudioBuffer(samples=samples, sample_rate=sr)
    orchestrator = get_orchestrator()
    loop = asyncio.get_running_loop()
    result = await loop.run_in_executor(None, orchestrator.transcriber.transcribe, buffer)
    return result.text
