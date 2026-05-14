"""Pre-warm the model cache.

Useful when building immutable docker images or running on a machine with
limited network egress during inference. Reads ``ASR_MODEL`` from env to
pick the Whisper size; falls back to ``small``.
"""

from __future__ import annotations

import os
import sys


def main() -> int:
    model_name = os.environ.get("ASR_MODEL", "small")
    compute_type = os.environ.get("ASR_COMPUTE_TYPE", "int8")
    download_root = os.environ.get("MODELS_DIR", "models")

    try:
        from faster_whisper import WhisperModel
    except ImportError:
        print("faster-whisper is not installed; nothing to download.", file=sys.stderr)
        return 0

    print(f"downloading whisper={model_name} compute_type={compute_type} -> {download_root}")
    WhisperModel(model_name, device="cpu", compute_type=compute_type, download_root=download_root)
    print("ok")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
