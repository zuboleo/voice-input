from __future__ import annotations

import os
import shlex

from .config import Config
from .models import info as model_info, path_for, installed as model_installed
from .runtime import binary


def main() -> int:
    cfg = Config.load()
    if not cfg.model:
        print("No model selected. Configure Voice Input first.", flush=True)
        return 0
    try:
        meta = model_info(cfg.model)
    except ValueError:
        print(f"Unknown model: {cfg.model}. Run: voice-input model use <id>", flush=True)
        return 0
    model = path_for(cfg.model)
    if not model_installed(cfg.model):
        print(f"Model is not installed: {cfg.model}. Run: voice-input model install {cfg.model}", flush=True)
        return 0
    if getattr(meta, "engine", "crispasr") == "tinyasr" or (meta.backend or "").lower() == "tinyasr":
        from .tinyasr_server import main as tinyasr_main
        return tinyasr_main()
    exe = binary(cfg.backend)
    if not exe:
        print(f"Runtime is not installed for {cfg.backend}. Run: voice-input runtime install {cfg.backend}", flush=True)
        return 0

    model_backend = meta.backend or "auto"
    cmd = [str(exe)]
    if model_backend != "auto":
        cmd += ["--backend", model_backend]
    cmd += [
        "--server",
        "-m", str(model),
        "--host", "127.0.0.1",
        "--port", str(cfg.asr_port),
        "--gpu-backend", cfg.backend,
        "-t", str(cfg.threads),
        "--server-workers", "1",
        "--warmup",
    ]

    # Language constraints are deliberately NOT installed as a process-wide
    # --ask prompt. In 0.9.4 that made Qwen3-ASR return empty transcripts on
    # some clips. The daemon now sends a short per-request `ask` field and
    # automatically retries the same audio with the model's stock transcription
    # instruction if the constrained request produces no text.
    #
    # Per-model expert arguments still belong here because they configure the
    # resident runtime/model rather than one transcription request.
    if meta.extra_args:
        cmd += shlex.split(meta.extra_args)

    print("ASR server:", " ".join(shlex.quote(x) for x in cmd), flush=True)
    try:
        os.execv(str(exe), cmd)
    except OSError as e:
        print(f"ASR server failed to start: {e}", flush=True)
        return 0
