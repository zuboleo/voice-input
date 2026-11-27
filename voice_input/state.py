from __future__ import annotations

import json
import os
import time
from pathlib import Path

from .paths import STATE_DIR, STATE_FILE, ensure_dirs


def _read_raw() -> dict:
    try:
        raw = json.loads(STATE_FILE.read_text(encoding="utf-8"))
        return raw if isinstance(raw, dict) else {}
    except (OSError, json.JSONDecodeError):
        return {}


def write_state(
    status: str,
    *,
    detail: str = "",
    error: str = "",
    clear_last_error: bool = False,
) -> None:
    ensure_dirs()
    STATE_DIR.mkdir(parents=True, exist_ok=True)
    previous = _read_raw()
    now = time.time()
    last_error = previous.get("last_error", "")
    last_error_at = previous.get("last_error_at", 0.0)
    if error:
        last_error = error
        last_error_at = now
    elif clear_last_error:
        last_error = ""
        last_error_at = 0.0

    payload = {
        "status": status,
        "detail": detail,
        "error": error,
        "updated_at": now,
        "last_error": last_error,
        "last_error_at": last_error_at,
    }
    tmp = STATE_FILE.with_suffix(".json.tmp")
    try:
        tmp.write_text(json.dumps(payload, ensure_ascii=False) + "\n", encoding="utf-8")
        os.replace(tmp, STATE_FILE)
    except OSError:
        pass


def read_state() -> dict:
    return _read_raw()
