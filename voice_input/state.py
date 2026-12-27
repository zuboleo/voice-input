from __future__ import annotations

import json
import os
import tempfile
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
    fd, tmp_name = tempfile.mkstemp(prefix=STATE_FILE.name + ".", suffix=".json.tmp", dir=str(STATE_DIR))
    tmp = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write(json.dumps(payload, ensure_ascii=False) + "\n")
        os.replace(tmp, STATE_FILE)
    except OSError:
        tmp.unlink(missing_ok=True)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise


def read_state() -> dict:
    return _read_raw()
