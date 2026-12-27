from __future__ import annotations
import os
import tomllib
from dataclasses import dataclass, asdict
from .paths import CONFIG_FILE, ensure_dirs

@dataclass
class Config:
    backend: str = "cpu"
    model: str = ""
    threads: int = 12
    cpu_acceleration: str = "native"
    language: str = "ru-en"
    hotkey: str = "KEY_RIGHTALT"
    paste_mode: str = "ctrl-shift-v"
    paste_delay: float = 0.20
    whisper_terms: str = ""
    whisper_beam_size: int = 5
    whisper_second_pass: bool = False
    append_space: bool = True
    asr_port: int = 18080
    asr_timeout: int = 120
    tray_visible: bool = True

    @classmethod
    def load(cls) -> "Config":
        ensure_dirs()
        if not CONFIG_FILE.exists():
            return cls._fresh()
        try:
            with CONFIG_FILE.open("rb") as f:
                raw = tomllib.load(f)
        except (tomllib.TOMLDecodeError, UnicodeDecodeError) as exc:
            bak = CONFIG_FILE.with_name(CONFIG_FILE.name + ".bak")
            os.replace(CONFIG_FILE, bak)
            print(f"voice-input: failed to parse {CONFIG_FILE} ({exc}); "
                  f"broken file moved to {bak}, starting with defaults", flush=True)
            return cls._fresh()
        vals = {}
        for k in asdict(cls()).keys():
            if k in raw:
                vals[k] = raw[k]
        cfg = cls(**vals)
        # 0.9.3 and older used auto; our intended dictation mode was always
        # Russian speech with occasional English technical words.
        if cfg.language == "auto":
            cfg.language = "ru-en"
        if cfg.model:
            from .models import all_models
            if cfg.model not in all_models():
                cfg.model = ""
                cfg.save()
        return cfg

    @classmethod
    def _fresh(cls) -> "Config":
        cfg = cls(threads=min(12, os.cpu_count() or 8))
        cfg.save()
        return cfg

    def save(self) -> None:
        ensure_dirs()
        lines = []
        for k, v in asdict(self).items():
            if isinstance(v, str):
                vv = '"' + _escape_toml_string(v) + '"'
            elif isinstance(v, bool):
                vv = "true" if v else "false"
            else:
                vv = str(v)
            lines.append(f"{k} = {vv}")
        CONFIG_FILE.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _escape_toml_string(s: str) -> str:
    out = []
    for ch in s:
        if ch == "\\":
            out.append("\\\\")
        elif ch == '"':
            out.append('\\"')
        elif ch == "\n":
            out.append("\\n")
        elif ch == "\r":
            out.append("\\r")
        elif ch == "\t":
            out.append("\\t")
        elif ch == "\b":
            out.append("\\b")
        elif ch == "\f":
            out.append("\\f")
        elif ord(ch) < 0x20 or ord(ch) == 0x7F:
            out.append(f"\\u{ord(ch):04X}")
        else:
            out.append(ch)
    return "".join(out)
