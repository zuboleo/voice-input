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
    hold_ms: int = 300
    double_ms: int = 350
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
            cfg = cls(threads=min(12, os.cpu_count() or 8))
            cfg.save()
            return cfg
        with CONFIG_FILE.open("rb") as f:
            raw = tomllib.load(f)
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

    def save(self) -> None:
        ensure_dirs()
        lines = []
        for k, v in asdict(self).items():
            if isinstance(v, str):
                vv = '"' + v.replace('\\', '\\\\').replace('"', '\\"') + '"'
            elif isinstance(v, bool):
                vv = "true" if v else "false"
            else:
                vv = str(v)
            lines.append(f"{k} = {vv}")
        CONFIG_FILE.write_text("\n".join(lines) + "\n", encoding="utf-8")
