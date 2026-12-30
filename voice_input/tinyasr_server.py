from __future__ import annotations

import array
import ctypes
import json
import threading
import wave
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from .config import Config
from .models import info as model_info, installed as model_installed, path_for, tinyasr_vad_path
from . import tinyasr_runtime


def parse_multipart(body: bytes, boundary: str) -> tuple[dict[str, str], bytes | None]:
    """Minimal multipart/form-data parser for the daemon's curl uploads."""
    fields: dict[str, str] = {}
    file_bytes: bytes | None = None
    delimiter = b"--" + boundary.encode()
    for part in body.split(delimiter):
        part = part.strip(b"\r\n")
        if not part or part == b"--":
            continue
        header, sep, content = part.partition(b"\r\n\r\n")
        if not sep:
            continue
        content = content.rstrip(b"\r\n")
        if content.endswith(b"--"):
            content = content[:-2]
        name = None
        is_file = False
        for line in header.split(b"\r\n"):
            if line.lower().startswith(b"content-disposition:"):
                for token in line.split(b";"):
                    token = token.strip()
                    if token.lower().startswith(b'name="') and token.endswith(b'"'):
                        name = token[6:-1].decode("utf-8", "replace")
                    if token.lower().startswith(b'filename='):
                        is_file = True
        if name is None:
            continue
        if is_file or name == "file":
            file_bytes = content
        else:
            fields[name] = content.decode("utf-8", "replace")
    return fields, file_bytes


def wav_to_pcm(data: bytes) -> list[float]:
    """Decode a WAV into mono 16 kHz float samples in [-1, 1]."""
    import io

    with wave.open(io.BytesIO(data), "rb") as w:
        channels = w.getnchannels()
        width = w.getsampwidth()
        rate = w.getframerate()
        frames = w.readframes(w.getnframes())
    if width != 2:
        raise ValueError(f"Unsupported WAV sample width: {width}")
    raw = array.array("h")
    raw.frombytes(frames)
    samples: list[float] = []
    if channels == 1:
        samples = [v / 32768.0 for v in raw]
    else:
        # Keep the first channel; the daemon always records mono.
        samples = [raw[i] / 32768.0 for i in range(0, len(raw), channels)]
    if rate != 16000:
        if rate <= 0 or not samples:
            return samples
        step = rate / 16000.0
        out: list[float] = []
        idx = 0.0
        while idx < len(samples):
            out.append(samples[int(idx)])
            idx += step
        samples = out
    return samples


class TinyAsrEngine:
    """Resident TinyASR model behind the same HTTP contract as CrispASR."""

    def __init__(self, model_path: Path, vad_path: Path, threads: int, beam: int = 4):
        self._lib = ctypes.CDLL(str(tinyasr_runtime.shim_path()))
        lib = self._lib
        lib.vi_tinyasr_load.restype = ctypes.c_void_p
        lib.vi_tinyasr_load.argtypes = [ctypes.c_char_p, ctypes.c_char_p, ctypes.c_char_p, ctypes.c_size_t]
        lib.vi_tinyasr_free.argtypes = [ctypes.c_void_p]
        lib.vi_tinyasr_lang_count.restype = ctypes.c_uint32
        lib.vi_tinyasr_lang_count.argtypes = [ctypes.c_void_p]
        lib.vi_tinyasr_lang.restype = ctypes.c_char_p
        lib.vi_tinyasr_lang.argtypes = [ctypes.c_void_p, ctypes.c_uint32]
        lib.vi_tinyasr_set_threads.argtypes = [ctypes.c_void_p, ctypes.c_uint32]
        lib.vi_tinyasr_transcribe.restype = ctypes.c_void_p
        lib.vi_tinyasr_transcribe.argtypes = [
            ctypes.c_void_p, ctypes.c_char_p, ctypes.c_uint32,
            ctypes.POINTER(ctypes.c_float), ctypes.c_size_t,
            ctypes.c_char_p, ctypes.c_size_t,
        ]
        lib.vi_tinyasr_free_string.argtypes = [ctypes.c_void_p]
        err = ctypes.create_string_buffer(512)
        self._handle = lib.vi_tinyasr_load(
            str(model_path).encode(), str(vad_path).encode(), err, len(err))
        if not self._handle:
            raise RuntimeError(err.value.decode("utf-8", "replace") or "TinyASR model load failed")
        lib.vi_tinyasr_set_threads(self._handle, max(1, threads))
        self._beam = beam
        self.languages = [
            (lib.vi_tinyasr_lang(self._handle, i) or b"").decode()
            for i in range(lib.vi_tinyasr_lang_count(self._handle))
        ]
        self._lock = threading.Lock()

    def close(self) -> None:
        if self._handle:
            self._lib.vi_tinyasr_free(self._handle)
            self._handle = None

    def transcribe(self, pcm: list[float], language: str) -> str:
        if language not in self.languages:
            raise ValueError(
                f"Language {language!r} is not supported by this model "
                f"(available: {', '.join(self.languages)})")
        if not pcm:
            return ""
        arr = (ctypes.c_float * len(pcm))(*pcm)
        err = ctypes.create_string_buffer(512)
        with self._lock:
            ptr = self._lib.vi_tinyasr_transcribe(
                self._handle, language.encode(), self._beam,
                arr, len(pcm), err, len(err))
        if not ptr:
            raise RuntimeError(err.value.decode("utf-8", "replace") or "TinyASR transcription failed")
        try:
            raw = ctypes.cast(ptr, ctypes.c_char_p).value.decode("utf-8", "replace")
        finally:
            self._lib.vi_tinyasr_free_string(ptr)
        pieces = json.loads(raw)
        return " ".join(p for p in pieces if p).strip()


def _make_handler(engine: TinyAsrEngine):
    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, *args):  # keep the journal quiet
            pass

        def _send_json(self, status: int, payload: dict) -> None:
            body = json.dumps(payload, ensure_ascii=False).encode()
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):  # noqa: N802
            if self.path == "/health":
                self._send_json(200, {"status": "ok", "engine": "tinyasr",
                                      "languages": engine.languages})
            else:
                self._send_json(404, {"error": "not found"})

        def do_POST(self):  # noqa: N802
            if self.path != "/v1/audio/transcriptions":
                self._send_json(404, {"error": "not found"})
                return
            length = int(self.headers.get("Content-Length") or 0)
            body = self.rfile.read(length) if length else b""
            ctype = self.headers.get("Content-Type", "")
            boundary = ""
            for token in ctype.split(";"):
                token = token.strip()
                if token.lower().startswith("boundary="):
                    boundary = token[len("boundary="):].strip('"')
            if not boundary:
                self._send_json(400, {"error": "multipart boundary missing"})
                return
            fields, file_bytes = parse_multipart(body, boundary)
            if not file_bytes:
                self._send_json(400, {"error": "audio file missing"})
                return
            language = (fields.get("language") or "").strip()
            if language not in ("ru", "en"):
                self._send_json(400, {
                    "error": "TinyASR requires an explicit language: ru or en"})
                return
            try:
                pcm = wav_to_pcm(file_bytes)
                text = engine.transcribe(pcm, language)
            except Exception as e:
                self._send_json(500, {"error": str(e)})
                return
            self._send_json(200, {"text": text})

    return Handler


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
    if not model_installed(cfg.model):
        print(f"Model is not installed: {cfg.model}. Run: voice-input model install {cfg.model}", flush=True)
        return 0
    if not tinyasr_runtime.installed():
        print("TinyASR runtime is not installed. Run: voice-input runtime install tinyasr", flush=True)
        return 0
    try:
        engine = TinyAsrEngine(path_for(cfg.model), tinyasr_vad_path(cfg.model), cfg.threads)
    except Exception as e:
        print(f"TinyASR server failed to load model: {e}", flush=True)
        return 0
    print(f"TinyASR server: {meta.title} languages={engine.languages} on 127.0.0.1:{cfg.asr_port}", flush=True)
    server = ThreadingHTTPServer(("127.0.0.1", cfg.asr_port), _make_handler(engine))
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        engine.close()
    return 0
