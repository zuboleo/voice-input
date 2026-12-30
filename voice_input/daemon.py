from __future__ import annotations
import json
import re
import os
import queue
import signal
import subprocess
import sys
import tempfile
import threading
import time
import wave
from evdev import InputDevice, ecodes, list_devices
from .config import Config
from .paths import AUDIO_DIR, APP_ID, silent_unlink
from .state import write_state
from .models import info as model_info, installed as model_installed
from .runtime import lid_binary

RATE = 16000
CHANNELS = 1
MIN_CLIP_SECONDS = 0.20

class VoiceDaemon:
    def __init__(self):
        self.cfg = Config.load()
        try:
            self.trigger = getattr(ecodes, self.cfg.hotkey)
        except AttributeError:
            raise ValueError(
                f"Unknown evdev hotkey: {self.cfg.hotkey!r}. "
                "Fix the 'hotkey' value in the config file or in the GUI settings."
            )
        self.asr_url = f"http://127.0.0.1:{self.cfg.asr_port}/v1/audio/transcriptions"
        self.lock = threading.RLock()
        self.recording = False
        self.mode = None
        self.capture_proc = None
        self.capture_path = None
        self.active_devices: set[str] = set()
        self.active_devices_lock = threading.Lock()
        # One worker serializes the whole «transcribe → wl-copy → paste»
        # pipeline, so consecutive dictations never interleave.
        self.pipeline: queue.Queue = queue.Queue()
        self.worker = threading.Thread(target=self._worker, daemon=True)
        self.worker.start()
        # Clean up orphaned WAV files left behind by a previous crashed run and
        # reset a state file stuck at "processing" before announcing readiness.
        for orphan in AUDIO_DIR.glob("voice-input-*.wav"):
            try:
                orphan.unlink()
            except OSError:
                pass
        # Also resets a state file left stuck at "processing" by a crash.
        write_state("idle", detail="ready")

    def _worker(self):
        while True:
            audio_path = self.pipeline.get()
            try:
                self.transcribe_and_paste(audio_path)
            except Exception as e:
                print("pipeline worker:", e, file=sys.stderr, flush=True)

    def notify(self, text: str):
        subprocess.Popen([
            "notify-send",
            "--app-name", "Voice Input",
            "--icon", APP_ID,
            "Voice Input", text,
        ], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

    def start_capture(self, path: str):
        return subprocess.Popen([
            "ffmpeg", "-nostdin", "-hide_banner", "-loglevel", "error",
            "-f", "pulse", "-i", "default",
            "-ac", str(CHANNELS), "-ar", str(RATE), "-c:a", "pcm_s16le", "-y", path,
        ], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

    @staticmethod
    def stop_capture(proc):
        if proc is None or proc.poll() is not None:
            return
        try:
            proc.send_signal(signal.SIGINT)
            proc.wait(timeout=1.5)
            return
        except (subprocess.TimeoutExpired, ProcessLookupError):
            pass
        try:
            proc.terminate(); proc.wait(timeout=0.5); return
        except (subprocess.TimeoutExpired, ProcessLookupError):
            pass
        try:
            proc.kill(); proc.wait(timeout=0.5)
        except (subprocess.TimeoutExpired, ProcessLookupError):
            pass

    def begin(self, kind: str) -> bool:
        with self.lock:
            if self.recording:
                return False
            fd, path = tempfile.mkstemp(prefix="voice-input-", suffix=".wav", dir=str(AUDIO_DIR))
            os.close(fd)
            try:
                proc = self.start_capture(path)
            except Exception:
                silent_unlink(path)
                raise
            self.recording = True
            self.mode = kind
            self.capture_proc = proc
            self.capture_path = path
        write_state("recording", detail=self.cfg.hotkey)
        try:
            self.notify("🎤 Запись…")
        except (OSError, FileNotFoundError) as e:
            # notify-send is best-effort; a missing binary must not kill the
            # watch thread or abort the recording that already started.
            print("notify:", e, file=sys.stderr, flush=True)
        return True

    def take_capture(self):
        with self.lock:
            if not self.recording:
                return None, None
            proc, path = self.capture_proc, self.capture_path
            self.recording = False
            self.mode = self.capture_proc = self.capture_path = None
            return proc, path

    @staticmethod
    def wav_duration(path: str) -> float:
        try:
            with wave.open(path, "rb") as w:
                return w.getnframes() / float(w.getframerate()) if w.getframerate() else 0.0
        except (wave.Error, OSError):
            return 0.0

    def finish(self):
        with self.lock:
            proc, path = self.take_capture()
            if not path:
                return
            self.stop_capture(proc)
            if self.wav_duration(path) < MIN_CLIP_SECONDS:
                silent_unlink(path)
                write_state("idle", detail="ready")
                return
            write_state("processing", detail="transcribing")
            self.pipeline.put(path)

    @staticmethod
    def extract_text(payload) -> str:
        if isinstance(payload, dict):
            t = payload.get("text")
            if isinstance(t, str) and t.strip():
                return t.strip()
            tr = payload.get("transcription")
            if isinstance(tr, list):
                parts = [x.get("text", "").strip() for x in tr if isinstance(x, dict) and isinstance(x.get("text"), str)]
                if parts:
                    return " ".join(x for x in parts if x).strip()
            for key in ("data", "result", "response"):
                nested = payload.get(key)
                if isinstance(nested, dict):
                    t = VoiceDaemon.extract_text(nested)
                    if t: return t
        return ""

    @staticmethod
    def _language_request_fields(mode: str, backend: str) -> list[tuple[str, str]]:
        """Return OpenAI-transcription form fields for one request."""
        backend = (backend or "auto").lower()
        # TinyASR takes exactly one language code and has no auto mode;
        # ru-en falls back to Russian (the primary language of the pack).
        if backend == "tinyasr":
            return [("language", "ru" if mode in ("ru", "ru-en") else "en")]
        ask_backends = {
            "qwen3", "voxtral", "voxtral4b", "granite", "granite-4.1",
            "glm-asr", "ark-asr", "higgs-stt", "mimo-asr", "raon-speech",
        }
        can_ask = backend in ask_backends

        if mode == "ru-en":
            if can_ask:
                return [("ask", "Transcribe verbatim in Russian or English only. Keep Russian in Cyrillic and English words in English. Do not translate.")]
            return [("language", "auto")]
        if mode == "ru":
            fields = [("language", "ru")]
            if can_ask:
                fields.append(("ask", "Transcribe verbatim in Russian. Use Cyrillic. Do not translate."))
            return fields
        if mode == "en":
            fields = [("language", "en")]
            if can_ask:
                fields.append(("ask", "Transcribe verbatim in English. Do not translate."))
            return fields
        return []

    def _asr_request(self, audio_path: str, fields: list[tuple[str, str]]) -> tuple[str, float]:
        cmd = [
            "curl", "--silent", "--show-error", "--fail-with-body",
            "--max-time", str(self.cfg.asr_timeout),
            "-F", f"file=@{audio_path};type=audio/wav",
            "-F", "response_format=json",
        ]
        for name, value in fields:
            cmd += ["-F", f"{name}={value}"]
        cmd.append(self.asr_url)

        started = time.monotonic()
        p = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, check=False)
        elapsed = time.monotonic() - started
        if p.returncode != 0:
            raise RuntimeError("ASR request failed: " + ((p.stderr or p.stdout or "").strip()))
        raw = (p.stdout or "").strip()
        try:
            text = self.extract_text(json.loads(raw))
        except json.JSONDecodeError:
            text = raw
        return text.strip(), elapsed

    @staticmethod
    def _letters_count(text: str) -> int:
        return sum(1 for ch in text if ch.isalpha())

    def _detect_text_language(self, text: str) -> tuple[str, float]:
        """Classify the transcript with CrispASR's tiny CLD3 helper.

        CLD3 is unreliable on very short strings, so those are deliberately
        returned as unknown and never trigger a retry.
        """
        if self._letters_count(text) < 18:
            return "", 0.0
        exe = lid_binary(self.cfg.backend)
        if not exe:
            print("RU+EN LID: crispasr-lid helper is not built; skipping output-language guard", flush=True)
            return "", 0.0
        try:
            p = subprocess.run(
                [str(exe), "-m", "auto:cld3", "--quiet", "--text", text],
                stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
                check=False, timeout=8.0,
            )
        except (OSError, subprocess.TimeoutExpired) as e:
            print(f"RU+EN LID unavailable: {e}", flush=True)
            return "", 0.0
        if p.returncode != 0:
            print("RU+EN LID failed: " + ((p.stderr or p.stdout or "").strip()), flush=True)
            return "", 0.0
        first = next((line.strip() for line in (p.stdout or "").splitlines() if line.strip()), "")
        parts = first.split("\t")
        if not parts:
            return "", 0.0
        lang = parts[0].strip().lower()
        try:
            conf = float(parts[1]) if len(parts) > 1 else 0.0
        except ValueError:
            conf = 0.0
        print(f"RU+EN LID: lang={lang or 'unknown'} conf={conf:.3f}", flush=True)
        return lang, conf

    @staticmethod
    def _unexpected_mixed_language(lang: str, conf: float) -> bool:
        # Only act on confident classifications. Mixed RU+EN text normally lands
        # on either ru or en depending on which language dominates the phrase.
        return bool(lang) and lang not in {"ru", "en"} and conf >= 0.72

    def run_asr(self, audio_path: str) -> str:
        try:
            backend = (model_info(self.cfg.model).backend or "auto").lower()
        except Exception:
            backend = "auto"
        fields = self._language_request_fields(self.cfg.language, backend)
        if backend == "whisper":
            # A small user-maintained vocabulary is safer than a long instruction.
            terms = self.cfg.whisper_terms.strip()
            if terms:
                fields.append(("prompt", terms[:600]))
            fields.extend([
                ("beam_size", str(max(1, min(8, self.cfg.whisper_beam_size)))),
                ("punctuation", "true"),
            ])
        text, elapsed = self._asr_request(audio_path, fields)
        print(f"ASR {elapsed:.3f}s: {text}", flush=True)

        # A constrained prompt must never make push-to-talk unusable.
        if not text and any(name == "ask" for name, _ in fields):
            print("ASR constrained request returned empty text; retrying with default transcription prompt", flush=True)
            fallback_fields = [(name, value) for name, value in fields if name != "ask"]
            if backend == "qwen3":
                fallback_fields = []
            text, elapsed2 = self._asr_request(audio_path, fallback_fields)
            print(f"ASR fallback {elapsed2:.3f}s: {text}", flush=True)

        # Qwen3 has no native two-language whitelist: its -l switch is ignored.
        # In RU+EN mode validate the produced TEXT instead. If Qwen drifts into
        # Swedish/German/French/etc., retry the exact same WAV with Russian as
        # the primary language while still asking to preserve English terms.
        if backend == "qwen3" and self.cfg.language == "ru-en" and text:
            lang, conf = self._detect_text_language(text)
            if self._unexpected_mixed_language(lang, conf):
                print(f"RU+EN guard: rejecting unexpected language '{lang}' ({conf:.3f}); retrying", flush=True)
                retry_fields = [(
                    "ask",
                    "Transcribe verbatim. The speaker is Russian and may use English technical terms. "
                    "Write Russian in Cyrillic and keep English terms in Latin script. "
                    "Do not use any other language. Do not translate."
                )]
                retry_text, elapsed2 = self._asr_request(audio_path, retry_fields)
                print(f"ASR RU+EN retry {elapsed2:.3f}s: {retry_text}", flush=True)
                if retry_text:
                    lang2, conf2 = self._detect_text_language(retry_text)
                    if not self._unexpected_mixed_language(lang2, conf2):
                        text = retry_text
                    else:
                        print(f"RU+EN guard: retry still classified '{lang2}' ({conf2:.3f}); using Russian-safe fallback", flush=True)
                        safe_fields = [(
                            "ask",
                            "Transcribe verbatim in Russian. Use Cyrillic. Preserve clearly spoken English technical names in Latin script. Do not translate."
                        )]
                        safe_text, elapsed3 = self._asr_request(audio_path, safe_fields)
                        print(f"ASR RU-safe fallback {elapsed3:.3f}s: {safe_text}", flush=True)
                        if safe_text:
                            text = safe_text
        # Experimental second decode only when a longer result contains no
        # punctuation and has no uppercase letters at all. Never replace the
        # original if the words differ substantially or formatting is no better.
        if backend == "whisper" and self.cfg.whisper_second_pass and text:
            words = text.split()
            looks_unformatted = (len(words) >= 8 and not re.search(r"[.!?,:;…]", text)
                                 and not any(ch.isupper() for ch in text))
            if looks_unformatted:
                retry_fields = [(k, v) for k, v in fields if k != "prompt"]
                retry_fields.append(("prompt", "Это пример правильно оформленного предложения. "
                                     "В нем есть заглавные буквы, запятые и точки."))
                try:
                    refined, duration = self._asr_request(audio_path, retry_fields)
                    def normalized(t):
                        return re.sub(r"[^\w]+", "", t, flags=re.UNICODE).casefold()
                    # Only use changed punctuation/case, never different words.
                    if (normalized(refined) == normalized(text) and
                        (re.search(r"[.!?,:;…]", refined) or any(ch.isupper() for ch in refined))):
                        text = refined
                        print(f"ASR punctuation retry {duration:.3f}s: accepted", flush=True)
                    else:
                        print("ASR punctuation retry: original kept", flush=True)
                except Exception as e:
                    print(f"ASR punctuation retry failed: {e}; original kept", flush=True)
        return text.strip()

    def paste(self):
        keys = (["29:1", "47:1", "47:0", "29:0"] if self.cfg.paste_mode == "ctrl-v"
                else ["29:1", "42:1", "47:1", "47:0", "42:0", "29:0"])
        subprocess.run(["ydotool", "key", *keys], check=False, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

    def transcribe_and_paste(self, audio_path: str):
        failed = False
        try:
            text = self.run_asr(audio_path)
            if not text:
                self.notify("Речь не распознана")
                write_state("error", error="Speech was not recognized")
                failed = True
                return
            # Separate consecutive dictation fragments without inserting a newline.
            paste_text = text.rstrip() + (" " if self.cfg.append_space else "")
            subprocess.run(["wl-copy"], input=paste_text, text=True, check=True)
            print("PASTE:", text, flush=True)
            time.sleep(self.cfg.paste_delay)
            self.paste()
        except Exception as e:
            failed = True
            print(e, file=sys.stderr, flush=True)
            write_state("error", error=str(e))
            self.notify("Ошибка распознавания")
        finally:
            silent_unlink(audio_path)
            if failed:
                time.sleep(2.0)
            write_state("idle", detail="ready", clear_last_error=not failed)

    def on_down(self):
        with self.lock:
            if self.recording:
                return
        self.begin("hold")

    def on_up(self):
        with self.lock:
            cur = self.mode
        if cur == "hold":
            self.finish()

    def is_keyboard(self, d: InputDevice) -> bool:
        if "ydotool" in (d.name or "").lower():
            return False
        return self.trigger in set(d.capabilities().get(ecodes.EV_KEY, []))

    def watch(self, path: str):
        try:
            d = InputDevice(path)
            if not self.is_keyboard(d): return
            print("Listening:", path, d.name, flush=True)
            for ev in d.read_loop():
                if ev.type == ecodes.EV_KEY and ev.code == self.trigger:
                    try:
                        if ev.value == 1: self.on_down()
                        elif ev.value == 0: self.on_up()
                    except Exception as e:
                        # A failing event must not kill the watch thread; the
                        # next event keeps being processed.
                        print("event:", path, e, file=sys.stderr, flush=True)
        except OSError as e:
            print("device:", path, e, file=sys.stderr, flush=True)
        except Exception as e:
            print("device:", path, e, file=sys.stderr, flush=True)
        finally:
            with self.active_devices_lock:
                self.active_devices.discard(path)

    def run(self):
        print(f"ASR backend URL: {self.asr_url}; hotkey={self.cfg.hotkey}", flush=True)
        while True:
            try:
                current = set(list_devices())
            except Exception as e:
                print("device scan:", e, file=sys.stderr, flush=True); time.sleep(1); continue
            with self.active_devices_lock:
                self.active_devices.intersection_update(current)
            for path in current:
                with self.active_devices_lock:
                    if path in self.active_devices: continue
                try:
                    d = InputDevice(path)
                    if not self.is_keyboard(d):
                        d.close(); continue
                    d.close()
                    with self.active_devices_lock:
                        if path in self.active_devices: continue
                        self.active_devices.add(path)
                    threading.Thread(target=self.watch, args=(path,), daemon=True).start()
                except Exception:
                    with self.active_devices_lock:
                        self.active_devices.discard(path)
            time.sleep(1)

def main() -> int:
    if not model_installed(Config.load().model):
        print("No installed model selected. Configure Voice Input first.", flush=True)
        return 0
    try:
        VoiceDaemon().run()
    except ValueError as e:
        print(e, flush=True)
    return 0
