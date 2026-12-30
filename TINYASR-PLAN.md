# TinyASR integration — investigation and plan

Branch: `feature/tinyasr`. Status: **implemented and smoke-tested** (see
"Implementation notes" at the end). Decisions taken: explicit single
language only — `ru` / `en` (no tinylid); Rust toolchain installed via
rustup into `~/.cargo` (no sudo).
Upstream: https://github.com/dkaraush/tinyasr (Rust library, Apache-2.0),
models: https://huggingface.co/TelegramMessenger/TinyASR.

## Why the GUI rejects the model today

`voice_input/models.py:263-285` (`discover_hf_files`) only accepts `.gguf` / `.bin`
files in a Hugging Face repo and raises
`No CrispASR-compatible .gguf/.bin file was found in this Hugging Face repository`
— exactly the toast in the screenshot. TinyASR ships no GGUF at all.

## What TinyASR actually is (verified against upstream `main`)

- A **Rust static library** (`cargo build --release --features c-api` →
  `target/release/libtinyasr.a`) plus C headers `include/tinyasr.h` and
  `include/tinylid.h`. **No CLI, no HTTP server, no Python bindings, no
  dependencies** (`Cargo.toml` has zero deps). The only other consumers are
  Telegram-Android and a WebAssembly demo.
- Runtime models are **INT4 Zipformer/Zapformer packs** `models/*.tzf.gz`,
  ~30–38 MiB gzipped, ~120 MiB RAM. One pack covers several languages
  (e.g. `en-ru-uk.tzf.gz` = 33.4 MiB, the natural default for this app).
- `tinyasr_load_file(asr_path, vad_path)` expects the **uncompressed** `.tzf`
  and `silero_vad.onnx` (v5/v6). The HF repo ships both gzipped, so install
  must gunzip. Optional `tinypar.tpar.gz` (700 KB) adds paragraph splitting
  for long texts via `tinyasr_set_para_file`.
- **One language per recognition**, no auto/guess. `tinyasr_file_new(m, lang,
  beam, err)`; audio is mono float 16 kHz in `[-1, 1]`. File mode:
  `tinyasr_file_push` → drain `tinyasr_file_next` (JSON array of
  `{"text","start","end"}`) → `tinyasr_file_finish`. `tinyasr_set_threads`
  controls parallelism. Library version 10, reads TZF7 files.
- Language choice is meant to be done by the companion **`tinylid`** model
  (`models/tinylid.bin.gz`, ~3.9 MiB, `tinylid_detect(m, pcm, n, "en,ru,uk",
  ...)`), which hears only Silero-VAD speech. This is the only upstream
  mechanism for "detect, then transcribe".

## Current Voice Input architecture (what stays)

- `voice_input/daemon.py` records WAV (16 kHz mono) and POSTs multipart to
  `http://127.0.0.1:<asr_port>/v1/audio/transcriptions` (`response_format=json`,
  expects `{"text": ...}`); `/health` is used by `doctor`.
- `voice_input/asr_server.py` execs the CrispASR binary with `--server -m …`.
- `voice_input/runtime.py` clones CrispASR and builds `crispasr-cli` (CPU/CUDA).
- `voice_input/models.py` registry (`ModelInfo`) + HF discovery + download
  installers (`download`, `moss-hf` precedent for a non-GGUF conversion path).

So the daemon and the HTTP contract can stay untouched; the change is a
**second ASR engine** behind the same endpoints.

## Proposed design

1. **Engine, not backend.** Add an `engine: "crispasr" | "tinyasr"` field to
   `ModelInfo` (separate from the CrispASR-specific `backend`). A TinyASR
   record gets `installer="tinyasr-hf"`, `backend="tinyasr"` for display.
   `asr_server.py` dispatches: CrispASR → current `execv` path; TinyASR →
   run a new `voice_input/tinyasr_server.py`.

2. **TinyASR runtime** (new module, mirroring `runtime.py`): clone
   `dkaraush/tinyasr` under `DATA_HOME` (e.g. `DATA_HOME/tinyasr`),
   `cargo build --release --features c-api`. Then build a small shared
   library with gcc: a thin C shim (`tinyasr_shim.c`, in-tree) linking
   `libtinyasr.a` into `libvoiceinput_tinyasr.so` exposing load/langs/
   transcribe helpers. Python loads it with `ctypes` (stdlib only).
   `services.ready()` must check "tinyasr lib built" for TinyASR models
   instead of a CrispASR binary; CPU-only (no CUDA support upstream).

3. **Resident Python server** `tinyasr_server.py`: stdlib `http.server`,
   loads the model once, serves `/health` and
   `/v1/audio/transcriptions` (multipart `file=` WAV → `wave` → int16→float32
   → `tinyasr_file_*` → `{"text": …}`), `tinyasr_set_threads(cfg.threads)`,
   beam=4 default. Request serialization: one worker, same as CrispASR
   `--server-workers 1`. The `language` form field selects the code;
   `ask`/`prompt` fields are ignored (no prompt concept in TinyASR).

4. **Model install** (`installer="tinyasr-hf"`): download the chosen
   `models/*.tzf.gz` plus `models/silero_vad.onnx.gz` (and `tinylid.bin.gz`
   when language detection is enabled, `tinypar.tpar.gz` optionally),
   gunzip into `MODELS_DIR`, `installed()` checks the decompressed `.tzf`.
   Companion files live next to the `.tzf` under a deterministic naming
   convention derived from the model id.

5. **Discovery / GUI / CLI**: `discover_hf_files` gains a TinyASR mode
   returning `*.tzf.gz` packs (38 in the repo) for `TelegramMessenger/TinyASR`
   (and any repo with `models/*.tzf.gz`); GUI picker lists packs, hides the
   CrispASR backend row for TinyASR, shows engine + language instead.
   CLI: `model add <url> --file models/en-ru-uk.tzf.gz --engine tinyasr`.

6. **Language policy — decision needed.** Options:
   - (a) Explicit single language only (`ru` / `en` / …); `ru-en` mode
     disabled for TinyASR models. Simple, upstream-faithful.
   - (b) `ru-en` → `tinylid_detect` over the pack's languages, then
     transcribe with the detected code (the header's intended flow, and the
     closest match to the current default UX). Needs the extra ~4 MiB model.
   Recommended: (b) as the target, (a) as the fallback when tinylid is
   absent. Daemon's `language=auto` handling for `backend == "tinyasr"`
   becomes "server detects" instead of CrispASR's auto.

7. **Packaging**: Fedora needs `cargo`/`rustc` (dnf `cargo` package) or
   rustup for the one-time runtime build; add `BuildRequires` in
   `packaging/voice-input.spec` and a doctor check. Runtime is built on
   demand like CrispASR, never shipped as a prebuilt binary.

## Tests

- Unit: TinyASR discovery, registry round-trip, gunzip install with mocked
  downloads, language mapping, WAV→float conversion, `tinyasr_server`
  multipart parsing with a stubbed native lib.
- Smoke (manual, needs Rust toolchain + network): build lib, install
  `en-ru-uk`, transcribe a short RU/EN clip via `curl` against the server.

## Risks / open questions

- **No Rust toolchain on this machine** (`cargo`/`rustc` absent; gcc 16.2
  present). Building needs a one-time `dnf install cargo rust` or rustup —
  permission required before installing anything.
- Version pinning: record the upstream commit used; `tinyasr_version()`
  must be 10 and TZF7 files must be used.
- `panic = "abort"` release profile: a native panic kills the server
  process (acceptable: systemd restarts it, same as CrispASR crashes).
- Static-linking `libtinyasr.a` into a `.so` needs `-lpthread -ldl -lm`;
  verify at build time. Returned JSON strings are owned by the C object —
  copy them in the shim immediately.
- `crispasr-lid` RU+EN text guard in the daemon is CrispASR-specific; for
  TinyASR the guard should be skipped (tinylid already decided the language).

## Implementation notes (done)

- `models.py`: `ModelInfo.engine` (`crispasr`/`tinyasr`), `discover_tinyasr_files`
  (`models/*.tzf.gz`), `installer="tinyasr-hf"` downloads the `.tzf.gz` pack
  plus `silero_vad.onnx.gz` and gunzips both; `installed()` requires the VAD.
- `tinyasr_runtime.py` + `tinyasr_shim.c`: clone upstream, `cargo build
  --release --features c-api`, gcc links `libtinyasr.a` into
  `libvoiceinput_tinyasr.so` (ctypes). `runtime install tinyasr`.
- `tinyasr_server.py`: stdlib HTTP server with the same
  `/health` + `/v1/audio/transcriptions` contract; daemon sends
  `language=ru|en` only (ru-en maps to ru); `asr_server.py` dispatches by
  engine. `services.ready()` checks the TinyASR runtime for TinyASR models;
  `model use` builds it on demand.
- **Session API, not file API**: in smoke tests `tinyasr_file_*` returned no
  pieces for short synthetic clips while `tinyasr_session_*` (commit events)
  worked, so the shim uses the session API in 0.5 s chunks.
- Smoke (isolated XDG dirs): real `en-ru-uk` install (37 MiB `.tzf` + 2.2 MiB
  VAD), shim build, health + transcription via curl. Real human Russian
  (Wikimedia recording) recognized cleanly through the HTTP server:
  "Русский язык — это один из восточнославянских языков, национальный язык
  русского народа. …". Synthetic espeak Russian is too poor for the model
  (mostly no words), English espeak is partially recognized — a voice-quality
  artifact, not plumbing. Silence → empty text; `language=uk`/`auto` → 400.
- Tests: `tests/test_tinyasr.py` (registry, discovery, install, language
  mapping, multipart/WAV helpers). Full suite passes.
