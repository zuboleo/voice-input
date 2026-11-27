# Voice Input 0.9.30

**0.9.30:** editable technical vocabulary for Whisper, optional punctuation retry, adjustable decoding beam, and a separating space after each dictation. Build version is read from `voice_input/__init__.py`.

**0.9.21:** fixes CUDA build validation. CrispASR 0.8.42 reports compiled ggml backends through `--diagnostics`, not reliably through `--version`; 0.9.20 therefore rejected a successfully built CUDA binary as `unknown`. Existing valid `build-cuda` trees are now detected without rebuilding.

**0.9.18 UI fix:** collapsed model selectors now show only `Model · Quant` on one line and no longer steal width from the row title/subtitle; expanded menus keep the full wrapped details. 0.9.18 (Fedora / GNOME)

## 0.9.18 model selector + Whisper CPU tuning

- Collapsed model selectors are compact one-line values; opened lists keep the readable two-line layout with full quantization/size/backend details.
- Machine-like custom titles such as `ggml-large-v3-turbo-q8_0` are shown as human-readable names such as **Whisper Large-v3-Turbo**.
- Runtime labels are clearer: **Compute runtime**, **CPU worker threads**, **CPU engine**, **Native CPU (recommended)** and **OpenBLAS (compatibility)**.
- Whisper gets an explicit **Whisper decoding** selector in Advanced settings: **Quality (best-of 5)** or **Fast (best-of 1)**. The quality setting remains the default so an upgrade does not silently trade away recognition quality.
- Native CPU remains the default/recommended engine; switching CPU engine still requires a clean CPU runtime rebuild.

## 0.9.13 Parakeet backend fix

Custom Parakeet GGUF files are no longer forced to the `parakeet` transducer backend by filename. Voice Input leaves their backend on `auto`, so CrispASR can inspect GGUF metadata and route pure CTC files to `fastconformer-ctc` while still handling true transducer models correctly. This fixes the restart loop seen with `parakeet-tdt-0.6b-v3.q8_0.gguf`.


## 0.9.13 model-card cleanup + custom backend detection

- Installed/Available selectors now show a readable two-line card: model name, then quant · size · backend. Raw filenames are no longer crammed into the compact combo row.
- Long names still wrap; they are never ellipsized.
- Custom Nemotron, Parakeet, Qwen3-ASR, Whisper and MOSS GGUF imports now infer the correct CrispASR backend when the user leaves backend on `auto`.
- Existing custom Parakeet/Nemotron registrations are fixed on load too, so they do not have to be removed and re-added.


## 0.9.13 readable model names

- Long model names are no longer ellipsized in Installed models, Available models, or the Hugging Face file chooser.
- Combo values wrap to multiple lines so quantization suffixes such as Q4_K, Q8_0 and F16 remain visible.
- Installed/available entries show the full filename plus size/backend on a second line.
- Repository file picker shows a clear quantization label and marks the preferred Q4_K entry as Recommended.

## 0.9.13 panel icon / quit fixes

- `Hide panel icon` now hides only the AppIndicator; it no longer terminates the tray process.
- Overview now has a **Panel icon** switch, so a hidden icon can be restored from the GUI.
- The tray context menu now has **Quit Voice Input**. It stops the voice-input, ASR and ydotool user services and exits the tray.
- CLI also has `voice-inputctl quit`.
## 0.9.9 RU+EN language guard

For Qwen3-ASR in **Russian + English** mode, Voice Input now validates the completed transcript with CrispASR's tiny CLD3 text-language detector. Russian- or English-dominant output is accepted. A confident third-language result (for example Swedish, German, or French) is rejected and the same WAV is automatically retried with Russian as the primary language while preserving English technical terms in Latin script. Very short text is never rejected because CLD3 is intentionally unreliable on tiny inputs.

The `crispasr-lid` helper is built as an additional target inside the existing CPU/CUDA build directory; this does **not** rebuild the ASR runtime. Its CLD3 model is about 440 KB and is cached by CrispASR.


Local push-to-talk speech input for Fedora GNOME.

## What is new in 0.9.9

- Fixed Runtime **Rebuild**: it now runs a clean `runtime install <backend> --rebuild`, deleting only the selected `build-cpu` or `build-cuda` directory before rebuilding.
- Rebuilding the currently active backend now restarts Voice Input services after a successful build so the new executable is actually loaded.
- **Apply** still only switches to an already-built inactive backend; **Build** builds a missing backend without deleting the other backend, models, or configuration.

- Fixes the Qwen3-ASR regression where 0.9.4 could return an empty transcript ("Speech was not recognized"). Language constraints are now sent per transcription request and automatically fall back to Qwen3's stock transcription prompt if the constrained pass returns empty text.
- Doctor's **Copy report** now uses `wl-copy` first and visibly confirms success/failure.
- Notifications identify themselves as **Voice Input** instead of `notify-send`.
- Tray menu wording changed from **Quit indicator** to **Hide panel icon**.


- Configurable single-key push-to-talk capture from the GUI.
- Recognition modes: **Russian + English**, **Russian**, and **English**.
- The mixed Russian + English mode constrains Qwen3-ASR through CrispASR's `--ask` instruction so Russian stays Cyrillic and English technical terms stay English instead of open-ended language auto-detection.
- Installed-model selector now shows only model files actually present on disk; not-yet-installed catalog entries are shown separately under Available models.
- Live monochrome AppIndicator tray icon with idle, recording, transcribing, stopped, and error states. Recording uses a subtle two-frame pulse.
- New square application icon.
- Doctor now opens a real report with tools, model/runtime state, services, keyboard permissions, tray integration, ASR health, and recent journal warnings/errors.
- Custom Hugging Face/direct GGUF models and per-model advanced CrispASR arguments remain supported.

## Fedora install / update

```bash
./install-fedora.sh
```

The script builds the RPM locally with Fedora `rpmbuild`, installs it through `dnf`, enables the AppIndicator GNOME extension when available, migrates old v8.x launchers/units, and starts the tray service.

Models and existing CrispASR builds in `~/.local/share/voice-input/` are preserved across package updates.

If your current login is not in the `input` group:

```bash
sudo usermod -aG input "$USER"
```

Then log out and back in once.

## Recognition language modes

`Russian + English` is the intended default for Russian dictation containing English technical words. Qwen3-ASR's CrispASR backend does not expose a native two-language whitelist, so Voice Input uses Qwen3's free-form transcription instruction to strongly constrain decoding to those two languages without adding a second LLM/post-processor.

`Russian` and `English` use corresponding explicit transcription instructions for Qwen3. For non-Qwen custom backends, Voice Input uses the backend language hint where supported.

## Useful CLI

```bash
voice-input status
voice-input model list
voice-inputctl model list
voice-input model install qwen3-asr-1.7b-q4k
voice-input model use qwen3-asr-1.7b-q4k
voice-input backend cpu
voice-input backend cuda
voice-input runtime list
voice-input doctor
voice-input doctor --json
voice-input logs
voice-input logs --asr
voice-input model add https://huggingface.co/OWNER/REPO --file model.gguf --backend auto
voice-input model configure MODEL_ID --backend parakeet --extra-args "--chunk-seconds 0"
```

CUDA runtime compilation requires a working NVIDIA CUDA toolkit (`nvcc`) on the host. The CPU runtime uses OpenBLAS.

## Custom models

Recognition → Add model from URL accepts a Hugging Face repository URL or a direct model-file URL. If a repository contains more than one `.gguf`/`.bin`, specify the exact repository filename.

Voice Input can download arbitrary URLs, but the local runtime can execute only model formats/backends supported by CrispASR. Backend `auto` lets CrispASR inspect compatible GGUF metadata. Advanced settings can force a backend and append raw CrispASR launch arguments.


## MOSS-Transcribe-Diarize import (0.9.9)

The official `OpenMOSS-Team/MOSS-Transcribe-Diarize` checkpoint is supported directly from the normal model manager. The built-in **MOSS-Transcribe-Diarize 0.9B Q8_0** entry downloads the original Hugging Face safetensors, runs CrispASR's `convert-moss-transcribe-diarize-to-gguf.py`, quantizes with `crispasr-quantize`, and installs the resulting GGUF under `~/.local/share/voice-input/models/`.

The same path is selected automatically when the URL `https://huggingface.co/OpenMOSS-Team/MOSS-Transcribe-Diarize` is pasted into **Add model from URL**. Source checkpoint and F16 intermediate files are removed after conversion. The isolated converter environment is kept for reuse.

### 0.9.18
- Fixed NVIDIA CUDA configure on RTX 50 / Blackwell systems: CUDA builds no longer rely on CMake `native` GPU detection. Voice Input reads compute capability from `nvidia-smi` and pins the matching real CUDA architecture (for example RTX 5060 Ti -> `120a-real`).
- The CUDA build log now records detected GPU, nvcc path and selected CMake CUDA architecture.
- CUDA configure/build is run with `CUDACXX` pinned to the discovered `nvcc` executable.
