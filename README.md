# Voice Input

Local push-to-talk speech input for Fedora GNOME, powered by [CrispASR](https://github.com/CrispStrobe/CrispASR).

Hold a configurable hotkey to record, release it to transcribe, and paste the result into the focused application. Speech recognition runs locally with a CPU or NVIDIA CUDA runtime. No default ASR model is bundled or downloaded.

## Install on Fedora

Download the latest `.noarch.rpm` from [GitHub Releases](https://github.com/zuboleo/voice-input/releases) and install it using DNF:

```bash
sudo dnf install ./voice-input-0.9.31-1.fc44.noarch.rpm
```

Use the actual filename of the downloaded package. The current build targets Fedora 44; other versions and distributions are not yet verified.

Keyboard access requires membership in the input group:

```bash
sudo usermod -aG input "$USER"
```

Log out and back in. Enable the GNOME AppIndicator extension if you want a panel icon. Open **Voice Input** from GNOME Applications, or run `voice-input-gui`.

## First-time setup

1. In the runtime settings, build the CPU or CUDA backend. CUDA requires a working NVIDIA driver and CUDA toolkit including `nvcc`.
2. In **Recognition → Add model from URL**, enter a Hugging Face model repository or direct model file URL. Choose a compatible GGUF or Whisper GGML file. TinyASR packs (`TelegramMessenger/TinyASR`, `*.tzf.gz`) are also supported: pick a language pack, then build the TinyASR runtime (`voice-inputctl runtime install tinyasr`, requires the Rust toolchain). TinyASR models use an explicit single language (`ru` or `en`).
3. Register the model, then explicitly choose **Install** to download and select it.
4. Configure the language and push-to-talk key in the application. Start the service once an installed model and runtime are available.

Registration does not download model weights. The app does not populate a recommended-model catalog on fresh installs. Only models supported by the installed CrispASR runtime can be used. The original MOSS-Transcribe-Diarize checkpoint is also supported through the existing conversion path.

Models, runtime builds and configuration are stored in the user's XDG data and configuration directories (normally `~/.local/share/voice-input/` and `~/.config/voice-input/`). Existing custom models and installed legacy catalog models are preserved when updating from 0.9.30. Legacy catalog entries that were never installed are not retained.

The optional Qwen3 RU+EN language guard uses CrispASR's small CLD3 text-language detector, which CrispASR may cache when that feature is used.

## CLI

```bash
voice-inputctl setup --backend cpu
voice-inputctl model add https://huggingface.co/OWNER/REPO --file model.gguf
voice-inputctl model list
voice-inputctl model install MODEL_ID
voice-inputctl model use MODEL_ID --no-download
voice-inputctl status
voice-inputctl doctor
voice-inputctl logs --asr
```

Replace `MODEL_ID` with the ID returned by the add command. Setup without an explicit model does not download ASR weights. Use `--backend cuda` for NVIDIA CUDA instead of CPU. Additional CrispASR arguments can be configured per model.

When migrating from an older local installation with shadowing launchers or user units, run `voice-inputctl migrate-legacy`. This command preserves model and runtime files.

## Development and releases

```bash
python3 -m unittest discover -s tests -v
sudo dnf install rpm-build redhat-rpm-config
./build-rpm.sh
```

The RPM workflow runs tests and builds packages on Fedora 44 for pushes to main, pull requests, and manual runs. The binary RPM, source RPM and SHA256 checksums are uploaded to Actions artifacts. A version tag matching `voice_input/__init__.py` (for example `0.9.31`) triggers publication to GitHub Releases after the build succeeds.

To install from a source checkout, use `./install-fedora.sh`. Debian packaging is not currently supported.

## License

MIT. CrispASR and the independently downloaded models have their own licenses; check each upstream project before redistribution.
