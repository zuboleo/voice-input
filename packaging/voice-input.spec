Name:           voice-input
# Version comes from voice_input/__init__.py via build-rpm.sh --define "_version ...".
Version:        %{_version}
Release:        1%{?dist}
Summary:        Local push-to-talk speech input for GNOME
License:        MIT
URL:            https://github.com/zuboleo/voice-input
Source0:        %{name}-%{version}.tar.gz
BuildArch:      noarch

Requires:       python3
Requires:       python3-pip
Requires:       python3-gobject
Requires:       python3-evdev
Requires:       gtk4
Requires:       libadwaita
Requires:       libayatana-appindicator-gtk3
Requires:       gnome-shell-extension-appindicator
Requires:       ffmpeg-free
Requires:       wl-clipboard
Requires:       ydotool
Requires:       libnotify
Requires:       curl
Requires:       git
Requires:       cmake
Requires:       gcc-c++
Requires:       make
Requires:       openblas-devel

%description
Voice Input is a local GNOME push-to-talk utility with a configurable hotkey.
A selected ASR backend transcribes locally through a persistent CrispASR
server. CPU and NVIDIA CUDA runtimes can be selected from the CLI or GTK4 /
libadwaita GUI. Models are downloaded separately and stored in the user's data
directory.

%prep
%setup -q

%build
# Pure Python application. CrispASR is built on demand per backend on the host.

%install
rm -rf %{buildroot}
install -d %{buildroot}/usr/lib/voice-input/voice_input
install -pm0644 voice_input/*.py %{buildroot}/usr/lib/voice-input/voice_input/
install -pm0644 voice_input/tinyasr_shim.c %{buildroot}/usr/lib/voice-input/voice_input/

install -d %{buildroot}%{_bindir}
install -pm0755 voice-input %{buildroot}%{_bindir}/voice-input
install -pm0755 voice-inputctl %{buildroot}%{_bindir}/voice-inputctl
install -pm0755 voice-input-gui %{buildroot}%{_bindir}/voice-input-gui
install -pm0755 voice-input-daemon %{buildroot}%{_bindir}/voice-input-daemon
install -pm0755 voice-input-asr-server %{buildroot}%{_bindir}/voice-input-asr-server
install -pm0755 voice-input-tray %{buildroot}%{_bindir}/voice-input-tray

install -d %{buildroot}/usr/lib/systemd/user
while IFS= read -r unit; do
  case "$unit" in ''|'#'*) continue ;; esac
  install -pm0644 "data/systemd/$unit" "%{buildroot}/usr/lib/systemd/user/"
done < data/systemd/units.list

install -d %{buildroot}%{_datadir}/applications
install -pm0644 data/applications/*.desktop %{buildroot}%{_datadir}/applications/

install -d %{buildroot}%{_datadir}/icons/hicolor/scalable/apps
install -pm0644 data/icons/hicolor/scalable/apps/*.svg %{buildroot}%{_datadir}/icons/hicolor/scalable/apps/
install -d %{buildroot}%{_datadir}/icons/hicolor/scalable/status
install -pm0644 data/icons/hicolor/scalable/status/*.svg %{buildroot}%{_datadir}/icons/hicolor/scalable/status/

install -d %{buildroot}%{_datadir}/metainfo
install -pm0644 data/metainfo/*.xml %{buildroot}%{_datadir}/metainfo/

%posttrans
# Reload user units so newly installed/updated service files take effect
# without requiring a re-login. Never fail the transaction over this.
systemctl --user daemon-reload || true

%files -f packaging/files.manifest
%license LICENSE
%doc README.md

%changelog
* Sun Dec 27 2026 Voice Input contributors - 0.9.32-1
- Harden the daemon state machine: single lock for capture transitions, serialized transcription/paste queue, short press resets to idle.
- Resilient config and model registry: corrupt files move to .bak, full TOML escaping, unique temp files, registry lock for concurrent updates.
- Unknown hotkey exits cleanly instead of restarting in a loop; ASR server never loops on a missing runtime.
- GUI: runtime check cached off the GTK thread, single registry read per refresh, guarded model callbacks, switch rollback when busy.
- CLI: config set validates keys, booleans and thread bounds; tray surfaces launch errors.
- Packaging: version only from the Python package, %posttrans daemon-reload, icon cache and reinstall on same-version upgrades.

* Sun Dec 27 2026 Voice Input contributors - 0.9.31-2
- Resilient config/model registry: corrupt files are backed up instead of aborting startup.
- Daemon state machine: a failed notify or capture no longer kills the watch loop; orphan WAVs and a stuck "processing" state are cleaned at start.
- GUI/CLI: runtime detection moved off the GTK thread, one registry read per refresh, safer model callbacks and switch rollback; stricter config/model validation in the CLI.
- Packaging: version read from voice_input/__init__.py, %posttrans daemon-reload, tray enable errors surfaced in install-dev.sh, dnf reinstall on same-version rebuild.

* Fri Nov 27 2026 Voice Input contributors - 0.9.31-1
- Remove the default ASR model and built-in download catalog; preserve installed legacy models.
- Require explicit model registration and download.
- Build Fedora RPMs in GitHub Actions and publish on version tags.

* Fri Oct 30 2026 Voice Input contributors <noreply@example.invalid> - 0.9.30-1
- Add editable Whisper technical vocabulary in GUI and request prompt.
- Add optional experimental punctuation retry and configurable beam search.
- Append one separating space after dictation by default.
- Centralize version in Python package for build script.

* Mon Oct 12 2026 OpenAI <noreply@openai.com> - 0.9.21-1
- Fix CUDA validation to use CrispASR --diagnostics / ggml backends instead of unsupported --version probing.
- Preserve valid existing CUDA builds and reject only binaries that diagnostics prove are CPU-only.
- Keep static CUDA build configuration and explicit Fedora/CUDA host-compiler handling.
- Keep compact model selectors and Whisper CPU tuning from 0.9.15-0.9.20.

* Mon Oct 12 2026 OpenAI <noreply@openai.com> - 0.9.13-1
- Do not force custom Parakeet GGUF files to the transducer backend; let CrispASR auto-detect CTC vs TDT/RNNT from GGUF metadata.
- Rename the systemd service description to generic local ASR server.

* Mon Oct 12 2026 OpenAI <noreply@openai.com> - 0.9.9-1
- Integrate official OpenMOSS-Team/MOSS-Transcribe-Diarize import: download HF safetensors, convert with CrispASR's official converter, quantize to Q8_0, and register/use it from the normal model UI.
- Detect the official MOSS Hugging Face repository in Add model from URL and route it through conversion automatically instead of treating it as a direct GGUF download.

* Fri Oct 09 2026 OpenAI <noreply@openai.com> - 0.9.7-1
- Add RU+EN output language guard for Qwen3 using CrispASR CLD3 text LID; retry confident third-language drift with Russian-primary mixed-language prompts.

* Fri Oct 09 2026 Voice Input contributors <noreply@example.invalid> - 0.9.6-1
- Fix Qwen3 empty transcripts caused by the 0.9.4 process-wide language prompt. Language constraints are now per request with automatic stock-prompt fallback. Fix Doctor clipboard copying, improve notifications, and rename the tray exit item to Hide panel icon.

* Fri Oct 09 2026 Voice Input contributors <noreply@example.invalid> - 0.9.4-1
- Add configurable push-to-talk key capture, Russian/English constrained recognition profiles, live AppIndicator tray states, installed-vs-available model UI, richer diagnostics, and redesigned square app icon.

* Fri Oct 09 2026 Voice Input contributors <noreply@example.invalid> - 0.9.3-1
- Add custom Hugging Face/direct model registry, per-model advanced CrispASR arguments, and persistent header separators; simplify Maintenance UI.

* Fri Oct 09 2026 Voice Input contributors <noreply@example.invalid> - 0.9.2-1
- Fix legacy v8.x launcher/user-unit shadowing, add stable voice-inputctl, and show model download progress.

* Fri Oct 09 2026 Voice Input contributors <noreply@example.invalid> - 0.9.1-1
- Redesigned GNOME interface with split navigation sidebar, native header bars and Adwaita action buttons.
