#!/usr/bin/env bash
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
echo "Developer install; RPM is preferred for normal use."
sudo install -d /usr/lib/voice-input/voice_input /usr/lib/systemd/user /usr/share/applications /usr/share/icons/hicolor/scalable/apps /usr/share/icons/hicolor/scalable/status /usr/share/metainfo
sudo install -m644 "$HERE"/voice_input/*.py /usr/lib/voice-input/voice_input/
sudo install -m755 "$HERE"/voice-input "$HERE"/voice-inputctl "$HERE"/voice-input-gui "$HERE"/voice-input-daemon "$HERE"/voice-input-asr-server "$HERE"/voice-input-tray /usr/bin/
sudo install -m644 "$HERE"/data/systemd/*.service /usr/lib/systemd/user/
sudo install -m644 "$HERE"/data/applications/*.desktop /usr/share/applications/
sudo install -m644 "$HERE"/data/icons/hicolor/scalable/apps/*.svg /usr/share/icons/hicolor/scalable/apps/
sudo install -m644 "$HERE"/data/icons/hicolor/scalable/status/*.svg /usr/share/icons/hicolor/scalable/status/
sudo install -m644 "$HERE"/data/metainfo/*.xml /usr/share/metainfo/
/usr/bin/voice-inputctl migrate-legacy
# Build the tiny text-language helper in the existing active runtime tree.
# This does not rebuild the ASR backend; failures are non-fatal and the daemon
# simply skips the RU+EN output guard if unavailable.
/usr/bin/voice-inputctl runtime ensure-lid >/dev/null 2>&1 || true
systemctl --user daemon-reload
systemctl --user enable --now voice-input-tray.service >/dev/null 2>&1 || true
echo "Installed. Next: /usr/bin/voice-input setup --backend cpu --model qwen3-asr-1.7b-q4k"
