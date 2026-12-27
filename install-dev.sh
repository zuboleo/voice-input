#!/usr/bin/env bash
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
echo "Developer install; RPM is preferred for normal use."
sudo install -d /usr/lib/voice-input/voice_input /usr/lib/systemd/user /usr/share/applications /usr/share/icons/hicolor/scalable/apps /usr/share/icons/hicolor/scalable/status /usr/share/metainfo
sudo install -m644 "$HERE"/voice_input/*.py /usr/lib/voice-input/voice_input/
sudo install -m755 "$HERE"/voice-input "$HERE"/voice-inputctl "$HERE"/voice-input-gui "$HERE"/voice-input-daemon "$HERE"/voice-input-asr-server "$HERE"/voice-input-tray /usr/bin/
while IFS= read -r unit; do
  case "$unit" in ''|'#'*) continue ;; esac
  sudo install -m644 "$HERE/data/systemd/$unit" /usr/lib/systemd/user/
done < "$HERE/data/systemd/units.list"
sudo install -m644 "$HERE"/data/applications/*.desktop /usr/share/applications/
sudo install -m644 "$HERE"/data/icons/hicolor/scalable/apps/*.svg /usr/share/icons/hicolor/scalable/apps/
sudo install -m644 "$HERE"/data/icons/hicolor/scalable/status/*.svg /usr/share/icons/hicolor/scalable/status/
sudo install -m644 "$HERE"/data/metainfo/*.xml /usr/share/metainfo/
/usr/bin/voice-inputctl migrate-legacy
systemctl --user daemon-reload
if command -v gtk-update-icon-cache >/dev/null 2>&1; then
  gtk-update-icon-cache -f -t /usr/share/icons/hicolor >/dev/null 2>&1 || true
fi
if ! systemctl --user enable --now voice-input-tray.service; then
  echo "Warning: could not enable voice-input-tray.service." >&2
  echo "Start it manually: systemctl --user enable --now voice-input-tray.service" >&2
fi
echo "Installed. Next: /usr/bin/voice-input setup --backend cpu"
