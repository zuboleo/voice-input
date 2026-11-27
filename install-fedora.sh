#!/usr/bin/env bash
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"

if ! command -v rpmbuild >/dev/null 2>&1; then
  sudo dnf install -y rpm-build
fi

"$HERE/build-rpm.sh"
RPM="$(find "$HERE/dist" -maxdepth 1 -type f -name 'voice-input-*.noarch.rpm' ! -name '*.src.rpm' | sort | tail -1)"
if [[ -z "$RPM" ]]; then
  echo "RPM was not produced" >&2
  exit 1
fi
sudo dnf install -y "$RPM"
if command -v gtk-update-icon-cache >/dev/null 2>&1; then
  sudo gtk-update-icon-cache -f -t /usr/share/icons/hicolor >/dev/null 2>&1 || true
fi

# Always use the unambiguous RPM control binary here. This removes the v8.x
# ~/.local/bin/voice-input symlink and ~/.config/systemd/user units that would
# otherwise shadow the packaged CLI/services.
/usr/bin/voice-inputctl migrate-legacy
# Build the tiny text-language helper in the existing active runtime tree.
# This does not rebuild the ASR backend; failures are non-fatal and the daemon
# simply skips the RU+EN output guard if unavailable.
/usr/bin/voice-inputctl runtime ensure-lid >/dev/null 2>&1 || true

# Voice Input uses AppIndicator/KStatusNotifier for its live GNOME panel state.
# Fedora ships the extension; enable it for the current user when possible.
if command -v gnome-extensions >/dev/null 2>&1; then
  gnome-extensions enable appindicatorsupport@rgcjonas.gmail.com >/dev/null 2>&1 || true
fi
systemctl --user daemon-reload
systemctl --user enable voice-input-tray.service >/dev/null 2>&1 || true
systemctl --user restart voice-input-tray.service >/dev/null 2>&1 || true

cat <<'EOF'
RPM installed.

Legacy v8.x launchers/units were migrated automatically.
Open "Voice Input" from GNOME Applications. The panel indicator reflects idle / recording / transcribing state.

CLI sanity check:
  /usr/bin/voice-inputctl model list
EOF
