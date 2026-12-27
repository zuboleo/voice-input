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
# Rebuilding the same version must not be silently dropped by dnf: reinstall it.
BUILT_VERSION="$(rpm -qp --qf '%{VERSION}-%{RELEASE}' "$RPM")"
INSTALLED_VERSION="$(rpm -q --qf '%{VERSION}-%{RELEASE}' voice-input 2>/dev/null || true)"
if [[ -n "$INSTALLED_VERSION" && "$INSTALLED_VERSION" == "$BUILT_VERSION" ]]; then
  sudo dnf reinstall -y "$RPM"
else
  sudo dnf install -y "$RPM"
fi
if command -v gtk-update-icon-cache >/dev/null 2>&1; then
  sudo gtk-update-icon-cache -f -t /usr/share/icons/hicolor >/dev/null 2>&1 || true
fi

# Always use the unambiguous RPM control binary here. This removes the v8.x
# ~/.local/bin/voice-input symlink and ~/.config/systemd/user units that would
# otherwise shadow the packaged CLI/services.
/usr/bin/voice-inputctl migrate-legacy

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
