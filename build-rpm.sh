#!/usr/bin/env bash
set -euo pipefail
VERSION="$(sed -n 's/^__version__ = "\([^"]*\)"$/\1/p' "$(dirname "$0")/voice_input/__init__.py")"
if [[ -z "$VERSION" ]]; then echo 'Could not read package version' >&2; exit 1; fi
NAME=voice-input
HERE="$(cd "$(dirname "$0")" && pwd)"
TOP="${RPM_TOPDIR:-$HERE/.rpmbuild}"
DIST="$HERE/dist"

if ! command -v rpmbuild >/dev/null 2>&1; then
  echo "rpmbuild is missing. Installing Fedora build tools requires:" >&2
  echo "  sudo dnf install -y rpm-build" >&2
  exit 2
fi

rm -rf "$TOP" "$DIST"
mkdir -p "$TOP"/{BUILD,BUILDROOT,RPMS,SOURCES,SPECS,SRPMS} "$DIST"
TMP="$(mktemp -d)"
trap 'rm -rf "$TMP"' EXIT
mkdir -p "$TMP/$NAME-$VERSION"
cp -a "$HERE"/. "$TMP/$NAME-$VERSION/"
rm -rf "$TMP/$NAME-$VERSION/.rpmbuild" "$TMP/$NAME-$VERSION/dist" "$TMP/$NAME-$VERSION/.git" "$TMP/$NAME-$VERSION/.github"
find "$TMP/$NAME-$VERSION" -type d -name __pycache__ -prune -exec rm -rf {} +

tar -C "$TMP" -czf "$TOP/SOURCES/$NAME-$VERSION.tar.gz" "$NAME-$VERSION"
cp "$HERE/packaging/voice-input.spec" "$TOP/SPECS/voice-input.spec"

# Single source of truth for the version: voice_input/__init__.py.
rpmbuild --define "_topdir $TOP" --define "_version $VERSION" -ba "$TOP/SPECS/voice-input.spec"
find "$TOP/RPMS" -type f -name '*.rpm' -exec cp -v {} "$DIST/" \;
find "$TOP/SRPMS" -type f -name '*.rpm' -exec cp -v {} "$DIST/" \;
echo "Built packages in: $DIST"
