#!/usr/bin/env bash
# Package a portable Linux AppImage for Phasic.
# Usage: scripts/package_linux_appimage.sh <binary-path> <output-appimage> [appimagetool]
set -euo pipefail
umask 022

BIN="${1:?missing binary path}"
OUT="${2:?missing output appimage path}"
TOOL="${3:-appimagetool}"

STAGE="$(mktemp -d)"
trap 'rm -rf "$STAGE"' EXIT

APPDIR="$STAGE/Phasic.AppDir"
mkdir -p \
  "$APPDIR/usr/bin" \
  "$APPDIR/usr/share/applications" \
  "$APPDIR/usr/share/icons/hicolor/scalable/apps" \
  "$APPDIR/usr/share/doc/phasic"

install -m 0755 "$BIN" "$APPDIR/usr/bin/phasic"
install -m 0644 linux/phasic.desktop "$APPDIR/phasic.desktop"
install -m 0644 linux/phasic.desktop "$APPDIR/usr/share/applications/phasic.desktop"
install -m 0644 assets/icons/phasic-app-icon.svg "$APPDIR/phasic.svg"
if command -v convert >/dev/null 2>&1; then
  convert -background none assets/icons/phasic-1024.png -resize 256x256 "$APPDIR/.DirIcon"
else
  install -m 0644 assets/icons/phasic-1024.png "$APPDIR/.DirIcon"
fi
install -m 0644 assets/icons/phasic-app-icon.svg "$APPDIR/usr/share/icons/hicolor/scalable/apps/phasic.svg"
install -m 0644 LICENSE NOTICE "$APPDIR/usr/share/doc/phasic/"
install -m 0644 assets/fonts/OFL.txt "$APPDIR/usr/share/doc/phasic/OFL-IBM-Plex.txt"

cat > "$APPDIR/AppRun" <<'EOF'
#!/bin/sh
HERE="$(dirname "$(readlink -f "$0")")"
exec "$HERE/usr/bin/phasic" "$@"
EOF
chmod 0755 "$APPDIR/AppRun"

# Release-hygiene check (no restricted models/weights/manifests)
bash scripts/check_release.sh "$APPDIR"

rm -f "$OUT"
ARCH=x86_64 "$TOOL" --appimage-extract-and-run "$APPDIR" "$OUT"
chmod +x "$OUT"
echo "Built $OUT"
