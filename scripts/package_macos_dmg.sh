#!/usr/bin/env bash
# Package a macOS Phasic.app bundle and compressed .dmg installer.
# Usage: scripts/package_macos_dmg.sh <binary-path> <version> <output-dmg> [output-app-tar-gz]
set -euo pipefail

BIN="${1:?missing binary path}"
VER="${2:?missing version}"
OUT="${3:?missing output dmg path}"
APP_TAR="${4:-}"

STAGE="$(mktemp -d)"
trap 'rm -rf "$STAGE"' EXIT

APP="$STAGE/dmg/Phasic.app"
mkdir -p "$APP/Contents/MacOS" "$APP/Contents/Resources"

# Binary & licences
cp "$BIN" "$APP/Contents/MacOS/phasic"
chmod +x "$APP/Contents/MacOS/phasic"
cp LICENSE NOTICE "$APP/Contents/Resources/"
cp assets/fonts/OFL.txt "$APP/Contents/Resources/OFL-IBM-Plex.txt"

# Info.plist with version injected
sed "s/__VERSION__/${VER}/g" macos/Info.plist > "$APP/Contents/Info.plist"

# Build phasic.icns from the 1024x1024 PNG using built-in macOS tools
ICONSET="$STAGE/phasic.iconset"
mkdir -p "$ICONSET"
SRC_PNG="assets/icons/phasic-1024.png"
for sz in 16 32 128 256 512; do
  sips -z "$sz" "$sz" "$SRC_PNG" --out "$ICONSET/icon_${sz}x${sz}.png" >/dev/null
  sz2=$((sz * 2))
  sips -z "$sz2" "$sz2" "$SRC_PNG" --out "$ICONSET/icon_${sz}x${sz}@2x.png" >/dev/null
done
iconutil -c icns "$ICONSET" -o "$APP/Contents/Resources/phasic.icns"

# Release-hygiene check (no restricted models/weights/manifests)
bash scripts/check_release.sh "$APP"

# Optional complete .app bundle tarball for in-app macOS self-updates
if [ -n "$APP_TAR" ]; then
  rm -f "$APP_TAR"
  tar -czf "$APP_TAR" -C "$STAGE/dmg" Phasic.app
  echo "Built $APP_TAR"
fi

# Drag-to-Applications symlink and compressed DMG
ln -s /Applications "$STAGE/dmg/Applications"
rm -f "$OUT"
hdiutil create \
  -volname "Phasic ${VER}" \
  -srcfolder "$STAGE/dmg" \
  -ov \
  -format UDZO \
  "$OUT"

echo "Built $OUT"
