#!/usr/bin/env bash
# Package a portable Linux AppImage for Phasic.
# Usage: scripts/package_linux_appimage.sh <binary-path> <output-appimage> [appimagetool] [--runtime-dir <dir>]
set -euo pipefail
umask 022

BIN="${1:?missing binary path}"
OUT="${2:?missing output appimage path}"
shift 2

TOOL="appimagetool"
RUNTIME_DIR=""

if [ "$#" -gt 0 ] && [[ "$1" != --* ]]; then
  TOOL="$1"
  shift
fi

while [ "$#" -gt 0 ]; do
  case "$1" in
    --runtime-dir)
      RUNTIME_DIR="${2:?missing directory for --runtime-dir}"
      shift 2
      ;;
    *)
      echo "Unknown option: $1" >&2
      exit 1
      ;;
  esac
done

STAGE="$(mktemp -d)"
trap 'rm -rf "$STAGE"' EXIT

APPDIR="$STAGE/Phasic.AppDir"
mkdir -p \
  "$APPDIR/usr/bin" \
  "$APPDIR/usr/share/applications" \
  "$APPDIR/usr/share/icons/hicolor/scalable/apps" \
  "$APPDIR/usr/share/doc/phasic"

install -m 0755 "$BIN" "$APPDIR/usr/bin/phasic"

# Optional bundled ONNX Runtime shared library (AI Build; resolved via <exe>/../lib)
if [ -n "$RUNTIME_DIR" ]; then
  if [ ! -f "$RUNTIME_DIR/libonnxruntime.so" ]; then
    echo "ERROR: $RUNTIME_DIR/libonnxruntime.so not found" >&2
    exit 1
  fi
  mkdir -p "$APPDIR/usr/lib"
  install -m 0644 "$RUNTIME_DIR/libonnxruntime.so" "$APPDIR/usr/lib/libonnxruntime.so"
  for prov in "$RUNTIME_DIR"/libonnxruntime_providers_*.so; do
    if [ -f "$prov" ]; then
      install -m 0644 "$prov" "$APPDIR/usr/lib/$(basename "$prov")"
    fi
  done
fi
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
