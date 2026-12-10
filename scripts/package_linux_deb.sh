#!/usr/bin/env bash
# Package a Debian/Ubuntu .deb installer for Phasic.
# Usage: scripts/package_linux_deb.sh <binary-path> <version> <output-deb> [arch] [--runtime-dir <dir>] [--ai]
set -euo pipefail
umask 022

BIN="${1:?missing binary path}"
VER="${2:?missing version}"
OUT="${3:?missing output deb path}"
shift 3

ARCH="amd64"
RUNTIME_DIR=""
AI_BUILD=0

if [ "$#" -gt 0 ] && [[ "$1" != --* ]]; then
  ARCH="$1"
  shift
fi

while [ "$#" -gt 0 ]; do
  case "$1" in
    --runtime-dir)
      RUNTIME_DIR="${2:?missing directory for --runtime-dir}"
      shift 2
      ;;
    --ai)
      AI_BUILD=1
      shift
      ;;
    *)
      echo "Unknown option: $1" >&2
      exit 1
      ;;
  esac
done

STAGE="$(mktemp -d)"
trap 'rm -rf "$STAGE"' EXIT

PKG="$STAGE/pkg"
mkdir -p \
  "$PKG/DEBIAN" \
  "$PKG/usr/bin" \
  "$PKG/usr/share/applications" \
  "$PKG/usr/share/icons/hicolor/scalable/apps" \
  "$PKG/usr/share/icons/hicolor/256x256/apps" \
  "$PKG/usr/share/mime/packages" \
  "$PKG/usr/share/doc/phasic"

# Binary
install -m 0755 "$BIN" "$PKG/usr/bin/phasic"

# Optional bundled ONNX Runtime shared library (AI Build)
if [ -n "$RUNTIME_DIR" ]; then
  if [ ! -f "$RUNTIME_DIR/libonnxruntime.so" ]; then
    echo "ERROR: $RUNTIME_DIR/libonnxruntime.so not found" >&2
    exit 1
  fi
  mkdir -p "$PKG/usr/lib/phasic"
  install -m 0644 "$RUNTIME_DIR/libonnxruntime.so" "$PKG/usr/lib/phasic/libonnxruntime.so"
  for prov in "$RUNTIME_DIR"/libonnxruntime_providers_*.so; do
    if [ -f "$prov" ]; then
      install -m 0644 "$prov" "$PKG/usr/lib/phasic/$(basename "$prov")"
    fi
  done
fi

# Desktop entry, icons, MIME types, and licences
install -m 0644 linux/phasic.desktop "$PKG/usr/share/applications/phasic.desktop"
install -m 0644 assets/icons/phasic-app-icon.svg "$PKG/usr/share/icons/hicolor/scalable/apps/phasic.svg"
if command -v convert >/dev/null 2>&1; then
  convert -background none assets/icons/phasic-1024.png -resize 256x256 "$PKG/usr/share/icons/hicolor/256x256/apps/phasic.png"
else
  install -m 0644 assets/icons/phasic-1024.png "$PKG/usr/share/icons/hicolor/256x256/apps/phasic.png"
fi
install -m 0644 linux/phasic-mime.xml "$PKG/usr/share/mime/packages/phasic.xml"
install -m 0644 LICENSE NOTICE "$PKG/usr/share/doc/phasic/"
install -m 0644 assets/fonts/OFL.txt "$PKG/usr/share/doc/phasic/OFL-IBM-Plex.txt"

# Release-hygiene check (no restricted models/weights/manifests)
bash scripts/check_release.sh "$PKG"

INSTALLED_KB="$(du -sk "$PKG/usr" | awk '{print $1}')"

if [ "$AI_BUILD" -eq 1 ]; then
  DESC_SHORT="GPU-accelerated biosignal viewer, editor, live LSL & AI inference workspace"
  DESC_EXTRA=" Includes bundled ONNX Runtime for local biosignal model inference."
else
  DESC_SHORT="GPU-accelerated biosignal viewer, editor & live LSL workspace"
  DESC_EXTRA=""
fi

cat > "$PKG/DEBIAN/control" <<EOF
Package: phasic
Version: ${VER}
Section: science
Priority: optional
Architecture: ${ARCH}
Installed-Size: ${INSTALLED_KB}
Maintainer: Phasic Contributors <noreply@phasicapp.com>
Homepage: https://phasicapp.com
Description: ${DESC_SHORT}
 Fast, GPU-accelerated desktop viewer, editor, and live Lab Streaming Layer
 (LSL) acquisition workspace for multimodal biosignals (EEG, EOG, ECG, EMG,
 IMU, audio, and markers) supporting BDF/EDF, XDF 1.0, BrainVision, and BIDS.${DESC_EXTRA}
EOF

cat > "$PKG/DEBIAN/postinst" <<'EOF'
#!/bin/sh
set -e
if command -v update-desktop-database >/dev/null 2>&1; then
  update-desktop-database -q /usr/share/applications || true
fi
if command -v update-mime-database >/dev/null 2>&1; then
  update-mime-database /usr/share/mime || true
fi
if command -v gtk-update-icon-cache >/dev/null 2>&1; then
  gtk-update-icon-cache -q -t -f /usr/share/icons/hicolor || true
fi
EOF
chmod 0755 "$PKG/DEBIAN" "$PKG/DEBIAN/postinst"
chmod 0644 "$PKG/DEBIAN/control"
cp "$PKG/DEBIAN/postinst" "$PKG/DEBIAN/postrm"
chmod 0755 "$PKG/DEBIAN/postrm"

rm -f "$OUT"
dpkg-deb --build -Zxz --root-owner-group "$PKG" "$OUT"
echo "Built $OUT"
