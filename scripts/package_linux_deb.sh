#!/usr/bin/env bash
# Package a Debian/Ubuntu .deb installer for Phasic.
# Usage: scripts/package_linux_deb.sh <binary-path> <version> <output-deb> [arch]
set -euo pipefail
umask 022

BIN="${1:?missing binary path}"
VER="${2:?missing version}"
OUT="${3:?missing output deb path}"
ARCH="${4:-amd64}"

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

cat > "$PKG/DEBIAN/control" <<EOF
Package: phasic
Version: ${VER}
Section: science
Priority: optional
Architecture: ${ARCH}
Installed-Size: ${INSTALLED_KB}
Maintainer: Phasic Contributors <https://github.com/rednayan/Phasic>
Homepage: https://rednayan.github.io/Phasic/
Description: GPU-accelerated biosignal viewer, editor & live LSL workspace
 Fast, GPU-accelerated desktop viewer, editor, and live Lab Streaming Layer
 (LSL) acquisition workspace for multimodal biosignals (EEG, EOG, ECG, EMG,
 IMU, audio, and markers) supporting BDF/EDF, XDF 1.0, BrainVision, and BIDS.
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
dpkg-deb --build --root-owner-group "$PKG" "$OUT"
echo "Built $OUT"
