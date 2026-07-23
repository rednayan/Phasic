#!/usr/bin/env bash
# Fetch the ONNX Runtime shared library the `onnx` feature loads, from Microsoft's
# official GitHub releases (a plain download — no pip, no system install).  The app
# loads it from beside its own binary, so the shipped build is self-contained; this
# just populates the dev/vendor copy that `cargo run/test --features onnx` finds.
#
# Pin ORT_VERSION to match the ONNX Runtime the `ort` crate wraps (see Cargo.toml).
# These are manylinux builds (old-glibc baseline), so they run on any modern Linux.
set -euo pipefail
cd "$(dirname "$0")"
VER="${ORT_VERSION:-1.24.3}"

os="$(uname -s)"; arch="$(uname -m)"
case "$os" in
  Linux)  plat="linux"; lib="libonnxruntime.so";    [ "$arch" = "aarch64" ] && a="aarch64" || a="x64" ;;
  Darwin) plat="osx";   lib="libonnxruntime.dylib"; [ "$arch" = "arm64" ]   && a="arm64"   || a="x86_64" ;;
  *) echo "Unsupported OS '$os'.  On Windows, download onnxruntime-win-x64-$VER.zip from" >&2
     echo "https://github.com/microsoft/onnxruntime/releases and copy onnxruntime.dll into this dir." >&2
     exit 1 ;;
esac

pkg="onnxruntime-${plat}-${a}-${VER}"
url="https://github.com/microsoft/onnxruntime/releases/download/v${VER}/${pkg}.tgz"
echo "Fetching $url"
tmp="$(mktemp -d)"; trap 'rm -rf "$tmp"' EXIT
curl -fSL "$url" -o "$tmp/ort.tgz"
tar -xf "$tmp/ort.tgz" -C "$tmp"
cp "$tmp/$pkg/lib/$lib"* "./$lib"
echo "Installed ./$lib"
