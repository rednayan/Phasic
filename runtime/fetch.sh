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
CUDA_MODE=0

while [ "$#" -gt 0 ]; do
  case "$1" in
    --cuda)
      CUDA_MODE=1
      shift
      ;;
    -h|--help)
      echo "Usage: ./runtime/fetch.sh [--cuda]"
      echo "  Default: download official CPU ONNX Runtime shared library."
      echo "  --cuda : download official Linux x86_64 GPU (CUDA) ONNX Runtime + provider .so files."
      echo "  Env    : ORT_VERSION, ORT_TARBALL_SHA256, ORT_LIB_SHA256, ORT_ALLOW_UNVERIFIED=1"
      exit 0
      ;;
    *)
      echo "Unknown option: $1 (try --help)" >&2
      exit 1
      ;;
  esac
done

if ! [[ "$VER" =~ ^[0-9]+\.[0-9]+\.[0-9]+([.-][0-9A-Za-z]+)?$ ]]; then
  echo "Invalid ORT_VERSION: '$VER'" >&2
  exit 1
fi

os="$(uname -s)"; arch="$(uname -m)"
case "$os:$arch" in
  Linux:x86_64)  plat="linux"; lib="libonnxruntime.so";    a="x64" ;;
  Linux:aarch64) plat="linux"; lib="libonnxruntime.so";    a="aarch64" ;;
  Darwin:arm64)  plat="osx";   lib="libonnxruntime.dylib"; a="arm64" ;;
  Darwin:x86_64) plat="osx";   lib="libonnxruntime.dylib"; a="x86_64" ;;
  *)
    echo "Unsupported OS/arch '$os/$arch'.  On Windows, download onnxruntime-win-x64-$VER.zip from" >&2
    echo "https://github.com/microsoft/onnxruntime/releases and copy onnxruntime.dll into this dir." >&2
    exit 1
    ;;
esac

if [ "$os" = "Linux" ] && ldd --version 2>&1 | grep -qi musl; then
  echo "Unsupported libc: official ONNX Runtime manylinux binaries require glibc (musl detected)." >&2
  exit 1
fi

# Verified SHA-256 of official tarballs & extracted shared libraries for pinned versions.
expected_lib_sha="${ORT_LIB_SHA256:-}"
expected_tgz_sha="${ORT_TARBALL_SHA256:-}"
if [ "$CUDA_MODE" -eq 0 ] && [ -z "$expected_lib_sha" ] && [ -z "$expected_tgz_sha" ]; then
  case "$os:$arch:$VER" in
    Linux:x86_64:1.24.3)
      expected_tgz_sha="4c436a280d650f8bf32c921a2bf4de7c42cc32884c51c90e47de991708bbb5a4"
      expected_lib_sha="bc33abfd6154771fe4cb4268d8a8323ce86ab5ee3e110f87f36d26eb1126079c"
      ;;
  esac
fi

if [ "$CUDA_MODE" -eq 1 ]; then
  if [ "$os:$arch" != "Linux:x86_64" ]; then
    echo "--cuda is only supported on Linux x86_64 (macOS uses CoreML and Windows uses DirectML automatically)." >&2
    exit 1
  fi
  pkg="onnxruntime-linux-x64-gpu-${VER}"
else
  pkg="onnxruntime-${plat}-${a}-${VER}"
fi

if [ -z "$expected_lib_sha" ] && [ -z "$expected_tgz_sha" ] && [ "${ORT_ALLOW_UNVERIFIED:-0}" != "1" ]; then
  if [ "$CUDA_MODE" -eq 1 ]; then
    echo "No pinned SHA-256 for CUDA ONNX Runtime $VER ($pkg.tgz)." >&2
  else
    echo "No pinned SHA-256 for $os/$arch ONNX Runtime $VER." >&2
  fi
  echo "Provide ORT_TARBALL_SHA256 or ORT_LIB_SHA256, or set ORT_ALLOW_UNVERIFIED=1 to opt out." >&2
  exit 1
fi

sha256_file() {
  if command -v sha256sum >/dev/null 2>&1; then
    sha256sum "$1" | awk '{print $1}'
  elif command -v shasum >/dev/null 2>&1; then
    shasum -a 256 "$1" | awk '{print $1}'
  else
    echo "Neither sha256sum nor shasum found" >&2
    exit 1
  fi
}

url="https://github.com/microsoft/onnxruntime/releases/download/v${VER}/${pkg}.tgz"
echo "Fetching $url"
tmp="$(mktemp -d)"; trap 'rm -rf "$tmp"' EXIT
curl -fSL --proto '=https' --tlsv1.2 --connect-timeout 20 --max-time 300 "$url" -o "$tmp/ort.tgz"

if [ -n "$expected_tgz_sha" ]; then
  got="$(sha256_file "$tmp/ort.tgz")"
  if [ "$got" != "$expected_tgz_sha" ]; then
    echo "SHA-256 mismatch for $pkg.tgz: expected $expected_tgz_sha, got $got" >&2
    exit 1
  fi
fi

tar --no-same-owner --no-same-permissions -xf "$tmp/ort.tgz" -C "$tmp"
cp -L "$tmp/$pkg/lib/$lib" "$tmp/$lib.new"

if [ -n "$expected_lib_sha" ]; then
  got="$(sha256_file "$tmp/$lib.new")"
  if [ "$got" != "$expected_lib_sha" ]; then
    echo "SHA-256 mismatch for $lib: expected $expected_lib_sha, got $got" >&2
    exit 1
  fi
fi

mv "$tmp/$lib.new" "./$lib"
echo "Installed ./$lib"
if [ "$CUDA_MODE" -eq 1 ]; then
  for prov in libonnxruntime_providers_shared.so libonnxruntime_providers_cuda.so; do
    if [ -e "$tmp/$pkg/lib/$prov" ]; then
      cp -L "$tmp/$pkg/lib/$prov" "$tmp/$prov.new"
      mv "$tmp/$prov.new" "./$prov"
      echo "Installed ./$prov"
    fi
  done
fi
