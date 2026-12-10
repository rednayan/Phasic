---
title: Releasing & Signing
description: Maintainer runbook for cutting signed Phasic releases, Ed25519 key management, manifest schema, and local updater testing.
---

# Releasing & Signing

This page documents how Phasic cuts cross-platform GitHub Releases, signs `latest.json` with Ed25519 in CI, and tests the in-app updater locally. For end-user update behaviour, see [Updates](updates.md).

## Release checklist

Every tagged release (`vX.Y.Z`) runs `.github/workflows/release.yml`, which verifies that the Git tag matches `Cargo.toml`, builds all 8 platform packages, generates `SHA256SUMS.txt`, signs `latest.json` + `latest.json.sig`, and publishes the GitHub Release.

1. **Bump versions in lockstep (`X.Y.Z`):**
   - `Cargo.toml` (`[package].version`)
   - `crates/phasic-core/Cargo.toml`
   - `crates/phasic-core-wasm/Cargo.toml`
   - `docs/manual/index.md` (`[Download vX.Y.Z]` button)
   - `CHANGELOG.md` — add a `## [X.Y.Z] - YYYY-MM-DD` section under `## [Unreleased]` and update the bottom `[Unreleased]` / `[X.Y.Z]` compare links.

   !!! note "Changelog notes feed the in-app updater"
       `scripts/sign_update.py build-manifest` extracts the `notes` field of `latest.json` directly from the `## [X.Y.Z]` section of `CHANGELOG.md`.

2. **Refresh `Cargo.lock` and verify locally:**
   ```sh
   cargo check --workspace
   cargo check --bins
   cargo check --no-default-features --bins
   cargo test --lib update::
   ```
   Confirm `git diff Cargo.lock` bumps only the three workspace crates (`phasic`, `phasic-core`, `phasic-core-wasm`).

3. **Commit and push `main`:**
   ```sh
   git commit -m "chore: release vX.Y.Z"
   git push github main
   ```

4. **Wait for green CI and Docs on `main` (required gate):**
   Do **not** tag until **both** `CI` (Linux, macOS, Windows — default features and `--features onnx`) and `Documentation` pass on the release commit on `main`.

5. **Create and push the annotated tag:**
   ```sh
   git tag -a vX.Y.Z -m "Release vX.Y.Z"
   git push github vX.Y.Z
   ```
   Pushing `vX.Y.Z` triggers `.github/workflows/release.yml`.

6. **Verify the live signed manifest after `Release` completes:**
   ```sh
   mkdir -p /tmp/phasic-verify
   curl -fsSL https://github.com/rednayan/Phasic/releases/latest/download/latest.json \
     -o /tmp/phasic-verify/latest.json
   curl -fsSL https://github.com/rednayan/Phasic/releases/latest/download/latest.json.sig \
     -o /tmp/phasic-verify/latest.json.sig
   python3 scripts/sign_update.py verify \
     --manifest /tmp/phasic-verify/latest.json \
     --sig /tmp/phasic-verify/latest.json.sig \
     --pubkey-hex e2870e18bbccb548fc1f073cb38e90230ca72dc8a6192e4c2760b02cfeddfc58
   rm -rf /tmp/phasic-verify
   ```
   Confirm `OK`, `version == "X.Y.Z"`, `channel == "standard"`, and all 8 artifact entries are present.

### Prerelease tags

Tags containing a hyphen (for example `v0.4.0-rc.1`) are automatically marked `prerelease: true` in `.github/workflows/release.yml` (`contains(github.ref_name, '-')`). GitHub keeps `/releases/latest/download/` pointed at the newest stable release, so prereleases never push to stable users automatically.

## Ed25519 key management

Update manifests are signed with Ed25519 using `scripts/sign_update.py` (Python `cryptography`) and verified inside Phasic using `ring::signature::ED25519` (`src/update/mod.rs`).

### One-time keypair setup

```sh
uv run scripts/sign_update.py keygen
```

- **Private seed (64 lowercase hex chars):** Store in the repository's GitHub Actions secret `PHASIC_UPDATE_SIGNING_KEY`. **Never commit it.**
- **Public key (64 lowercase hex chars):** Embed in `src/update/mod.rs` as `EMBEDDED_PUBLIC_KEY_HEX` (currently `e2870e18bbccb548fc1f073cb38e90230ca72dc8a6192e4c2760b02cfeddfc58`). Public keys can only verify signatures and are safe to commit.

If `EMBEDDED_PUBLIC_KEY_HEX` is empty, release builds fail closed (`CheckOutcome::Unconfigured`) and never accept unsigned manifests. If `PHASIC_UPDATE_SIGNING_KEY` is unset in CI, `release.yml` skips generating `latest.json` rather than publishing an unsigned manifest.

### Key rotation

Because release builds trust only their compiled-in `EMBEDDED_PUBLIC_KEY_HEX`:

1. To rotate keys without stranding existing users, first ship a bridge release signed by the **old** private key whose binary already embeds the **new** public key (or supports both during the transition).
2. After users upgrade to the bridge release, switch `PHASIC_UPDATE_SIGNING_KEY` to the new private seed.
3. If a private key is ever compromised, rotate immediately and direct users to download the next release directly from GitHub Releases (verifying `SHA256SUMS.txt`).

## Manifest schema (`latest.json` v1)

`scripts/sign_update.py build-manifest` writes `latest.json` (UTF-8 JSON) and `latest.json.sig` (128-char lowercase hex encoding of the 64-byte raw Ed25519 signature over the exact bytes of `latest.json`):

```json
{
  "schema": 1,
  "version": "0.3.3",
  "channel": "standard",
  "pub_date": "2026-12-10",
  "notes": "### Fixed\n\n- ...",
  "release_url": "https://github.com/rednayan/Phasic/releases/tag/v0.3.3",
  "artifacts": {
    "windows-x86_64-msi": {
      "url": "https://github.com/rednayan/Phasic/releases/download/v0.3.3/phasic-windows-x86_64.msi",
      "sha256": "<64-hex-sha256>",
      "size": 12345678
    }
  }
}
```

### Artifact keys & `InstallKind` mapping

`ARTIFACT_MAP` in `scripts/sign_update.py` maps release filenames to the manifest keys selected by `InstallKind::artifact_keys()` in `src/update/install.rs`:

| Release filename | Manifest key | Target `InstallKind` |
|---|---|---|
| `phasic-windows-x86_64.msi` | `windows-x86_64-msi` | `WindowsMsi` |
| `phasic-windows-x86_64.zip` | `windows-x86_64-zip` | `WindowsPortable` |
| `phasic-macos-aarch64-app.tar.gz` | `macos-aarch64-app` | `MacApp` |
| `phasic-macos-aarch64.dmg` | `macos-aarch64-dmg` | `MacApp` / `MacPortable` fallback |
| `phasic-macos-aarch64.tar.gz` | `macos-aarch64-tar` | `MacPortable` |
| `phasic-linux-x86_64.AppImage` | `linux-x86_64-appimage` | `LinuxAppImage` |
| `phasic-linux-x86_64.deb` | `linux-x86_64-deb` | `LinuxDeb` |
| `phasic-linux-x86_64.tar.gz` | `linux-x86_64-tar` | `LinuxPortable` |

### `Standard` vs `AI Build` channel

- **`standard`** (default builds): `https://github.com/rednayan/Phasic/releases/latest/download/latest.json`
- **`ai`** (`--features onnx` builds): `https://phasicapp.com/updates/ai-latest.json`

`CheckOptions` and `DownloadOptions` (`src/update/worker.rs`) include an optional `bearer_token` field so future commercial AI Build releases hosted on `phasicapp.com` can authenticate manifest and artifact fetches with an `Authorization: Bearer <token>` header without changing the manifest format or signature verification flow.

## Testing the updater locally

### Automated unit & mock-HTTP E2E suite

```sh
cargo test --lib update::
```

The test suite covers SemVer ordering, RFC 8032 Ed25519 verification, tampered-signature / tampered-SHA-256 / downgrade rejection, `UpdateState` persistence & 24-hour throttling, pure-Rust `.tar.gz` and `.zip` extraction (including path-traversal & zip-bomb guards), ELF/PE/Mach-O magic checks, atomic swaps, Windows relaunch script invariants, and a full local loopback HTTP end-to-end check → download → verify → swap test.

### Interactive debug-build testing

In **debug and test builds only** (`cfg(any(test, debug_assertions))`), two environment variables allow pointing the updater at a local loopback HTTP server with an ephemeral test keypair:

```sh
PHASIC_UPDATE_URL=http://127.0.0.1:8787/latest.json \
PHASIC_UPDATE_PUBKEY=<64-hex-test-pubkey> \
cargo run
```

Both variables are compiled out of `--release` builds so release binaries can never be redirected or given an untrusted public key via the environment. See [Environment variables](../appendices/environment.md).

### Bootstrap note when testing live upgrades

Because the **currently installed** executable runs the download, apply, and relaunch code, any change to `src/update/install.rs` takes effect starting with updates initiated **from** a release that already contains that change (not while an older installed version is upgrading *to* it).
