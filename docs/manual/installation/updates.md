---
title: Updates
description: Signed in-app live updates, security verification, per-platform behaviour, and opting out.
---

# Updates

```
Control:    Toolbar (right group, cloud icon or vX.Y.Z badge)
Modal:      Phasic Updates
Requires:   updater (enabled by default; omitted in --no-default-features)
Channels:   Standard (GitHub Releases) · Phasic Pro (phasicapp.com)
```

Official Phasic desktop builds include a pure-Rust, cryptographically signed live updater. Once installed, Phasic checks for new releases automatically in the background and lets you review release notes, download, verify, and apply updates without visiting GitHub manually.

## Checking for updates

- **Automatic daily check:** On startup, Phasic performs a silent, non-blocking check if at least **24 hours** have elapsed since the previous check (recorded in `<user data dir>/update-state.json`).
- **Manual check:** Click the cloud icon (**Check for updates**) in the right-hand [toolbar](../interface/toolbar.md) at any time, then click **Check now** in the **Phasic Updates** modal.
- **Toolbar indicator:** When a newer release is available (and has not been skipped), the cloud icon turns into a subtle accent pill (`vX.Y.Z`). Clicking it opens **Phasic Updates** with the changelog excerpt, download size, an **Ed25519 verified** badge, and actions to **Download & Install**, **Skip vX.Y.Z**, or open the full **Release notes**.

## Security & verification

Every update passes four verification gates before anything is replaced on disk:

1. **HTTPS-only transport:** Manifest, signature, and package URLs must use `https://`, including across HTTP redirects (blocks HTTPS → HTTP downgrades).
2. **Ed25519 signature check before JSON parsing:** Phasic fetches `latest.json` and its detached 64-byte signature `latest.json.sig` and verifies the signature against the public key embedded at compile time (`EMBEDDED_PUBLIC_KEY_HEX`) **before** parsing the JSON manifest.
3. **Strict SemVer & channel isolation:** Only strictly newer semantic versions on the matching channel (`standard` or `ai`) are offered — downgrades and cross-channel manifests are rejected.
4. **Exact byte-size, SHA-256 & binary magic checks:** Packages stream to `<user data dir>/updates/<filename>.part-<pid>` with bounded timeouts and cancellation. Before swapping, Phasic verifies the exact byte count and SHA-256 digest against the signed manifest, checks the extracted executable's native header (`ELF`, `MZ`, or Mach-O), swaps atomically with rollback on failure, and cleans up any `.old` / `.phasic-update-*` leftovers on the next launch.

## Per-platform behaviour

Phasic detects how it was installed at startup and selects the matching package automatically:

| Install type | Detected when | Package used | Apply & restart behaviour |
|---|---|---|---|
| **Windows Installer (MSI)** | Installed under `Program Files` (or read-only folder) | `phasic-windows-x86_64.msi` | Spawns a hidden detached post-exit helper (`CREATE_NO_WINDOW`) that waits for `phasic.exe` to close, runs `msiexec.exe /i "<msi>" /qb /norestart` (shows UAC + progress bar), and relaunches Phasic unelevated once the installer succeeds (`0` or `3010`). |
| **Windows Portable** | Extracted into a user-writable folder | `phasic-windows-x86_64.zip` | Extracts `phasic.exe` (pure-Rust ZIP + CRC-32 check), renames the running `.exe` to `.old`, moves the new binary into place, then uses a hidden post-exit helper to wait for exit, delete `phasic.exe.old`, and relaunch. |
| **macOS App Bundle** | Running from `Phasic.app/Contents/MacOS/phasic` | `phasic-macos-aarch64-app.tar.gz` | Extracts and validates the new `Phasic.app`, atomically swaps it (rolling back on error), and relaunches via `open -n`. If the parent folder (such as `/Applications`) is not writable, hands off the verified archive with **Open folder**. |
| **macOS Portable** | Standalone binary outside a `.app` bundle | `phasic-macos-aarch64.tar.gz` | Extracts `phasic`, sets `0o755`, atomically replaces the executable, and relaunches. |
| **Linux AppImage** | Launched via `$APPIMAGE` | `phasic-linux-x86_64.AppImage` | Validates the ELF header, atomically swaps `$APPIMAGE` on the same filesystem with `0o755`, and relaunches. If `$APPIMAGE`'s folder is read-only, displays a copyable `chmod +x && mv` command and **Open folder**. |
| **Linux Portable** | User-writable directory without `$APPIMAGE` | `phasic-linux-x86_64.tar.gz` | Extracts `phasic`, sets `0o755`, atomically replaces the executable, and relaunches. |
| **Linux `.deb` / system install** | Installed under `/usr/bin`, `/usr/local/bin`, or read-only folder | `phasic-linux-x86_64.deb` | Downloads and verifies the `.deb` package, then shows a copyable `sudo apt install '<path>'` command and **Open folder** so `dpkg` / `apt` stays in sync. |
| **Developer / source build** | Debug build or running from `target/debug` / `target/release` | Platform portable archive | Downloads and verifies the package and shows its path + **Open folder** without overwriting your Cargo target binary. |

## Session safety guards

Phasic never forces a restart while work is in flight:

- **Hard blockers** (the **Install & Restart** button stays disabled until the active task finishes):
  - Active live LSL stream or recording
  - File export in progress
  - Running batch recipe job
  - Running Python script
  - Active model download or local conversion (`--features onnx`)
  - Active batch cohort inference job (`--features onnx`)
- **Unsaved edits warning:** If any open recording has unsaved edits or annotations, **Install & Restart…** asks for a second confirmation (**Restart & Discard Unsaved Edits**) so you can save or export first.

## Opting out & offline mode

You can control or remove update checks at three levels:

- **Per-version or daily UI toggle:** Open **Phasic Updates** to click **Skip vX.Y.Z** or uncheck **Check automatically (daily)** (manual **Check now** still works).
- **Environment variable:** Set `PHASIC_NO_UPDATE_CHECK=1` (or `true`) to disable automatic startup checks without changing the saved UI setting. See [Environment variables](../appendices/environment.md).
- **Strict offline build:** Compile with `--no-default-features` to omit both `lsl` and `updater` at build time (zero network sockets). See [Feature flags](feature-flags.md).

## Release channels

Phasic keeps the two build tracks strictly isolated:

- **Standard (`default` features):** Checks `https://github.com/rednayan/Phasic/releases/latest/download/latest.json` (`channel: "standard"`).
- **Phasic Pro (`--features onnx`):** Checks `https://phasicapp.com/updates/ai-latest.json` (internal manifest `channel: "ai"`).

Because the updater enforces `manifest.channel == build.channel`, Phasic Pro will never accidentally replace itself with a non-ONNX Standard release (or vice versa).

## Related pages

- [Installation](index.md) — prebuilt packages and `SHA256SUMS.txt` verification
- [File layout](file-layout.md) — where `update-state.json` and `updates/` live
- [Troubleshooting](../appendices/troubleshooting.md#updates) — common update questions
- [Releasing & Signing](releasing.md) — maintainer guide for cutting signed releases
