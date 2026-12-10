//! Install-type detection, safe archive extraction, binary magic validation, and atomic
//! per-platform update application with rollback and stale-backup cleanup.

use std::io::{Read, Seek, SeekFrom, Write};
use std::path::{Component, Path, PathBuf};
use std::process::Stdio;

use flate2::read::{DeflateDecoder, GzDecoder};
use flate2::Crc;

use super::MAX_ARTIFACT_BYTES;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TargetOs {
    Linux,
    MacOs,
    Windows,
}

impl TargetOs {
    pub const fn current() -> Self {
        #[cfg(target_os = "macos")]
        {
            Self::MacOs
        }
        #[cfg(target_os = "windows")]
        {
            Self::Windows
        }
        #[cfg(not(any(target_os = "macos", target_os = "windows")))]
        {
            Self::Linux
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum InstallKind {
    WindowsMsi,
    WindowsPortable,
    MacApp,
    MacPortable,
    LinuxAppImage,
    LinuxDeb,
    LinuxPortable,
    DevBuild,
}

impl InstallKind {
    pub const fn label(self) -> &'static str {
        match self {
            Self::WindowsMsi      => "Windows Installer (MSI)",
            Self::WindowsPortable => "Windows Portable",
            Self::MacApp          => "macOS App Bundle",
            Self::MacPortable     => "macOS Portable",
            Self::LinuxAppImage   => "Linux AppImage",
            Self::LinuxDeb        => "Debian / Ubuntu (.deb)",
            Self::LinuxPortable   => "Linux Portable",
            Self::DevBuild        => "Developer Build",
        }
    }

    pub const fn can_self_apply(self) -> bool {
        matches!(
            self,
            Self::WindowsMsi
                | Self::WindowsPortable
                | Self::MacApp
                | Self::MacPortable
                | Self::LinuxAppImage
                | Self::LinuxPortable
        )
    }

    /// Preferred manifest artifact keys for this install type, in priority order.
    pub const fn artifact_keys(self) -> &'static [&'static str] {
        match self {
            Self::WindowsMsi      => &["windows-x86_64-msi"],
            Self::WindowsPortable => &["windows-x86_64-zip", "windows-x86_64-msi"],
            Self::MacApp          => &["macos-aarch64-app", "macos-aarch64-dmg"],
            Self::MacPortable     => &["macos-aarch64-tar", "macos-aarch64-dmg"],
            Self::LinuxAppImage   => &["linux-x86_64-appimage"],
            Self::LinuxDeb        => &["linux-x86_64-deb"],
            Self::LinuxPortable   => &["linux-x86_64-tar", "linux-x86_64-appimage"],
            Self::DevBuild => match TargetOs::current() {
                TargetOs::Windows => &["windows-x86_64-zip", "windows-x86_64-msi"],
                TargetOs::MacOs   => &["macos-aarch64-app", "macos-aarch64-tar"],
                TargetOs::Linux   => &["linux-x86_64-tar", "linux-x86_64-appimage"],
            },
        }
    }
}

/// Pure, testable install-kind detector.
pub fn detect_install_kind_from(
    os:              TargetOs,
    exe:             &Path,
    appimage_env:    Option<&Path>,
    is_debug:        bool,
    parent_writable: bool,
) -> InstallKind {
    let norm = exe.to_string_lossy().replace('\\', "/").to_ascii_lowercase();
    if is_debug || norm.contains("/target/debug/") || norm.contains("/target/release/") {
        return InstallKind::DevBuild;
    }

    match os {
        TargetOs::Linux => {
            if appimage_env.is_some_and(|p| !p.as_os_str().is_empty()) {
                return InstallKind::LinuxAppImage;
            }
            if norm.starts_with("/usr/bin/") || norm.starts_with("/usr/local/bin/") || !parent_writable {
                InstallKind::LinuxDeb
            } else {
                InstallKind::LinuxPortable
            }
        }
        TargetOs::MacOs => {
            if norm.contains(".app/contents/macos/") {
                InstallKind::MacApp
            } else {
                InstallKind::MacPortable
            }
        }
        TargetOs::Windows => {
            if norm.contains("/program files/") || norm.contains("/program files (x86)/") || !parent_writable {
                InstallKind::WindowsMsi
            } else {
                InstallKind::WindowsPortable
            }
        }
    }
}

/// Detect the running Phasic executable's install type at runtime.
pub fn detect_install_kind() -> InstallKind {
    let exe = match std::env::current_exe() {
        Ok(p)  => p,
        Err(_) => return InstallKind::DevBuild,
    };
    let appimage = std::env::var_os("APPIMAGE").map(PathBuf::from);
    let writable = exe.parent().is_some_and(is_dir_writable);
    detect_install_kind_from(
        TargetOs::current(),
        &exe,
        appimage.as_deref(),
        cfg!(debug_assertions),
        writable,
    )
}

/// Probe whether `dir` is writable by creating & immediately deleting a tiny probe file.
pub fn is_dir_writable(dir: &Path) -> bool {
    let probe = dir.join(format!(".phasic-write-probe-{}", std::process::id()));
    match std::fs::OpenOptions::new().write(true).create_new(true).open(&probe) {
        Ok(_) => {
            let _ = std::fs::remove_file(&probe);
            true
        }
        Err(_) => false,
    }
}

/// Locate the enclosing `*.app` bundle root if `exe` lives at `<Bundle>.app/Contents/MacOS/<bin>`.
pub fn enclosing_macos_app(exe: &Path) -> Option<PathBuf> {
    let macos_dir = exe.parent()?;
    if !macos_dir.file_name()?.to_str()?.eq_ignore_ascii_case("MacOS") {
        return None;
    }
    let contents_dir = macos_dir.parent()?;
    if !contents_dir.file_name()?.to_str()?.eq_ignore_ascii_case("Contents") {
        return None;
    }
    let app_dir = contents_dir.parent()?;
    let name = app_dir.file_name()?.to_str()?;
    if name.to_ascii_lowercase().ends_with(".app") {
        Some(app_dir.to_path_buf())
    } else {
        None
    }
}

// ── Executable magic validation ───────────────────────────────────────────────────────────

/// Confirm `path` begins with the expected native executable magic bytes before replacing
/// an installed binary (prevents HTML error pages or corrupt archives from bricking Phasic).
pub fn validate_executable_magic(path: &Path, expected_os: TargetOs) -> Result<(), String> {
    let mut f = std::fs::File::open(path)
        .map_err(|e| format!("cannot inspect staged binary {}: {e}", path.display()))?;
    let mut magic = [0u8; 4];
    let n = f
        .read(&mut magic)
        .map_err(|e| format!("cannot read staged binary header: {e}"))?;
    if n < 4 {
        return Err("staged binary is truncated (< 4 bytes)".into());
    }
    let ok = match expected_os {
        TargetOs::Linux   => magic == [0x7F, b'E', b'L', b'F'],
        TargetOs::Windows => magic[0] == b'M' && magic[1] == b'Z',
        TargetOs::MacOs   => matches!(
            magic,
            [0xFE, 0xED, 0xFA, 0xCF]
                | [0xCF, 0xFA, 0xED, 0xFE]
                | [0xFE, 0xED, 0xFA, 0xCE]
                | [0xCE, 0xFA, 0xED, 0xFE]
                | [0xCA, 0xFE, 0xBA, 0xBE]
                | [0xBE, 0xBA, 0xFE, 0xCA]
        ),
    };
    if !ok {
        return Err(format!(
            "staged file does not have a valid {:?} executable header ({magic:02X?})",
            expected_os
        ));
    }
    Ok(())
}

// ── Pure-Rust safe archive extractors ─────────────────────────────────────────────────────

fn is_safe_archive_rel(path: &Path) -> bool {
    let mut has_normal = false;
    for comp in path.components() {
        match comp {
            Component::Normal(_) => has_normal = true,
            Component::CurDir    => {}
            Component::ParentDir | Component::RootDir | Component::Prefix(_) => return false,
        }
    }
    has_normal
}

/// Extract a single regular file whose basename matches `expected_filename` (e.g. `"phasic"`)
/// from a `.tar.gz` archive into `dest`, rejecting symlinks, path traversal, and oversize files.
pub fn extract_tar_gz_binary(
    archive:           &Path,
    expected_filename: &str,
    dest:              &Path,
    max_bytes:         u64,
) -> Result<(), String> {
    if extract_tar_gz_optional_file(archive, expected_filename, dest, max_bytes)? {
        Ok(())
    } else {
        Err(format!(
            "archive {} did not contain expected binary {expected_filename:?}",
            archive.display()
        ))
    }
}

/// Extract an optional regular file whose basename matches `expected_filename` from a `.tar.gz`
/// archive into `dest`, returning `Ok(true)` if extracted or `Ok(false)` if absent.
pub fn extract_tar_gz_optional_file(
    archive:           &Path,
    expected_filename: &str,
    dest:              &Path,
    max_bytes:         u64,
) -> Result<bool, String> {
    let file = std::fs::File::open(archive)
        .map_err(|e| format!("cannot open archive {}: {e}", archive.display()))?;
    let mut ar = tar::Archive::new(GzDecoder::new(file));
    let entries = ar
        .entries()
        .map_err(|e| format!("invalid tar.gz archive: {e}"))?;

    let mut buf = vec![0u8; 1 << 16];
    for entry in entries {
        let mut entry = entry.map_err(|e| format!("corrupt tar entry: {e}"))?;
        let rel = entry
            .path()
            .map_err(|e| format!("invalid tar entry path: {e}"))?
            .into_owned();
        if !is_safe_archive_rel(&rel) {
            return Err(format!("refusing unsafe archive path: {}", rel.display()));
        }
        let etype = entry.header().entry_type();
        if !etype.is_file() {
            continue;
        }
        let matches = rel
            .file_name()
            .and_then(|s| s.to_str())
            .is_some_and(|n| n == expected_filename);
        if !matches {
            continue;
        }
        if let Some(parent) = dest.parent() {
            std::fs::create_dir_all(parent)
                .map_err(|e| format!("cannot create staging directory: {e}"))?;
        }
        let mut out = std::fs::File::create(dest)
            .map_err(|e| format!("cannot create staged file {}: {e}", dest.display()))?;
        let mut total = 0u64;
        loop {
            let n = entry
                .read(&mut buf)
                .map_err(|e| format!("failed reading file from archive: {e}"))?;
            if n == 0 {
                break;
            }
            total = total.saturating_add(n as u64);
            if total > max_bytes {
                drop(out);
                let _ = std::fs::remove_file(dest);
                return Err(format!("extracted file exceeds {max_bytes} byte safety limit"));
            }
            out.write_all(&buf[..n])
                .map_err(|e| format!("failed writing staged file: {e}"))?;
        }
        out.flush().map_err(|e| e.to_string())?;
        return Ok(true);
    }

    Ok(false)
}

/// Safely unpack a `Phasic.app` bundle from a `.tar.gz` archive into `dest_dir`, rejecting
/// symlinks, path traversal, or files outside `Phasic.app/`.
pub fn extract_tar_gz_app_bundle(
    archive:         &Path,
    dest_dir:        &Path,
    max_total_bytes: u64,
) -> Result<PathBuf, String> {
    let file = std::fs::File::open(archive)
        .map_err(|e| format!("cannot open app archive {}: {e}", archive.display()))?;
    std::fs::create_dir_all(dest_dir)
        .map_err(|e| format!("cannot create bundle staging dir: {e}"))?;
    let mut ar = tar::Archive::new(GzDecoder::new(file));
    let entries = ar
        .entries()
        .map_err(|e| format!("invalid tar.gz app archive: {e}"))?;

    let mut total_written = 0u64;
    let mut buf = vec![0u8; 1 << 16];
    let mut saw_bundle = false;

    for entry in entries {
        let mut entry = entry.map_err(|e| format!("corrupt tar entry: {e}"))?;
        let rel = entry
            .path()
            .map_err(|e| format!("invalid tar entry path: {e}"))?
            .into_owned();
        if !is_safe_archive_rel(&rel) {
            return Err(format!("refusing unsafe bundle path: {}", rel.display()));
        }
        let first = rel.components().next();
        if first != Some(Component::Normal(std::ffi::OsStr::new("Phasic.app"))) {
            return Err(format!(
                "unexpected path outside Phasic.app in bundle archive: {}",
                rel.display()
            ));
        }
        saw_bundle = true;
        let out_path = dest_dir.join(&rel);
        let etype = entry.header().entry_type();
        if etype.is_dir() {
            std::fs::create_dir_all(&out_path).map_err(|e| e.to_string())?;
        } else if etype.is_file() {
            if let Some(parent) = out_path.parent() {
                std::fs::create_dir_all(parent).map_err(|e| e.to_string())?;
            }
            let mut out = std::fs::File::create(&out_path).map_err(|e| e.to_string())?;
            loop {
                let n = entry.read(&mut buf).map_err(|e| e.to_string())?;
                if n == 0 {
                    break;
                }
                total_written = total_written.saturating_add(n as u64);
                if total_written > max_total_bytes {
                    return Err("app bundle archive exceeds safety size limit".into());
                }
                out.write_all(&buf[..n]).map_err(|e| e.to_string())?;
            }
            out.flush().map_err(|e| e.to_string())?;
            #[cfg(unix)]
            if let Ok(mode) = entry.header().mode() {
                use std::os::unix::fs::PermissionsExt;
                let _ = std::fs::set_permissions(&out_path, std::fs::Permissions::from_mode(mode & 0o777));
            }
        } else {
            return Err(format!(
                "refusing non-regular entry in app bundle archive: {}",
                rel.display()
            ));
        }
    }

    let bundle_root = dest_dir.join("Phasic.app");
    if !saw_bundle || !bundle_root.is_dir() {
        return Err("archive did not contain Phasic.app".into());
    }
    Ok(bundle_root)
}

/// Pure-Rust ZIP single-file extractor (supports Stored method 0 and Deflate method 8) with
/// CRC-32 verification, path-traversal rejection, and zip-bomb size cap.
pub fn extract_zip_binary(
    archive:           &Path,
    expected_filename: &str,
    dest:              &Path,
    max_bytes:         u64,
) -> Result<(), String> {
    let mut f = std::fs::File::open(archive)
        .map_err(|e| format!("cannot open zip archive {}: {e}", archive.display()))?;
    let file_len = f
        .metadata()
        .map_err(|e| format!("cannot stat zip archive: {e}"))?
        .len();
    if file_len < 22 {
        return Err("zip archive is too small".into());
    }

    // Locate End of Central Directory (EOCD) signature 0x06054b50 in the trailing <= 65 KiB.
    let tail_len = file_len.min(65_557) as usize;
    f.seek(SeekFrom::Start(file_len - tail_len as u64))
        .map_err(|e| e.to_string())?;
    let mut tail = vec![0u8; tail_len];
    f.read_exact(&mut tail).map_err(|e| e.to_string())?;

    let eocd_rel = (0..=tail_len.saturating_sub(22))
        .rev()
        .find(|&i| &tail[i..i + 4] == b"PK\x05\x06")
        .ok_or_else(|| "invalid zip: End of Central Directory not found".to_string())?;

    let cd_entries = u16::from_le_bytes([tail[eocd_rel + 10], tail[eocd_rel + 11]]) as usize;
    let cd_size = u32::from_le_bytes([
        tail[eocd_rel + 12],
        tail[eocd_rel + 13],
        tail[eocd_rel + 14],
        tail[eocd_rel + 15],
    ]) as usize;
    let cd_offset = u32::from_le_bytes([
        tail[eocd_rel + 16],
        tail[eocd_rel + 17],
        tail[eocd_rel + 18],
        tail[eocd_rel + 19],
    ]) as u64;

    if cd_size > 16 * 1024 * 1024 || cd_offset.saturating_add(cd_size as u64) > file_len {
        return Err("invalid zip: central directory bounds out of range".into());
    }

    f.seek(SeekFrom::Start(cd_offset)).map_err(|e| e.to_string())?;
    let mut cd = vec![0u8; cd_size];
    f.read_exact(&mut cd).map_err(|e| e.to_string())?;

    let mut pos = 0usize;
    for _ in 0..cd_entries {
        if pos + 46 > cd.len() || &cd[pos..pos + 4] != b"PK\x01\x02" {
            return Err("invalid zip: corrupt central directory header".into());
        }
        let method = u16::from_le_bytes([cd[pos + 10], cd[pos + 11]]);
        let expected_crc = u32::from_le_bytes([cd[pos + 16], cd[pos + 17], cd[pos + 18], cd[pos + 19]]);
        let comp_size = u32::from_le_bytes([cd[pos + 20], cd[pos + 21], cd[pos + 22], cd[pos + 23]]) as u64;
        let uncomp_size = u32::from_le_bytes([cd[pos + 24], cd[pos + 25], cd[pos + 26], cd[pos + 27]]) as u64;
        let name_len = u16::from_le_bytes([cd[pos + 28], cd[pos + 29]]) as usize;
        let extra_len = u16::from_le_bytes([cd[pos + 30], cd[pos + 31]]) as usize;
        let comment_len = u16::from_le_bytes([cd[pos + 32], cd[pos + 33]]) as usize;
        let local_offset = u32::from_le_bytes([cd[pos + 42], cd[pos + 43], cd[pos + 44], cd[pos + 45]]) as u64;

        let name_start = pos + 46;
        let name_end = name_start + name_len;
        if name_end + extra_len + comment_len > cd.len() {
            return Err("invalid zip: central directory entry truncated".into());
        }
        let raw_name = std::str::from_utf8(&cd[name_start..name_end])
            .map_err(|_| "invalid zip: non-UTF8 filename".to_string())?;
        pos = name_end + extra_len + comment_len;

        if raw_name.ends_with('/') {
            continue;
        }
        let rel_path = Path::new(raw_name);
        if !is_safe_archive_rel(rel_path) {
            return Err(format!("refusing unsafe zip path: {raw_name}"));
        }
        let matches = rel_path
            .file_name()
            .and_then(|s| s.to_str())
            .is_some_and(|n| n.eq_ignore_ascii_case(expected_filename));
        if !matches {
            continue;
        }
        if uncomp_size > max_bytes || comp_size > max_bytes {
            return Err(format!("zip entry exceeds {max_bytes} byte safety limit"));
        }

        // Read Local File Header to locate payload start.
        f.seek(SeekFrom::Start(local_offset)).map_err(|e| e.to_string())?;
        let mut lfh = [0u8; 30];
        f.read_exact(&mut lfh).map_err(|e| e.to_string())?;
        if &lfh[0..4] != b"PK\x03\x04" {
            return Err("invalid zip: corrupt local file header".into());
        }
        let l_name_len = u16::from_le_bytes([lfh[26], lfh[27]]) as u64;
        let l_extra_len = u16::from_le_bytes([lfh[28], lfh[29]]) as u64;
        let data_offset = local_offset
            .checked_add(30)
            .and_then(|v| v.checked_add(l_name_len))
            .and_then(|v| v.checked_add(l_extra_len))
            .ok_or_else(|| "invalid zip: data offset overflow".to_string())?;
        if data_offset.saturating_add(comp_size) > file_len {
            return Err("invalid zip: compressed payload exceeds archive size".into());
        }

        f.seek(SeekFrom::Start(data_offset)).map_err(|e| e.to_string())?;
        let limited = std::io::Read::by_ref(&mut f).take(comp_size);
        let mut decoder: Box<dyn Read> = match method {
            0 => Box::new(limited),
            8 => Box::new(DeflateDecoder::new(limited)),
            m => return Err(format!("unsupported zip compression method {m}")),
        };

        if let Some(parent) = dest.parent() {
            std::fs::create_dir_all(parent).map_err(|e| e.to_string())?;
        }
        let mut out = std::fs::File::create(dest).map_err(|e| e.to_string())?;
        let mut crc = Crc::new();
        let mut written = 0u64;
        let mut buf = vec![0u8; 1 << 16];
        loop {
            let n = decoder
                .read(&mut buf)
                .map_err(|e| format!("failed decompressing zip entry: {e}"))?;
            if n == 0 {
                break;
            }
            written = written.saturating_add(n as u64);
            if written > max_bytes {
                drop(out);
                let _ = std::fs::remove_file(dest);
                return Err(format!("decompressed zip entry exceeds {max_bytes} byte limit"));
            }
            crc.update(&buf[..n]);
            out.write_all(&buf[..n]).map_err(|e| e.to_string())?;
        }
        out.flush().map_err(|e| e.to_string())?;
        if written != uncomp_size {
            let _ = std::fs::remove_file(dest);
            return Err(format!(
                "zip size mismatch: expected {uncomp_size} bytes, got {written}"
            ));
        }
        if crc.sum() != expected_crc {
            let _ = std::fs::remove_file(dest);
            return Err("zip CRC-32 mismatch (corrupt archive)".into());
        }
        return Ok(());
    }

    Err(format!(
        "zip archive {} did not contain {expected_filename:?}",
        archive.display()
    ))
}

// ── Atomic swap, rollback, relaunch & cleanup ─────────────────────────────────────────────

fn append_os(path: &Path, suffix: &str) -> PathBuf {
    let mut s = path.as_os_str().to_os_string();
    s.push(suffix);
    PathBuf::from(s)
}

fn apply_unix_file_swap(new_file: &Path, target: &Path, mode: u32) -> Result<(), String> {
    let parent = target
        .parent()
        .ok_or_else(|| format!("target path {} has no parent directory", target.display()))?;
    let staged = parent.join(format!(".phasic-update-{}.bin", std::process::id()));
    std::fs::copy(new_file, &staged)
        .map_err(|e| format!("cannot stage update in {}: {e}", parent.display()))?;
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        if let Err(e) = std::fs::set_permissions(&staged, std::fs::Permissions::from_mode(mode)) {
            let _ = std::fs::remove_file(&staged);
            return Err(format!("cannot set file permissions: {e}"));
        }
    }
    #[cfg(not(unix))]
    let _ = mode;
    if let Err(e) = std::fs::rename(&staged, target) {
        let _ = std::fs::remove_file(&staged);
        return Err(format!("atomic replace of {} failed: {e}", target.display()));
    }
    Ok(())
}

/// Atomically replace `target_exe` on Unix (Linux portable / AppImage / macOS portable) by
/// staging in `target_exe`'s own directory (same filesystem), setting `0o755`, and renaming.
pub fn apply_unix_binary_swap(new_bin: &Path, target_exe: &Path) -> Result<(), String> {
    apply_unix_file_swap(new_bin, target_exe, 0o755)
}

/// Atomically swap a Windows portable executable (Windows allows renaming a running `.exe`
/// to `.old`, then moving the new `.exe` into place; rolls back immediately if step 2 fails).
pub fn apply_windows_portable_swap(new_exe: &Path, target_exe: &Path) -> Result<(), String> {
    let parent = target_exe
        .parent()
        .ok_or_else(|| format!("target path {} has no parent directory", target_exe.display()))?;
    let staged = parent.join(format!(".phasic-update-{}.exe", std::process::id()));
    let backup = append_os(target_exe, ".old");
    std::fs::copy(new_exe, &staged)
        .map_err(|e| format!("cannot stage update in {}: {e}", parent.display()))?;
    if backup.exists() {
        let _ = std::fs::remove_file(&backup);
    }
    if let Err(e) = std::fs::rename(target_exe, &backup) {
        let _ = std::fs::remove_file(&staged);
        return Err(format!("cannot move current executable aside: {e}"));
    }
    if let Err(e) = std::fs::rename(&staged, target_exe) {
        let _ = std::fs::rename(&backup, target_exe);
        let _ = std::fs::remove_file(&staged);
        return Err(format!("cannot move updated executable into place (rolled back): {e}"));
    }
    Ok(())
}

/// Atomically swap a macOS `Phasic.app` bundle with rollback on failure.
pub fn apply_macos_app_swap(new_app: &Path, current_app: &Path) -> Result<(), String> {
    let parent = current_app
        .parent()
        .ok_or_else(|| format!("bundle path {} has no parent directory", current_app.display()))?;
    let backup = parent.join(".Phasic.app.old");
    if backup.exists() {
        let _ = std::fs::remove_dir_all(&backup);
    }
    std::fs::rename(current_app, &backup)
        .map_err(|e| format!("cannot move existing Phasic.app aside: {e}"))?;
    if let Err(e) = std::fs::rename(new_app, current_app) {
        let _ = std::fs::rename(&backup, current_app);
        return Err(format!("cannot install new Phasic.app (rolled back): {e}"));
    }
    let _ = std::fs::remove_dir_all(&backup);
    Ok(())
}

/// Strip a Windows `\\?\` or `\\?\UNC\` verbatim prefix so paths can be passed safely to
/// `msiexec.exe` and `Start-Process` (`ShellExecuteEx`).
pub(crate) fn strip_windows_verbatim_prefix(path: &Path) -> PathBuf {
    let Some(s) = path.to_str() else {
        return path.to_path_buf();
    };
    if let Some(rest) = s.strip_prefix(r"\\?\UNC\") {
        return PathBuf::from(format!(r"\\{rest}"));
    }
    let bytes = s.as_bytes();
    if bytes.len() >= 6 && &bytes[..4] == br"\\?\" && bytes[4].is_ascii_alphabetic() && bytes[5] == b':' {
        return PathBuf::from(&s[4..]);
    }
    path.to_path_buf()
}

fn windows_powershell_path_from(system_root: Option<&Path>) -> PathBuf {
    if let Some(root) = system_root {
        let candidate = root
            .join("System32")
            .join("WindowsPowerShell")
            .join("v1.0")
            .join("powershell.exe");
        if candidate.is_file() {
            return candidate;
        }
    }
    PathBuf::from("powershell.exe")
}

fn windows_powershell_path() -> PathBuf {
    let root = std::env::var_os("SystemRoot").map(PathBuf::from);
    windows_powershell_path_from(root.as_deref())
}

fn process_stem_for(exe: &Path) -> String {
    exe.file_stem()
        .and_then(|s| s.to_str())
        .filter(|s| !s.is_empty())
        .unwrap_or("phasic")
        .to_string()
}

fn configure_hidden_detached_helper(cmd: &mut std::process::Command) {
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        const CREATE_NO_WINDOW: u32 = 0x0800_0000;
        const CREATE_NEW_PROCESS_GROUP: u32 = 0x0000_0200;
        cmd.creation_flags(CREATE_NO_WINDOW | CREATE_NEW_PROCESS_GROUP);
    }
    #[cfg(not(windows))]
    let _ = cmd;
}

fn configure_detached_gui(cmd: &mut std::process::Command) {
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        const CREATE_NEW_PROCESS_GROUP: u32 = 0x0000_0200;
        cmd.creation_flags(CREATE_NEW_PROCESS_GROUP);
    }
    #[cfg(not(windows))]
    let _ = cmd;
}

/// Inline Windows PowerShell script that waits for the exiting Phasic process, runs
/// `msiexec.exe /i "<msi>" /qb /norestart`, and relaunches Phasic as the current user
/// if the installer succeeds (exit code 0 or 3010).
///
/// All dynamic values (`PHASIC_UPDATE_PID`, `PHASIC_UPDATE_PROC_NAME`, `PHASIC_UPDATE_MSI`,
/// `PHASIC_UPDATE_EXE`) are supplied via environment variables — never interpolated into script
/// text — and the script contains no double quotes or newlines so Win32 argv quoting passes it
/// verbatim.
pub(crate) const WINDOWS_MSI_RELAUNCH_SCRIPT: &str = "\
Get-Process -Id $env:PHASIC_UPDATE_PID -ErrorAction SilentlyContinue \
| Where-Object { $_.ProcessName -ieq $env:PHASIC_UPDATE_PROC_NAME } \
| Wait-Process -Timeout 15 -ErrorAction SilentlyContinue; \
$msiexec = Join-Path $env:SystemRoot 'System32\\msiexec.exe'; \
if (-not (Test-Path -LiteralPath $msiexec)) { $msiexec = 'msiexec.exe' }; \
$p = Start-Process -FilePath $msiexec -ArgumentList ('/i ' + [char]34 + $env:PHASIC_UPDATE_MSI + [char]34 + ' /qb /norestart') -Wait -PassThru; \
if ($p -and ($p.ExitCode -eq 0 -or $p.ExitCode -eq 3010)) { \
$exe = $env:PHASIC_UPDATE_EXE; \
if (-not $exe -or -not (Test-Path -LiteralPath $exe)) { $exe = Join-Path $env:ProgramFiles 'Phasic\\phasic.exe' }; \
if (Test-Path -LiteralPath $exe) { Start-Process -FilePath $exe -WorkingDirectory (Split-Path -Parent $exe) -WindowStyle Normal } \
}";

/// Inline Windows PowerShell script for Portable installs that waits for the exiting Phasic
/// process, deletes the `.old` backup once unlocked, and relaunches the new `phasic.exe`.
pub(crate) const WINDOWS_PORTABLE_RELAUNCH_SCRIPT: &str = "\
Get-Process -Id $env:PHASIC_UPDATE_PID -ErrorAction SilentlyContinue \
| Where-Object { $_.ProcessName -ieq $env:PHASIC_UPDATE_PROC_NAME } \
| Wait-Process -Timeout 15 -ErrorAction SilentlyContinue; \
if ($env:PHASIC_UPDATE_OLD -and (Test-Path -LiteralPath $env:PHASIC_UPDATE_OLD)) { \
Remove-Item -LiteralPath $env:PHASIC_UPDATE_OLD -Force -ErrorAction SilentlyContinue \
}; \
if ($env:PHASIC_UPDATE_EXE -and (Test-Path -LiteralPath $env:PHASIC_UPDATE_EXE)) { \
Start-Process -FilePath $env:PHASIC_UPDATE_EXE -WorkingDirectory (Split-Path -Parent $env:PHASIC_UPDATE_EXE) -WindowStyle Normal \
}";

/// Launch the Windows MSI installer directly with native progress UI (`/qb /norestart`).
pub fn launch_windows_msi(msi_path: &Path) -> Result<(), String> {
    let clean_msi = strip_windows_verbatim_prefix(msi_path);
    let mut cmd = std::process::Command::new("msiexec.exe");
    cmd.arg("/i")
        .arg(&clean_msi)
        .arg("/qb")
        .arg("/norestart")
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::null());
    configure_detached_gui(&mut cmd);
    cmd.spawn()
        .map(|_| ())
        .map_err(|e| format!("could not launch msiexec.exe: {e}"))
}

/// Launch a hidden detached Windows PowerShell helper that waits for the exiting Phasic process,
/// runs `msiexec.exe /i "<msi>" /qb /norestart`, and relaunches `relaunch_exe` unelevated once
/// the upgrade succeeds. Falls back to [`launch_windows_msi`] if PowerShell cannot be spawned.
pub fn launch_windows_msi_and_relaunch(msi_path: &Path, relaunch_exe: &Path) -> Result<(), String> {
    let clean_msi = strip_windows_verbatim_prefix(msi_path);
    let clean_exe = strip_windows_verbatim_prefix(relaunch_exe);
    let mut cmd = std::process::Command::new(windows_powershell_path());
    cmd.args([
        "-NoProfile",
        "-NonInteractive",
        "-WindowStyle",
        "Hidden",
        "-Command",
        WINDOWS_MSI_RELAUNCH_SCRIPT,
    ])
    .env("PHASIC_UPDATE_PID", std::process::id().to_string())
    .env("PHASIC_UPDATE_PROC_NAME", process_stem_for(&clean_exe))
    .env("PHASIC_UPDATE_MSI", &clean_msi)
    .env("PHASIC_UPDATE_EXE", &clean_exe)
    .stdin(Stdio::null())
    .stdout(Stdio::null())
    .stderr(Stdio::null());
    configure_hidden_detached_helper(&mut cmd);
    match cmd.spawn() {
        Ok(_) => Ok(()),
        Err(_) => launch_windows_msi(&clean_msi),
    }
}

fn launch_windows_portable_relaunch(relaunch_exe: &Path) -> Result<(), String> {
    let clean_exe = strip_windows_verbatim_prefix(relaunch_exe);
    let clean_old = strip_windows_verbatim_prefix(&append_os(relaunch_exe, ".old"));
    let mut cmd = std::process::Command::new(windows_powershell_path());
    cmd.args([
        "-NoProfile",
        "-NonInteractive",
        "-WindowStyle",
        "Hidden",
        "-Command",
        WINDOWS_PORTABLE_RELAUNCH_SCRIPT,
    ])
    .env("PHASIC_UPDATE_PID", std::process::id().to_string())
    .env("PHASIC_UPDATE_PROC_NAME", process_stem_for(&clean_exe))
    .env("PHASIC_UPDATE_EXE", &clean_exe)
    .env("PHASIC_UPDATE_OLD", &clean_old)
    .stdin(Stdio::null())
    .stdout(Stdio::null())
    .stderr(Stdio::null());
    configure_hidden_detached_helper(&mut cmd);
    cmd.spawn()
        .map(|_| ())
        .map_err(|e| format!("could not spawn Windows relaunch helper: {e}"))
}

/// Best-effort startup cleanup of leftover `.old` backups and `.phasic-update-*` staging files.
pub fn cleanup_stale_backups() {
    let Ok(exe) = std::env::current_exe() else { return };
    let old = append_os(&exe, ".old");
    if old.is_file() && std::fs::remove_file(&old).is_err() {
        #[cfg(windows)]
        {
            let old_retry = old.clone();
            let _ = std::thread::Builder::new()
                .name("phasic-old-cleanup".into())
                .spawn(move || {
                    for _ in 0..5 {
                        std::thread::sleep(std::time::Duration::from_millis(400));
                        if !old_retry.exists() || std::fs::remove_file(&old_retry).is_ok() {
                            break;
                        }
                    }
                });
        }
    }
    if let Some(parent) = exe.parent() {
        if let Ok(rd) = std::fs::read_dir(parent) {
            for entry in rd.flatten() {
                let name = entry.file_name();
                let s = name.to_string_lossy();
                if s.starts_with(".phasic-update-") {
                    let p = entry.path();
                    if p.is_dir() {
                        let _ = std::fs::remove_dir_all(&p);
                    } else {
                        let _ = std::fs::remove_file(&p);
                    }
                }
            }
        }
    }
    if let Some(app) = enclosing_macos_app(&exe) {
        if let Some(parent) = app.parent() {
            let old_app = parent.join(".Phasic.app.old");
            if old_app.is_dir() {
                let _ = std::fs::remove_dir_all(&old_app);
            }
        }
    }
}

/// Outcome of applying a verified downloaded update artifact.
#[derive(Clone, Debug)]
pub enum ApplyOutcome {
    /// Update was applied (or MSI launched); caller should close the app now.
    RestartNow { relaunch_path: Option<PathBuf> },
    /// Update was downloaded & verified, but OS packaging requires user action (e.g. `.deb`).
    ManualAction {
        downloaded_path: PathBuf,
        command_hint:    Option<String>,
        message:         String,
    },
}

/// Apply a verified downloaded artifact according to `kind` and `artifact_key`.
pub fn apply_downloaded_update(
    kind:         InstallKind,
    artifact_key: &str,
    downloaded:   &Path,
) -> Result<ApplyOutcome, String> {
    let exe = std::env::current_exe()
        .map_err(|e| format!("cannot locate running executable: {e}"))?;

    match (kind, artifact_key) {
        (InstallKind::WindowsMsi, "windows-x86_64-msi") => {
            launch_windows_msi_and_relaunch(downloaded, &exe)?;
            Ok(ApplyOutcome::RestartNow { relaunch_path: None })
        }
        (InstallKind::WindowsPortable, "windows-x86_64-zip") => {
            let tmp_exe = downloaded.with_extension("extracted.exe");
            extract_zip_binary(downloaded, "phasic.exe", &tmp_exe, MAX_ARTIFACT_BYTES)?;
            validate_executable_magic(&tmp_exe, TargetOs::Windows)?;
            apply_windows_portable_swap(&tmp_exe, &exe)?;
            let _ = std::fs::remove_file(&tmp_exe);
            Ok(ApplyOutcome::RestartNow { relaunch_path: Some(exe) })
        }
        (InstallKind::LinuxAppImage, "linux-x86_64-appimage") => {
            let appimage = std::env::var_os("APPIMAGE")
                .map(PathBuf::from)
                .filter(|p| !p.as_os_str().is_empty())
                .ok_or_else(|| "APPIMAGE environment variable is not set".to_string())?;
            validate_executable_magic(downloaded, TargetOs::Linux)?;
            if !appimage.parent().is_some_and(is_dir_writable) {
                return Ok(ApplyOutcome::ManualAction {
                    downloaded_path: downloaded.to_path_buf(),
                    command_hint:    Some(format!(
                        "chmod +x '{}' && mv '{}' '{}'",
                        downloaded.display(),
                        downloaded.display(),
                        appimage.display()
                    )),
                    message: "AppImage directory is not writable. Replace it manually using the verified file below.".into(),
                });
            }
            apply_unix_binary_swap(downloaded, &appimage)?;
            Ok(ApplyOutcome::RestartNow { relaunch_path: Some(appimage) })
        }
        (InstallKind::LinuxPortable, "linux-x86_64-tar") => {
            let tmp_bin = downloaded.with_extension("extracted");
            extract_tar_gz_binary(downloaded, "phasic", &tmp_bin, MAX_ARTIFACT_BYTES)?;
            validate_executable_magic(&tmp_bin, TargetOs::Linux)?;
            // AI Build portable tarballs also ship `libonnxruntime.so`; refresh it atomically if present.
            let tmp_ort = downloaded.with_extension("extracted.ort.so");
            if extract_tar_gz_optional_file(downloaded, "libonnxruntime.so", &tmp_ort, MAX_ARTIFACT_BYTES)? {
                validate_executable_magic(&tmp_ort, TargetOs::Linux)?;
                if let Some(parent) = exe.parent() {
                    let swap_res = apply_unix_file_swap(&tmp_ort, &parent.join("libonnxruntime.so"), 0o644);
                    let _ = std::fs::remove_file(&tmp_ort);
                    swap_res?;
                } else {
                    let _ = std::fs::remove_file(&tmp_ort);
                }
            }
            apply_unix_binary_swap(&tmp_bin, &exe)?;
            let _ = std::fs::remove_file(&tmp_bin);
            Ok(ApplyOutcome::RestartNow { relaunch_path: Some(exe) })
        }
        (InstallKind::LinuxDeb, "linux-x86_64-deb") => Ok(ApplyOutcome::ManualAction {
            downloaded_path: downloaded.to_path_buf(),
            command_hint:    Some(format!("sudo apt install '{}'", downloaded.display())),
            message:         "Verified .deb package downloaded. Install it with apt to keep dpkg in sync:".into(),
        }),
        (InstallKind::MacApp, "macos-aarch64-app") => {
            let Some(current_app) = enclosing_macos_app(&exe) else {
                return Ok(ApplyOutcome::ManualAction {
                    downloaded_path: downloaded.to_path_buf(),
                    command_hint:    None,
                    message:         "Verified macOS update archive downloaded. Open the folder to replace Phasic.app.".into(),
                });
            };
            let Some(parent) = current_app.parent() else {
                return Err("Phasic.app has no parent directory".into());
            };
            if !is_dir_writable(parent) {
                return Ok(ApplyOutcome::ManualAction {
                    downloaded_path: downloaded.to_path_buf(),
                    command_hint:    None,
                    message:         format!(
                        "{} requires administrator permission. Open the downloaded archive to drag Phasic.app into Applications.",
                        parent.display()
                    ),
                });
            }
            let stage_dir = parent.join(format!(".phasic-update-{}", std::process::id()));
            let new_app = extract_tar_gz_app_bundle(downloaded, &stage_dir, MAX_ARTIFACT_BYTES)?;
            let new_bin = new_app.join("Contents/MacOS/phasic");
            validate_executable_magic(&new_bin, TargetOs::MacOs)?;
            let res = apply_macos_app_swap(&new_app, &current_app);
            let _ = std::fs::remove_dir_all(&stage_dir);
            res?;
            Ok(ApplyOutcome::RestartNow { relaunch_path: Some(current_app) })
        }
        (InstallKind::MacPortable, "macos-aarch64-tar") => {
            let tmp_bin = downloaded.with_extension("extracted");
            extract_tar_gz_binary(downloaded, "phasic", &tmp_bin, MAX_ARTIFACT_BYTES)?;
            validate_executable_magic(&tmp_bin, TargetOs::MacOs)?;
            apply_unix_binary_swap(&tmp_bin, &exe)?;
            let _ = std::fs::remove_file(&tmp_bin);
            Ok(ApplyOutcome::RestartNow { relaunch_path: Some(exe) })
        }
        _ => Ok(ApplyOutcome::ManualAction {
            downloaded_path: downloaded.to_path_buf(),
            command_hint:    None,
            message:         "Verified update downloaded. Open the folder to install manually.".into(),
        }),
    }
}

/// Spawn the newly installed Phasic binary or macOS `.app` bundle detached before exiting.
pub fn relaunch_executable(kind: InstallKind, path: &Path) -> Result<(), String> {
    if kind == InstallKind::MacApp {
        std::process::Command::new("open")
            .arg("-n")
            .arg(path)
            .spawn()
            .map(|_| ())
            .map_err(|e| format!("could not relaunch {}: {e}", path.display()))
    } else if kind == InstallKind::WindowsPortable {
        if launch_windows_portable_relaunch(path).is_ok() {
            return Ok(());
        }
        let clean_path = strip_windows_verbatim_prefix(path);
        let mut cmd = std::process::Command::new(&clean_path);
        if let Some(parent) = clean_path.parent() {
            cmd.current_dir(parent);
        }
        cmd.stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::null());
        configure_detached_gui(&mut cmd);
        cmd.spawn()
            .map(|_| ())
            .map_err(|e| format!("could not relaunch {}: {e}", clean_path.display()))
    } else {
        std::process::Command::new(path)
            .spawn()
            .map(|_| ())
            .map_err(|e| format!("could not relaunch {}: {e}", path.display()))
    }
}

/// Open the folder containing `path` in the OS file manager.
pub fn reveal_in_file_manager(path: &Path) {
    let dir = path.parent().unwrap_or(path);
    #[cfg(target_os = "macos")]
    let _ = std::process::Command::new("open").arg(dir).spawn();
    #[cfg(target_os = "windows")]
    let _ = std::process::Command::new("explorer").arg(dir).spawn();
    #[cfg(all(unix, not(target_os = "macos")))]
    let _ = std::process::Command::new("xdg-open").arg(dir).spawn();
}

#[cfg(test)]
mod tests {
    use super::*;
    use flate2::write::{DeflateEncoder, GzEncoder};
    use flate2::Compression;

    #[test]
    fn detect_install_kind_covers_all_platforms() {
        assert_eq!(
            detect_install_kind_from(
                TargetOs::Linux,
                Path::new("/tmp/.mount_phasic/usr/bin/phasic"),
                Some(Path::new("/home/u/Apps/Phasic.AppImage")),
                false,
                true,
            ),
            InstallKind::LinuxAppImage
        );
        assert_eq!(
            detect_install_kind_from(TargetOs::Linux, Path::new("/usr/bin/phasic"), None, false, false),
            InstallKind::LinuxDeb
        );
        assert_eq!(
            detect_install_kind_from(TargetOs::Linux, Path::new("/home/u/phasic/phasic"), None, false, true),
            InstallKind::LinuxPortable
        );
        assert_eq!(
            detect_install_kind_from(
                TargetOs::MacOs,
                Path::new("/Applications/Phasic.app/Contents/MacOS/phasic"),
                None,
                false,
                true,
            ),
            InstallKind::MacApp
        );
        assert_eq!(
            detect_install_kind_from(
                TargetOs::Windows,
                Path::new("C:\\Program Files\\Phasic\\phasic.exe"),
                None,
                false,
                false,
            ),
            InstallKind::WindowsMsi
        );
        assert_eq!(
            detect_install_kind_from(
                TargetOs::Windows,
                Path::new("D:\\Tools\\Phasic\\phasic.exe"),
                None,
                false,
                true,
            ),
            InstallKind::WindowsPortable
        );
        assert_eq!(
            detect_install_kind_from(
                TargetOs::Linux,
                Path::new("/home/u/Phasic/target/debug/phasic"),
                None,
                true,
                true,
            ),
            InstallKind::DevBuild
        );
    }

    #[test]
    fn validate_magic_checks_elf_pe_macho_and_rejects_html() {
        let dir = std::env::temp_dir().join(format!("phasic-magic-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();

        let elf = dir.join("elf");
        std::fs::write(&elf, b"\x7fELF\x02\x01\x01\x00").unwrap();
        validate_executable_magic(&elf, TargetOs::Linux).unwrap();
        assert!(validate_executable_magic(&elf, TargetOs::Windows).is_err());

        let pe = dir.join("pe.exe");
        std::fs::write(&pe, b"MZ\x90\x00\x03\x00").unwrap();
        validate_executable_magic(&pe, TargetOs::Windows).unwrap();
        assert!(validate_executable_magic(&pe, TargetOs::Linux).is_err());

        let macho = dir.join("macho");
        std::fs::write(&macho, [0xCF, 0xFA, 0xED, 0xFE, 0, 0]).unwrap();
        validate_executable_magic(&macho, TargetOs::MacOs).unwrap();

        let html = dir.join("err.html");
        std::fs::write(&html, b"<html>404</html>").unwrap();
        assert!(validate_executable_magic(&html, TargetOs::Linux).is_err());

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn tar_gz_extract_succeeds_and_rejects_oversize() {
        let dir = std::env::temp_dir().join(format!("phasic-targz-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();

        let tgz = dir.join("phasic.tar.gz");
        let payload = b"\x7fELFfake-binary-body-1234567890";
        {
            let f = std::fs::File::create(&tgz).unwrap();
            let enc = GzEncoder::new(f, Compression::default());
            let mut builder = tar::Builder::new(enc);
            let mut hdr = tar::Header::new_gnu();
            hdr.set_size(payload.len() as u64);
            hdr.set_mode(0o755);
            hdr.set_cksum();
            builder.append_data(&mut hdr, "phasic/phasic", &payload[..]).unwrap();
            builder.into_inner().unwrap().finish().unwrap();
        }

        let out = dir.join("extracted");
        extract_tar_gz_binary(&tgz, "phasic", &out, 1024).unwrap();
        assert_eq!(std::fs::read(&out).unwrap(), payload);
        validate_executable_magic(&out, TargetOs::Linux).unwrap();

        // Exceeding max_bytes must fail cleanly
        let too_big = dir.join("too_big");
        assert!(extract_tar_gz_binary(&tgz, "phasic", &too_big, 8).is_err());
        assert!(!too_big.exists());

        // Optional file absent -> Ok(false)
        let missing_ort = dir.join("missing.so");
        assert!(!extract_tar_gz_optional_file(&tgz, "libonnxruntime.so", &missing_ort, 1024).unwrap());
        assert!(!missing_ort.exists());

        // Optional file present (AI Build portable tarball) -> Ok(true) + ELF valid
        let ai_tgz = dir.join("phasic-ai.tar.gz");
        let ort_payload = b"\x7fELFfake-onnxruntime-so";
        {
            let f = std::fs::File::create(&ai_tgz).unwrap();
            let enc = GzEncoder::new(f, Compression::default());
            let mut builder = tar::Builder::new(enc);
            for (name, bytes, mode) in [
                ("phasic/phasic", &payload[..], 0o755),
                ("phasic/libonnxruntime.so", &ort_payload[..], 0o644),
            ] {
                let mut hdr = tar::Header::new_gnu();
                hdr.set_size(bytes.len() as u64);
                hdr.set_mode(mode);
                hdr.set_cksum();
                builder.append_data(&mut hdr, name, bytes).unwrap();
            }
            builder.into_inner().unwrap().finish().unwrap();
        }
        let extracted_ort = dir.join("extracted_ort.so");
        assert!(extract_tar_gz_optional_file(&ai_tgz, "libonnxruntime.so", &extracted_ort, 1024).unwrap());
        assert_eq!(std::fs::read(&extracted_ort).unwrap(), ort_payload);
        validate_executable_magic(&extracted_ort, TargetOs::Linux).unwrap();

        let _ = std::fs::remove_dir_all(&dir);
    }

    fn build_test_zip(entry_name: &str, payload: &[u8], deflate: bool) -> Vec<u8> {
        let mut crc = Crc::new();
        crc.update(payload);
        let crc_val = crc.sum();

        let (method, comp): (u16, Vec<u8>) = if deflate {
            let mut enc = DeflateEncoder::new(Vec::new(), Compression::default());
            enc.write_all(payload).unwrap();
            (8, enc.finish().unwrap())
        } else {
            (0, payload.to_vec())
        };

        let name_bytes = entry_name.as_bytes();
        let mut zip = Vec::new();
        // Local file header
        zip.extend_from_slice(b"PK\x03\x04");
        zip.extend_from_slice(&20u16.to_le_bytes()); // version
        zip.extend_from_slice(&0u16.to_le_bytes());  // flags
        zip.extend_from_slice(&method.to_le_bytes());
        zip.extend_from_slice(&0u32.to_le_bytes());  // mod time/date
        zip.extend_from_slice(&crc_val.to_le_bytes());
        zip.extend_from_slice(&(comp.len() as u32).to_le_bytes());
        zip.extend_from_slice(&(payload.len() as u32).to_le_bytes());
        zip.extend_from_slice(&(name_bytes.len() as u16).to_le_bytes());
        zip.extend_from_slice(&0u16.to_le_bytes());  // extra len
        zip.extend_from_slice(name_bytes);
        zip.extend_from_slice(&comp);

        let cd_offset = zip.len() as u32;
        // Central directory header
        zip.extend_from_slice(b"PK\x01\x02");
        zip.extend_from_slice(&20u16.to_le_bytes());
        zip.extend_from_slice(&20u16.to_le_bytes());
        zip.extend_from_slice(&0u16.to_le_bytes());
        zip.extend_from_slice(&method.to_le_bytes());
        zip.extend_from_slice(&0u32.to_le_bytes());
        zip.extend_from_slice(&crc_val.to_le_bytes());
        zip.extend_from_slice(&(comp.len() as u32).to_le_bytes());
        zip.extend_from_slice(&(payload.len() as u32).to_le_bytes());
        zip.extend_from_slice(&(name_bytes.len() as u16).to_le_bytes());
        zip.extend_from_slice(&0u16.to_le_bytes());
        zip.extend_from_slice(&0u16.to_le_bytes());
        zip.extend_from_slice(&0u16.to_le_bytes());
        zip.extend_from_slice(&0u16.to_le_bytes());
        zip.extend_from_slice(&0u32.to_le_bytes());
        zip.extend_from_slice(&0u32.to_le_bytes()); // local header offset
        zip.extend_from_slice(name_bytes);

        let cd_size = zip.len() as u32 - cd_offset;
        // EOCD
        zip.extend_from_slice(b"PK\x05\x06");
        zip.extend_from_slice(&0u16.to_le_bytes());
        zip.extend_from_slice(&0u16.to_le_bytes());
        zip.extend_from_slice(&1u16.to_le_bytes());
        zip.extend_from_slice(&1u16.to_le_bytes());
        zip.extend_from_slice(&cd_size.to_le_bytes());
        zip.extend_from_slice(&cd_offset.to_le_bytes());
        zip.extend_from_slice(&0u16.to_le_bytes());
        zip
    }

    #[test]
    fn zip_extract_handles_stored_deflate_and_rejects_traversal() {
        let dir = std::env::temp_dir().join(format!("phasic-zip-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();

        let payload = b"MZ\x90\x00phasic-windows-binary-repeated-repeated-repeated";
        for (idx, deflate) in [false, true].into_iter().enumerate() {
            let zpath = dir.join(format!("pkg-{idx}.zip"));
            std::fs::write(&zpath, build_test_zip("phasic/phasic.exe", payload, deflate)).unwrap();
            let out = dir.join(format!("out-{idx}.exe"));
            extract_zip_binary(&zpath, "phasic.exe", &out, 4096).unwrap();
            assert_eq!(std::fs::read(&out).unwrap(), payload);
            validate_executable_magic(&out, TargetOs::Windows).unwrap();
        }

        // Path traversal must be rejected
        let evil = dir.join("evil.zip");
        std::fs::write(&evil, build_test_zip("../phasic.exe", payload, false)).unwrap();
        assert!(extract_zip_binary(&evil, "phasic.exe", &dir.join("never.exe"), 4096).is_err());

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn atomic_swaps_replace_target_cleanly() {
        let dir = std::env::temp_dir().join(format!("phasic-swap-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();

        let target = dir.join("phasic");
        let new_bin = dir.join("new_phasic");
        std::fs::write(&target, b"\x7fELF-old").unwrap();
        std::fs::write(&new_bin, b"\x7fELF-new-v031").unwrap();

        apply_unix_binary_swap(&new_bin, &target).unwrap();
        assert_eq!(std::fs::read(&target).unwrap(), b"\x7fELF-new-v031");

        // Windows portable swap creates .old backup and replaces target
        let wtarget = dir.join("phasic.exe");
        let wnew = dir.join("new_phasic.exe");
        std::fs::write(&wtarget, b"MZ-old").unwrap();
        std::fs::write(&wnew, b"MZ-new").unwrap();
        apply_windows_portable_swap(&wnew, &wtarget).unwrap();
        assert_eq!(std::fs::read(&wtarget).unwrap(), b"MZ-new");
        assert_eq!(std::fs::read(append_os(&wtarget, ".old")).unwrap(), b"MZ-old");

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn strip_windows_verbatim_prefix_handles_drive_unc_and_regular_paths() {
        assert_eq!(
            strip_windows_verbatim_prefix(Path::new(r"\\?\C:\Program Files\Phasic\phasic.exe")),
            PathBuf::from(r"C:\Program Files\Phasic\phasic.exe")
        );
        assert_eq!(
            strip_windows_verbatim_prefix(Path::new(r"\\?\UNC\server\share\Phasic\phasic.exe")),
            PathBuf::from(r"\\server\share\Phasic\phasic.exe")
        );
        assert_eq!(
            strip_windows_verbatim_prefix(Path::new(r"C:\Program Files\Phasic\phasic.exe")),
            PathBuf::from(r"C:\Program Files\Phasic\phasic.exe")
        );
        assert_eq!(
            strip_windows_verbatim_prefix(Path::new("/home/user/phasic")),
            PathBuf::from("/home/user/phasic")
        );
    }

    #[test]
    fn windows_relaunch_scripts_are_safe_single_line_and_env_driven() {
        for script in [WINDOWS_MSI_RELAUNCH_SCRIPT, WINDOWS_PORTABLE_RELAUNCH_SCRIPT] {
            assert!(!script.contains('"'), "script must not contain double quotes: {script}");
            assert!(!script.contains('\n'), "script must be single-line: {script}");
            assert!(!script.contains('\r'), "script must not contain CR: {script}");
            assert!(script.contains("$env:PHASIC_UPDATE_PID"));
            assert!(script.contains("$env:PHASIC_UPDATE_PROC_NAME"));
            assert!(script.contains("$env:PHASIC_UPDATE_EXE"));
            assert!(script.contains("Wait-Process"));
            assert!(script.contains("Start-Process"));
        }
        assert!(WINDOWS_MSI_RELAUNCH_SCRIPT.contains("$env:PHASIC_UPDATE_MSI"));
        assert!(WINDOWS_MSI_RELAUNCH_SCRIPT.contains("msiexec.exe"));
        assert!(WINDOWS_MSI_RELAUNCH_SCRIPT.contains("/qb /norestart"));
        assert!(WINDOWS_MSI_RELAUNCH_SCRIPT.contains("-Wait -PassThru"));
        assert!(WINDOWS_MSI_RELAUNCH_SCRIPT.contains("ExitCode"));

        assert!(WINDOWS_PORTABLE_RELAUNCH_SCRIPT.contains("$env:PHASIC_UPDATE_OLD"));
        assert!(WINDOWS_PORTABLE_RELAUNCH_SCRIPT.contains("Remove-Item"));
    }

    #[test]
    fn windows_powershell_path_prefers_existing_system_binary() {
        let dir = std::env::temp_dir().join(format!("phasic-pspath-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let ps = dir
            .join("System32")
            .join("WindowsPowerShell")
            .join("v1.0")
            .join("powershell.exe");
        std::fs::create_dir_all(ps.parent().unwrap()).unwrap();
        std::fs::write(&ps, b"MZ").unwrap();

        assert_eq!(windows_powershell_path_from(Some(&dir)), ps);
        assert_eq!(
            windows_powershell_path_from(Some(&dir.join("missing"))),
            PathBuf::from("powershell.exe")
        );
        assert_eq!(
            windows_powershell_path_from(None),
            PathBuf::from("powershell.exe")
        );

        let _ = std::fs::remove_dir_all(&dir);
    }
}
