//! Non-blocking HTTPS update checker & streaming SHA-256 / Ed25519-verified downloader.

use std::io::{Read, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering::Relaxed};
use std::sync::mpsc::Receiver;
use std::sync::Arc;
use std::time::{Duration, Instant};

use sha2::{Digest, Sha256};

use super::install::InstallKind;
use super::{
    derive_sig_url, encode_hex, validate_url, verify_manifest_signature, ArtifactSpec, SemVer,
    UpdateChannel, UpdateManifest, MAX_ARTIFACT_BYTES, MAX_MANIFEST_BYTES, MAX_SIG_BYTES,
};

const CONNECT_TIMEOUT_SECS: u64 = 10;
const READ_TIMEOUT_SECS: u64 = 20;
const STALL_TIMEOUT_SECS: u64 = 30;
const MAX_DOWNLOAD_SECS: u64 = 15 * 60;

/// Shared progress & cancellation handle for an active update download.
pub struct UpdateProgress {
    bytes_done:  AtomicU64,
    bytes_total: AtomicU64,
    cancelled:   AtomicBool,
}

impl UpdateProgress {
    pub fn new(total: u64) -> Self {
        Self {
            bytes_done:  AtomicU64::new(0),
            bytes_total: AtomicU64::new(total),
            cancelled:   AtomicBool::new(false),
        }
    }

    pub fn cancel(&self) {
        self.cancelled.store(true, Relaxed);
    }

    pub fn is_cancelled(&self) -> bool {
        self.cancelled.load(Relaxed)
    }

    pub fn snapshot(&self) -> (u64, u64) {
        (self.bytes_done.load(Relaxed), self.bytes_total.load(Relaxed))
    }
}

#[derive(Clone, Debug)]
pub struct AvailableUpdate {
    pub manifest:        UpdateManifest,
    pub selected_key:    String,
    pub artifact:        ArtifactSpec,
    pub install_kind:    InstallKind,
    pub current_version: String,
}

#[derive(Clone, Debug)]
pub enum CheckOutcome {
    UpToDate { current: String, latest: String },
    Available(AvailableUpdate),
    Unconfigured,
}

#[derive(Clone, Debug)]
pub struct CheckOptions {
    pub channel:             UpdateChannel,
    pub manifest_url:        String,
    pub pubkey:              [u8; 32],
    pub current_version:     String,
    pub install_kind:        InstallKind,
    /// Optional bearer token hook for future authenticated AI Build updates (`phasicapp.com`).
    pub bearer_token:        Option<String>,
    pub allow_loopback_http: bool,
}

#[derive(Clone, Debug)]
pub struct DownloadOptions {
    pub bearer_token:        Option<String>,
    pub allow_loopback_http: bool,
}

struct FileGuard(Option<PathBuf>);
impl Drop for FileGuard {
    fn drop(&mut self) {
        if let Some(p) = self.0.take() {
            let _ = std::fs::remove_file(p);
        }
    }
}

fn http_agent() -> ureq::Agent {
    ureq::AgentBuilder::new()
        .timeout_connect(Duration::from_secs(CONNECT_TIMEOUT_SECS))
        .timeout_read(Duration::from_secs(READ_TIMEOUT_SECS))
        .redirects(5)
        .user_agent(&format!("Phasic/{}", super::CURRENT_VERSION))
        .build()
}

fn fetch_bounded(
    agent:               &ureq::Agent,
    url:                 &str,
    max_bytes:           u64,
    bearer_token:        Option<&str>,
    allow_loopback_http: bool,
) -> Result<Vec<u8>, String> {
    validate_url(url, allow_loopback_http)?;
    let mut req = agent.get(url);
    if let Some(tok) = bearer_token {
        if !tok.trim().is_empty() {
            req = req.set("Authorization", &format!("Bearer {}", tok.trim()));
        }
    }
    let resp = req.call().map_err(|e| match e {
        ureq::Error::Status(code @ (401 | 403), _) => format!(
            "Access key required or rejected (HTTP {code}). Check your Phasic Pro access key or request one at phasicapp.com/download."
        ),
        ureq::Error::Status(code, _) => format!("update server answered HTTP {code} for {url}"),
        ureq::Error::Transport(t)    => format!("could not reach update server ({t})"),
    })?;
    // Enforce HTTPS even after redirects (blocks HTTPS -> HTTP downgrade).
    validate_url(resp.get_url(), allow_loopback_http)?;

    let mut reader = resp.into_reader().take(max_bytes + 1);
    let mut buf = Vec::new();
    reader
        .read_to_end(&mut buf)
        .map_err(|e| format!("failed reading response from {url}: {e}"))?;
    if (buf.len() as u64) > max_bytes {
        return Err(format!("response from {url} exceeded {max_bytes} byte limit"));
    }
    Ok(buf)
}

/// Synchronously check for an update, verifying Ed25519 signature before parsing JSON.
pub fn run_check(opts: &CheckOptions) -> Result<CheckOutcome, String> {
    let cur_ver = SemVer::parse(&opts.current_version)?;
    let sig_url = derive_sig_url(&opts.manifest_url);
    let ag = http_agent();

    let raw_manifest = fetch_bounded(
        &ag,
        &opts.manifest_url,
        MAX_MANIFEST_BYTES,
        opts.bearer_token.as_deref(),
        opts.allow_loopback_http,
    )?;
    let raw_sig = fetch_bounded(
        &ag,
        &sig_url,
        MAX_SIG_BYTES,
        opts.bearer_token.as_deref(),
        opts.allow_loopback_http,
    )?;

    // Verify cryptographic signature BEFORE parsing untrusted JSON.
    verify_manifest_signature(&raw_manifest, &raw_sig, &opts.pubkey)?;

    let manifest: UpdateManifest = serde_json::from_slice(&raw_manifest)
        .map_err(|e| format!("invalid update manifest JSON: {e}"))?;
    let latest_ver = manifest.validate(opts.channel, opts.allow_loopback_http)?;

    if latest_ver <= cur_ver {
        return Ok(CheckOutcome::UpToDate {
            current: cur_ver.to_string(),
            latest:  latest_ver.to_string(),
        });
    }

    let (selected_key, artifact) = opts
        .install_kind
        .artifact_keys()
        .iter()
        .find_map(|&k| manifest.artifacts.get(k).map(|a| (k.to_string(), a.clone())))
        .ok_or_else(|| {
            format!(
                "release v{} does not include a package for {}",
                latest_ver,
                opts.install_kind.label()
            )
        })?;

    Ok(CheckOutcome::Available(AvailableUpdate {
        manifest,
        selected_key,
        artifact,
        install_kind: opts.install_kind,
        current_version: cur_ver.to_string(),
    }))
}

/// Stream-download `artifact` into `dest_dir/filename`, verifying exact byte size and SHA-256
/// before atomically moving it into place.
pub fn run_download(
    artifact: &ArtifactSpec,
    dest_dir: &Path,
    filename: &str,
    opts:     &DownloadOptions,
    progress: &UpdateProgress,
    tick:     &dyn Fn(),
) -> Result<PathBuf, String> {
    validate_url(&artifact.url, opts.allow_loopback_http)?;
    if artifact.size == 0 || artifact.size > MAX_ARTIFACT_BYTES {
        return Err(format!("artifact size {} outside allowed bounds", artifact.size));
    }
    std::fs::create_dir_all(dest_dir)
        .map_err(|e| format!("cannot create updates directory {}: {e}", dest_dir.display()))?;

    let dest = dest_dir.join(filename);
    let mut part_os = dest.as_os_str().to_os_string();
    part_os.push(format!(".part-{}", std::process::id()));
    let part = PathBuf::from(part_os);
    let mut guard = FileGuard(Some(part.clone()));

    let ag = http_agent();
    let mut req = ag.get(&artifact.url);
    if let Some(tok) = opts.bearer_token.as_deref() {
        if !tok.trim().is_empty() {
            req = req.set("Authorization", &format!("Bearer {}", tok.trim()));
        }
    }
    let resp = req.call().map_err(|e| match e {
        ureq::Error::Status(code @ (401 | 403), _) => format!(
            "Access key required or rejected (HTTP {code}). Check your Phasic Pro access key or request one at phasicapp.com/download."
        ),
        ureq::Error::Status(code, _) => format!("download failed with HTTP {code}"),
        ureq::Error::Transport(t)    => format!("download failed ({t})"),
    })?;
    validate_url(resp.get_url(), opts.allow_loopback_http)?;

    let mut file = std::fs::File::create(&part)
        .map_err(|e| format!("cannot create staging file {}: {e}", part.display()))?;
    let mut reader = resp.into_reader();
    let mut hasher = Sha256::new();
    let mut buf = vec![0u8; 1 << 16];
    let mut got = 0u64;
    let started = Instant::now();
    let mut last_data = Instant::now();
    let mut last_tick = Instant::now();

    progress.bytes_total.store(artifact.size, Relaxed);
    progress.bytes_done.store(0, Relaxed);
    tick();

    loop {
        if progress.is_cancelled() {
            return Err("Download cancelled.".into());
        }
        if started.elapsed() > Duration::from_secs(MAX_DOWNLOAD_SECS) {
            return Err("Update download timed out.".into());
        }
        let n = match reader.read(&mut buf) {
            Ok(n) => n,
            Err(e) if matches!(e.kind(), std::io::ErrorKind::WouldBlock | std::io::ErrorKind::TimedOut) => {
                if last_data.elapsed() > Duration::from_secs(STALL_TIMEOUT_SECS) {
                    return Err("Update download stalled.".into());
                }
                continue;
            }
            Err(e) => return Err(format!("download read error: {e}")),
        };
        if n == 0 {
            break;
        }
        last_data = Instant::now();
        got = got.saturating_add(n as u64);
        if got > artifact.size {
            return Err(format!(
                "downloaded file exceeded expected size ({} bytes)",
                artifact.size
            ));
        }
        hasher.update(&buf[..n]);
        file.write_all(&buf[..n])
            .map_err(|e| format!("failed writing update file: {e}"))?;
        progress.bytes_done.store(got, Relaxed);
        if last_tick.elapsed() >= Duration::from_millis(80) {
            tick();
            last_tick = Instant::now();
        }
    }

    file.flush().map_err(|e| e.to_string())?;
    drop(file);

    if got != artifact.size {
        return Err(format!(
            "download size mismatch: expected {} bytes, got {got}",
            artifact.size
        ));
    }
    let actual_hash = encode_hex(&hasher.finalize());
    if !actual_hash.eq_ignore_ascii_case(artifact.sha256.trim()) {
        return Err(format!(
            "SHA-256 verification failed (expected {}, got {actual_hash})",
            artifact.sha256
        ));
    }

    #[cfg(windows)]
    let _ = std::fs::remove_file(&dest);
    std::fs::rename(&part, &dest)
        .map_err(|e| format!("cannot finalize downloaded update: {e}"))?;
    guard.0 = None;
    progress.bytes_done.store(artifact.size, Relaxed);
    tick();
    Ok(dest)
}

/// Spawn a non-blocking update check on a background thread.
pub fn spawn_check(
    ctx:  eframe::egui::Context,
    opts: CheckOptions,
) -> Receiver<Result<CheckOutcome, String>> {
    let (tx, rx) = std::sync::mpsc::channel();
    std::thread::spawn(move || {
        let res = run_check(&opts);
        let _ = tx.send(res);
        ctx.request_repaint();
    });
    rx
}

/// Spawn a non-blocking streaming download + verification on a background thread.
pub fn spawn_download(
    ctx:      eframe::egui::Context,
    artifact: ArtifactSpec,
    dest_dir: PathBuf,
    filename: String,
    opts:     DownloadOptions,
) -> (Arc<UpdateProgress>, Receiver<Result<PathBuf, String>>) {
    let progress = Arc::new(UpdateProgress::new(artifact.size));
    let prog_bg = Arc::clone(&progress);
    let (tx, rx) = std::sync::mpsc::channel();
    std::thread::spawn(move || {
        let tick = || ctx.request_repaint();
        let res = run_download(&artifact, &dest_dir, &filename, &opts, &prog_bg, &tick);
        let _ = tx.send(res);
        ctx.request_repaint();
    });
    (progress, rx)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::BTreeMap;
    use std::net::TcpListener;

    use flate2::write::GzEncoder;
    use flate2::Compression;
    use ring::signature::{Ed25519KeyPair, KeyPair};

    use super::super::install::{apply_unix_binary_swap, extract_tar_gz_binary, validate_executable_magic, TargetOs};

    fn spawn_mock_http(routes: Vec<(String, Vec<u8>)>) -> String {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        let routes = Arc::new(routes);
        std::thread::spawn(move || {
            for stream in listener.incoming().take(16).flatten() {
                let routes = Arc::clone(&routes);
                std::thread::spawn(move || {
                    let mut stream = stream;
                    let mut req_buf = [0u8; 2048];
                    let n = stream.read(&mut req_buf).unwrap_or(0);
                    let req = String::from_utf8_lossy(&req_buf[..n]);
                    let path = req
                        .lines()
                        .next()
                        .and_then(|l| l.split_whitespace().nth(1))
                        .unwrap_or("/");
                    if let Some((_, body)) = routes.iter().find(|(p, _)| p == path) {
                        let header = format!(
                            "HTTP/1.1 200 OK\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                            body.len()
                        );
                        let _ = stream.write_all(header.as_bytes());
                        let _ = stream.write_all(body);
                    } else {
                        let _ = stream.write_all(b"HTTP/1.1 404 Not Found\r\nContent-Length: 0\r\nConnection: close\r\n\r\n");
                    }
                    let _ = stream.flush();
                });
            }
        });
        format!("http://127.0.0.1:{}", addr.port())
    }

    fn make_tar_gz_elf(payload: &[u8]) -> Vec<u8> {
        let mut out = Vec::new();
        {
            let enc = GzEncoder::new(&mut out, Compression::default());
            let mut builder = tar::Builder::new(enc);
            let mut hdr = tar::Header::new_gnu();
            hdr.set_size(payload.len() as u64);
            hdr.set_mode(0o755);
            hdr.set_cksum();
            builder.append_data(&mut hdr, "phasic/phasic", payload).unwrap();
            builder.into_inner().unwrap().finish().unwrap();
        }
        out
    }

    #[test]
    fn e2e_signed_check_download_verify_and_atomic_swap() {
        let dir = std::env::temp_dir().join(format!("phasic-e2e-upd-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();

        let elf_bytes = b"\x7fELF-phasic-0.9.9-updated-binary";
        let archive = make_tar_gz_elf(elf_bytes);
        let archive_sha = encode_hex(&Sha256::digest(&archive));

        let seed = [0x11u8; 32];
        let kp = Ed25519KeyPair::from_seed_unchecked(&seed).unwrap();
        let pubkey: [u8; 32] = kp.public_key().as_ref().try_into().unwrap();

        // Bind first with placeholder, then serve routes on a dedicated port.
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let port = listener.local_addr().unwrap().port();
        drop(listener);
        // Use spawn_mock_http with known artifact URL built after bind via two-step:
        // even simpler, spawn archive server first, then manifest server!
        let base_art = spawn_mock_http(vec![("/phasic-linux-x86_64.tar.gz".into(), archive.clone())]);

        let mut artifacts = BTreeMap::new();
        artifacts.insert(
            "linux-x86_64-tar".into(),
            ArtifactSpec {
                url:    format!("{base_art}/phasic-linux-x86_64.tar.gz"),
                sha256: archive_sha,
                size:   archive.len() as u64,
            },
        );
        let manifest = UpdateManifest {
            schema:      1,
            version:     "0.9.9".into(),
            channel:     "standard".into(),
            pub_date:    "2026-12-10".into(),
            notes:       "Fixed Windows console flashes and redesigned AI Models preview.".into(),
            release_url: Some("https://github.com/rednayan/Phasic/releases/tag/v0.9.9".into()),
            artifacts,
        };
        let manifest_bytes = serde_json::to_vec_pretty(&manifest).unwrap();
        let sig_hex = format!("{}\n", encode_hex(kp.sign(&manifest_bytes).as_ref()));
        let base_man = spawn_mock_http(vec![
            ("/latest.json".into(), manifest_bytes),
            ("/latest.json.sig".into(), sig_hex.into_bytes()),
        ]);

        let _ = port;
        let outcome = run_check(&CheckOptions {
            channel:             UpdateChannel::Standard,
            manifest_url:        format!("{base_man}/latest.json"),
            pubkey,
            current_version:     "0.3.0".into(),
            install_kind:        InstallKind::LinuxPortable,
            bearer_token:        None,
            allow_loopback_http: true,
        })
        .unwrap();

        let avail = match outcome {
            CheckOutcome::Available(a) => a,
            other => panic!("expected Available, got {other:?}"),
        };
        assert_eq!(avail.manifest.version, "0.9.9");
        assert_eq!(avail.selected_key, "linux-x86_64-tar");

        let progress = UpdateProgress::new(avail.artifact.size);
        let dl_path = run_download(
            &avail.artifact,
            &dir.join("dl"),
            "phasic-0.9.9.tar.gz",
            &DownloadOptions {
                bearer_token:        None,
                allow_loopback_http: true,
            },
            &progress,
            &|| {},
        )
        .unwrap();
        assert_eq!(progress.snapshot().0, avail.artifact.size);

        let extracted = dir.join("extracted_phasic");
        extract_tar_gz_binary(&dl_path, "phasic", &extracted, MAX_ARTIFACT_BYTES).unwrap();
        validate_executable_magic(&extracted, TargetOs::Linux).unwrap();

        let installed = dir.join("installed_phasic");
        std::fs::write(&installed, b"\x7fELF-old-0.3.0").unwrap();
        apply_unix_binary_swap(&extracted, &installed).unwrap();
        assert_eq!(std::fs::read(&installed).unwrap(), elf_bytes);

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn e2e_rejects_tampered_signature_tampered_sha_and_downgrade() {
        let dir = std::env::temp_dir().join(format!("phasic-e2e-bad-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();

        let seed = [0x22u8; 32];
        let kp = Ed25519KeyPair::from_seed_unchecked(&seed).unwrap();
        let pubkey: [u8; 32] = kp.public_key().as_ref().try_into().unwrap();

        let good_payload = b"\x7fELF-good-body";
        let bad_payload = b"\x7fELF-evil-body";
        let base_art = spawn_mock_http(vec![("/bad.tar.gz".into(), bad_payload.to_vec())]);

        let mut artifacts = BTreeMap::new();
        artifacts.insert(
            "linux-x86_64-tar".into(),
            ArtifactSpec {
                url:    format!("{base_art}/bad.tar.gz"),
                sha256: encode_hex(&Sha256::digest(good_payload)),
                size:   bad_payload.len() as u64,
            },
        );
        let manifest = UpdateManifest {
            schema:      1,
            version:     "0.3.1".into(),
            channel:     "standard".into(),
            pub_date:    "2026-12-10".into(),
            notes:       String::new(),
            release_url: None,
            artifacts,
        };
        let manifest_bytes = serde_json::to_vec(&manifest).unwrap();
        let valid_sig = encode_hex(kp.sign(&manifest_bytes).as_ref()).into_bytes();
        let mut tampered_sig = valid_sig.clone();
        tampered_sig[0] = if tampered_sig[0] == b'0' { b'1' } else { b'0' };

        // 1. Tampered signature must fail check
        let base_tampered = spawn_mock_http(vec![
            ("/latest.json".into(), manifest_bytes.clone()),
            ("/latest.json.sig".into(), tampered_sig),
        ]);
        let err = run_check(&CheckOptions {
            channel:             UpdateChannel::Standard,
            manifest_url:        format!("{base_tampered}/latest.json"),
            pubkey,
            current_version:     "0.3.0".into(),
            install_kind:        InstallKind::LinuxPortable,
            bearer_token:        None,
            allow_loopback_http: true,
        })
        .unwrap_err();
        assert!(err.contains("signature"), "unexpected error: {err}");

        // 2. Valid signature + newer current version -> UpToDate (no downgrade)
        let base_valid = spawn_mock_http(vec![
            ("/latest.json".into(), manifest_bytes),
            ("/latest.json.sig".into(), valid_sig),
        ]);
        let up_to_date = run_check(&CheckOptions {
            channel:             UpdateChannel::Standard,
            manifest_url:        format!("{base_valid}/latest.json"),
            pubkey,
            current_version:     "0.4.0".into(),
            install_kind:        InstallKind::LinuxPortable,
            bearer_token:        None,
            allow_loopback_http: true,
        })
        .unwrap();
        assert!(matches!(up_to_date, CheckOutcome::UpToDate { .. }));

        // 3. Valid check + tampered binary SHA-256 -> download fails & cleans up .part
        let avail = match run_check(&CheckOptions {
            channel:             UpdateChannel::Standard,
            manifest_url:        format!("{base_valid}/latest.json"),
            pubkey,
            current_version:     "0.3.0".into(),
            install_kind:        InstallKind::LinuxPortable,
            bearer_token:        None,
            allow_loopback_http: true,
        })
        .unwrap()
        {
            CheckOutcome::Available(a) => a,
            other => panic!("expected Available, got {other:?}"),
        };
        let dl_err = run_download(
            &avail.artifact,
            &dir,
            "bad.tar.gz",
            &DownloadOptions {
                bearer_token:        None,
                allow_loopback_http: true,
            },
            &UpdateProgress::new(avail.artifact.size),
            &|| {},
        )
        .unwrap_err();
        assert!(dl_err.contains("SHA-256"), "unexpected download error: {dl_err}");
        assert!(!dir.join("bad.tar.gz").exists());

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn e2e_authenticated_ai_channel_enforces_bearer_token() {
        let dir = std::env::temp_dir().join(format!("phasic-e2e-ai-auth-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();

        let elf_bytes = b"\x7fELF-phasic-ai-0.9.9";
        let archive = make_tar_gz_elf(elf_bytes);
        let archive_sha = encode_hex(&Sha256::digest(&archive));
        let seed = [0x33u8; 32];
        let kp = Ed25519KeyPair::from_seed_unchecked(&seed).unwrap();
        let pubkey: [u8; 32] = kp.public_key().as_ref().try_into().unwrap();
        let expected_auth = "authorization: bearer phasic-test-1234";

        let spawn_auth_http = |routes: Vec<(String, Vec<u8>)>| -> String {
            let listener = TcpListener::bind("127.0.0.1:0").unwrap();
            let addr = listener.local_addr().unwrap();
            let routes = Arc::new(routes);
            std::thread::spawn(move || {
                for stream in listener.incoming().take(16).flatten() {
                    let routes = Arc::clone(&routes);
                    std::thread::spawn(move || {
                        let mut stream = stream;
                        let mut req_buf = [0u8; 4096];
                        let n = stream.read(&mut req_buf).unwrap_or(0);
                        let req = String::from_utf8_lossy(&req_buf[..n]);
                        let authorized = req
                            .lines()
                            .any(|l| l.trim().eq_ignore_ascii_case(expected_auth));
                        let path = req
                            .lines()
                            .next()
                            .and_then(|l| l.split_whitespace().nth(1))
                            .unwrap_or("/");
                        if !authorized {
                            let _ = stream.write_all(
                                b"HTTP/1.1 401 Unauthorized\r\nContent-Length: 0\r\nConnection: close\r\n\r\n",
                            );
                        } else if let Some((_, body)) = routes.iter().find(|(p, _)| p == path) {
                            let header = format!(
                                "HTTP/1.1 200 OK\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                                body.len()
                            );
                            let _ = stream.write_all(header.as_bytes());
                            let _ = stream.write_all(body);
                        } else {
                            let _ = stream.write_all(
                                b"HTTP/1.1 404 Not Found\r\nContent-Length: 0\r\nConnection: close\r\n\r\n",
                            );
                        }
                        let _ = stream.flush();
                    });
                }
            });
            format!("http://127.0.0.1:{}", addr.port())
        };

        let base_art = spawn_auth_http(vec![(
            "/updates/ai/v0.9.9/phasic-ai-linux-x86_64.tar.gz".into(),
            archive.clone(),
        )]);
        let mut artifacts = BTreeMap::new();
        artifacts.insert(
            "linux-x86_64-tar".into(),
            ArtifactSpec {
                url:    format!("{base_art}/updates/ai/v0.9.9/phasic-ai-linux-x86_64.tar.gz"),
                sha256: archive_sha,
                size:   archive.len() as u64,
            },
        );
        let manifest = UpdateManifest {
            schema:      1,
            version:     "0.9.9".into(),
            channel:     "ai".into(),
            pub_date:    "2026-12-10".into(),
            notes:       "AI Build release".into(),
            release_url: Some("https://phasicapp.com/download".into()),
            artifacts,
        };
        let manifest_bytes = serde_json::to_vec_pretty(&manifest).unwrap();
        let sig_hex = format!("{}\n", encode_hex(kp.sign(&manifest_bytes).as_ref()));
        let base_man = spawn_auth_http(vec![
            ("/updates/ai-latest.json".into(), manifest_bytes),
            ("/updates/ai-latest.json.sig".into(), sig_hex.into_bytes()),
        ]);

        // Missing or wrong bearer token -> friendly Access key 401 error
        for bad_tok in [None, Some("PHASIC-WRONG-KEY".to_string())] {
            let err = run_check(&CheckOptions {
                channel:             UpdateChannel::Ai,
                manifest_url:        format!("{base_man}/updates/ai-latest.json"),
                pubkey,
                current_version:     "0.3.3".into(),
                install_kind:        InstallKind::LinuxPortable,
                bearer_token:        bad_tok,
                allow_loopback_http: true,
            })
            .unwrap_err();
            assert!(err.contains("Access key"), "unexpected error: {err}");
        }

        // Valid bearer token -> check + download succeed end-to-end
        let avail = match run_check(&CheckOptions {
            channel:             UpdateChannel::Ai,
            manifest_url:        format!("{base_man}/updates/ai-latest.json"),
            pubkey,
            current_version:     "0.3.3".into(),
            install_kind:        InstallKind::LinuxPortable,
            bearer_token:        Some("PHASIC-TEST-1234".into()),
            allow_loopback_http: true,
        })
        .unwrap()
        {
            CheckOutcome::Available(a) => a,
            other => panic!("expected Available, got {other:?}"),
        };
        let dl_path = run_download(
            &avail.artifact,
            &dir,
            "phasic-ai-linux-x86_64.tar.gz",
            &DownloadOptions {
                bearer_token:        Some("PHASIC-TEST-1234".into()),
                allow_loopback_http: true,
            },
            &UpdateProgress::new(avail.artifact.size),
            &|| {},
        )
        .unwrap();
        assert!(dl_path.is_file());

        let _ = std::fs::remove_dir_all(&dir);
    }
}
