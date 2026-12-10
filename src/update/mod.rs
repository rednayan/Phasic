//! Signed in-app live updater (behind the `updater` Cargo feature).
//!
//! Architecture:
//! - Every release publishes a small JSON manifest (`latest.json`) and a detached 64-byte
//!   Ed25519 signature (`latest.json.sig`) signed in CI with `PHASIC_UPDATE_SIGNING_KEY`.
//! - The Ed25519 public key is embedded at compile time (`EMBEDDED_PUBLIC_KEY_HEX`).
//!   In release builds it cannot be overridden by environment variables; in `debug` / `test`
//!   builds `PHASIC_UPDATE_PUBKEY` and `PHASIC_UPDATE_URL` allow local end-to-end testing
//!   against an ephemeral mock server.
//! - Standard builds check GitHub Releases (`UpdateChannel::Standard`); `--features onnx`
//!   builds check the AI Build channel (`UpdateChannel::Ai`) and accept an optional bearer
//!   token hook for future license-key authentication.

pub mod install;
pub mod worker;

use std::cmp::Ordering;
use std::collections::BTreeMap;
use std::path::Path;
use std::time::{SystemTime, UNIX_EPOCH};

use ring::signature::{UnparsedPublicKey, ED25519};

pub const CURRENT_VERSION: &str = env!("CARGO_PKG_VERSION");
pub const DEFAULT_STANDARD_MANIFEST_URL: &str =
    "https://github.com/rednayan/Phasic/releases/latest/download/latest.json";
pub const DEFAULT_AI_MANIFEST_URL: &str =
    "https://phasicapp.com/updates/ai-latest.json";

/// Throttle automatic background update checks to once every 24 hours.
pub const CHECK_INTERVAL_SECS: u64 = 24 * 60 * 60;

/// Maximum accepted manifest size (256 KiB).
pub const MAX_MANIFEST_BYTES: u64 = 256 * 1024;
/// Maximum accepted detached signature size (1 KiB).
pub const MAX_SIG_BYTES: u64 = 1024;
/// Maximum accepted installer / archive size (256 MiB).
pub const MAX_ARTIFACT_BYTES: u64 = 256 * 1024 * 1024;

/// 64-character lowercase hex Ed25519 public key used to verify `latest.json.sig`.
///
/// Generate a keypair once with `uv run scripts/sign_update.py keygen`:
/// - Store the 64-hex private seed in GitHub Actions secret `PHASIC_UPDATE_SIGNING_KEY`.
/// - Paste the 64-hex public key here and commit it.
///
/// While empty, release builds fail closed cleanly (`CheckOutcome::Unconfigured`) and never
/// accept unsigned manifests.
pub const EMBEDDED_PUBLIC_KEY_HEX: &str = "e2870e18bbccb548fc1f073cb38e90230ca72dc8a6192e4c2760b02cfeddfc58";

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum UpdateChannel {
    Standard,
    Ai,
}

impl UpdateChannel {
    pub const fn current() -> Self {
        #[cfg(feature = "onnx")]
        {
            Self::Ai
        }
        #[cfg(not(feature = "onnx"))]
        {
            Self::Standard
        }
    }

    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Standard => "standard",
            Self::Ai       => "ai",
        }
    }

    pub const fn label(self) -> &'static str {
        match self {
            Self::Standard => "Standard",
            Self::Ai       => "AI Build",
        }
    }

    pub const fn default_manifest_url(self) -> &'static str {
        match self {
            Self::Standard => DEFAULT_STANDARD_MANIFEST_URL,
            Self::Ai       => DEFAULT_AI_MANIFEST_URL,
        }
    }
}

/// Resolve the manifest URL for `channel`.  Debug and test builds allow overriding via
/// `PHASIC_UPDATE_URL` for local mock-server testing; release builds always use the canonical
/// HTTPS endpoint.
pub fn resolve_manifest_url(channel: UpdateChannel) -> String {
    #[cfg(any(test, debug_assertions))]
    if let Ok(v) = std::env::var("PHASIC_UPDATE_URL") {
        let trimmed = v.trim();
        if !trimmed.is_empty() {
            return trimmed.to_string();
        }
    }
    channel.default_manifest_url().to_string()
}

/// Derive the sibling signature URL (`latest.json` → `latest.json.sig`), preserving any query
/// string on the manifest URL if present.
pub fn derive_sig_url(manifest_url: &str) -> String {
    if let Some((base, query)) = manifest_url.split_once('?') {
        format!("{base}.sig?{query}")
    } else {
        format!("{manifest_url}.sig")
    }
}

/// Resolve the 32-byte Ed25519 public key.  Release builds strictly require
/// [`EMBEDDED_PUBLIC_KEY_HEX`]; debug/test builds also accept `PHASIC_UPDATE_PUBKEY`.
pub fn resolve_public_key() -> Result<Option<[u8; 32]>, String> {
    #[cfg(any(test, debug_assertions))]
    if let Ok(v) = std::env::var("PHASIC_UPDATE_PUBKEY") {
        let trimmed = v.trim();
        if !trimmed.is_empty() {
            return parse_public_key_hex(trimmed).map(Some);
        }
    }
    let embedded = EMBEDDED_PUBLIC_KEY_HEX.trim();
    if embedded.is_empty() {
        return Ok(None);
    }
    parse_public_key_hex(embedded).map(Some)
}

pub fn parse_public_key_hex(hex: &str) -> Result<[u8; 32], String> {
    let raw = decode_hex(hex).map_err(|e| format!("invalid Ed25519 public key: {e}"))?;
    let key: [u8; 32] = raw
        .try_into()
        .map_err(|_| "invalid Ed25519 public key: expected 32 bytes (64 hex chars)".to_string())?;
    if key.iter().all(|&b| b == 0) {
        return Err("invalid Ed25519 public key: all-zero key rejected".into());
    }
    Ok(key)
}

/// Whether local loopback HTTP (`http://127.0.0.1:` / `http://[::1]:`) is permitted.
pub const fn allow_loopback_http_default() -> bool {
    cfg!(any(test, debug_assertions))
}

/// Validate that a manifest or artifact URL is strictly HTTPS (or loopback HTTP when
/// `allow_loopback_http` is enabled in debug/test builds).
pub fn validate_url(url: &str, allow_loopback_http: bool) -> Result<(), String> {
    let trimmed = url.trim();
    if trimmed.is_empty()
        || trimmed.chars().any(|c| c.is_whitespace() || c.is_control())
    {
        return Err(format!("invalid update URL: {url:?}"));
    }
    if let Some(rest) = trimmed.strip_prefix("https://") {
        let host = rest.split(['/', '?', '#']).next().unwrap_or("");
        if host.is_empty() {
            return Err(format!("update URL missing host: {url}"));
        }
        return Ok(());
    }
    if allow_loopback_http
        && (trimmed.starts_with("http://127.0.0.1:")
            || trimmed.starts_with("http://127.0.0.1/")
            || trimmed.starts_with("http://[::1]:")
            || trimmed.starts_with("http://[::1]/"))
    {
        return Ok(());
    }
    Err(format!("refusing non-HTTPS update URL: {url}"))
}

// ── Strict SemVer ─────────────────────────────────────────────────────────────────────────

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SemVer {
    pub major: u64,
    pub minor: u64,
    pub patch: u64,
    pub pre:   Option<String>,
}

impl SemVer {
    pub fn parse(raw: &str) -> Result<Self, String> {
        let s = raw.trim();
        let s = s.strip_prefix('v').or_else(|| s.strip_prefix('V')).unwrap_or(s);
        let (core, pre) = match s.split_once('-') {
            Some((c, p)) => {
                if p.trim().is_empty() {
                    return Err(format!("invalid semver {raw:?}: empty prerelease"));
                }
                (c, Some(p.trim().to_string()))
            }
            None => (s, None),
        };
        let parts: Vec<&str> = core.split('.').collect();
        if parts.len() != 3 {
            return Err(format!("invalid semver {raw:?}: expected MAJOR.MINOR.PATCH"));
        }
        let major = parts[0]
            .parse::<u64>()
            .map_err(|_| format!("invalid semver {raw:?}: bad major version"))?;
        let minor = parts[1]
            .parse::<u64>()
            .map_err(|_| format!("invalid semver {raw:?}: bad minor version"))?;
        let patch = parts[2]
            .parse::<u64>()
            .map_err(|_| format!("invalid semver {raw:?}: bad patch version"))?;
        Ok(Self { major, minor, patch, pre })
    }
}

impl Ord for SemVer {
    fn cmp(&self, other: &Self) -> Ordering {
        (self.major, self.minor, self.patch)
            .cmp(&(other.major, other.minor, other.patch))
            .then_with(|| match (&self.pre, &other.pre) {
                (None, None)       => Ordering::Equal,
                (None, Some(_))    => Ordering::Greater, // stable > prerelease
                (Some(_), None)    => Ordering::Less,
                (Some(a), Some(b)) => a.cmp(b),
            })
    }
}

impl PartialOrd for SemVer {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl std::fmt::Display for SemVer {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match &self.pre {
            Some(p) => write!(f, "{}.{}.{}-{p}", self.major, self.minor, self.patch),
            None    => write!(f, "{}.{}.{}", self.major, self.minor, self.patch),
        }
    }
}

// ── Hex & Ed25519 verification ────────────────────────────────────────────────────────────

pub fn decode_hex(s: &str) -> Result<Vec<u8>, String> {
    let clean: String = s.chars().filter(|c| !c.is_ascii_whitespace()).collect();
    if clean.is_empty() || clean.len() % 2 != 0 {
        return Err("hex string must have non-zero even length".into());
    }
    let bytes = clean.as_bytes();
    let mut out = Vec::with_capacity(bytes.len() / 2);
    for pair in bytes.chunks_exact(2) {
        let hi = hex_nibble(pair[0]).ok_or_else(|| "invalid hex character".to_string())?;
        let lo = hex_nibble(pair[1]).ok_or_else(|| "invalid hex character".to_string())?;
        out.push((hi << 4) | lo);
    }
    Ok(out)
}

fn hex_nibble(b: u8) -> Option<u8> {
    match b {
        b'0'..=b'9' => Some(b - b'0'),
        b'a'..=b'f' => Some(b - b'a' + 10),
        b'A'..=b'F' => Some(b - b'A' + 10),
        _ => None,
    }
}

pub fn encode_hex(bytes: &[u8]) -> String {
    const LUT: &[u8; 16] = b"0123456789abcdef";
    let mut out = String::with_capacity(bytes.len() * 2);
    for &b in bytes {
        out.push(LUT[(b >> 4) as usize] as char);
        out.push(LUT[(b & 0x0f) as usize] as char);
    }
    out
}

/// Verify a detached Ed25519 signature over the exact raw bytes of `latest.json`.
///
/// Accepts either 64 raw signature bytes or a UTF-8 128-char hex string (with optional
/// trailing whitespace/newline).
pub fn verify_manifest_signature(
    raw_json:       &[u8],
    sig_hex_or_raw: &[u8],
    pubkey:         &[u8; 32],
) -> Result<(), String> {
    if pubkey.iter().all(|&b| b == 0) {
        return Err("refusing to verify with all-zero public key".into());
    }
    let sig_bytes: Vec<u8> = if sig_hex_or_raw.len() == 64 {
        sig_hex_or_raw.to_vec()
    } else {
        let text = std::str::from_utf8(sig_hex_or_raw)
            .map_err(|_| "update signature is neither 64 raw bytes nor valid UTF-8 hex".to_string())?;
        let decoded = decode_hex(text)
            .map_err(|e| format!("invalid hex update signature: {e}"))?;
        if decoded.len() != 64 {
            return Err(format!(
                "invalid Ed25519 signature length: got {} bytes, expected 64",
                decoded.len(),
            ));
        }
        decoded
    };
    let verifier = UnparsedPublicKey::new(&ED25519, pubkey);
    verifier
        .verify(raw_json, &sig_bytes)
        .map_err(|_| "Ed25519 signature verification failed (manifest may be tampered or signed by an unknown key)".to_string())
}

// ── Manifest schema ───────────────────────────────────────────────────────────────────────

#[derive(Clone, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct ArtifactSpec {
    pub url:    String,
    pub sha256: String,
    pub size:   u64,
}

#[derive(Clone, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct UpdateManifest {
    pub schema:      u32,
    pub version:     String,
    pub channel:     String,
    #[serde(default)]
    pub pub_date:    String,
    #[serde(default)]
    pub notes:       String,
    #[serde(default)]
    pub release_url: Option<String>,
    #[serde(default)]
    pub artifacts:   BTreeMap<String, ArtifactSpec>,
}

impl UpdateManifest {
    pub fn validate(
        &self,
        expected_channel:    UpdateChannel,
        allow_loopback_http: bool,
    ) -> Result<SemVer, String> {
        if self.schema != 1 {
            return Err(format!(
                "unsupported update manifest schema {} (expected 1)",
                self.schema
            ));
        }
        if self.channel != expected_channel.as_str() {
            return Err(format!(
                "update manifest channel {:?} does not match this build's channel {:?}",
                self.channel,
                expected_channel.as_str(),
            ));
        }
        let ver = SemVer::parse(&self.version)?;
        if let Some(url) = &self.release_url {
            validate_url(url, allow_loopback_http)?;
        }
        if self.artifacts.is_empty() {
            return Err("update manifest lists no downloadable artifacts".into());
        }
        for (key, art) in &self.artifacts {
            validate_url(&art.url, allow_loopback_http)
                .map_err(|e| format!("artifact {key:?}: {e}"))?;
            let hash_bytes = decode_hex(&art.sha256)
                .map_err(|e| format!("artifact {key:?} sha256: {e}"))?;
            if hash_bytes.len() != 32 {
                return Err(format!("artifact {key:?}: sha256 must be 64 hex characters"));
            }
            if art.size == 0 || art.size > MAX_ARTIFACT_BYTES {
                return Err(format!(
                    "artifact {key:?}: invalid byte size {} (limit {} bytes)",
                    art.size, MAX_ARTIFACT_BYTES
                ));
            }
        }
        Ok(ver)
    }
}

// ── Persisted user preferences & 24h throttle ─────────────────────────────────────────────

#[derive(Clone, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct UpdateState {
    #[serde(default = "default_true")]
    pub auto_check:        bool,
    #[serde(default)]
    pub last_checked_unix: Option<u64>,
    #[serde(default)]
    pub skipped_version:   Option<String>,
}

fn default_true() -> bool {
    true
}

impl Default for UpdateState {
    fn default() -> Self {
        Self {
            auto_check:        true,
            last_checked_unix: None,
            skipped_version:   None,
        }
    }
}

pub fn now_unix_secs() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0)
}

impl UpdateState {
    /// Returns `true` if automatic startup checks are enabled, not suppressed by
    /// `PHASIC_NO_UPDATE_CHECK=1`, and at least 24 hours have passed since the last check.
    pub fn should_auto_check(&self, now_unix: u64) -> bool {
        if !self.auto_check {
            return false;
        }
        if std::env::var("PHASIC_NO_UPDATE_CHECK")
            .ok()
            .is_some_and(|v| matches!(v.trim().to_ascii_lowercase().as_str(), "1" | "true" | "yes"))
        {
            return false;
        }
        match self.last_checked_unix {
            None       => true,
            Some(last) => now_unix.saturating_sub(last) >= CHECK_INTERVAL_SECS,
        }
    }

    pub fn is_skipped(&self, version: &str) -> bool {
        self.skipped_version
            .as_deref()
            .is_some_and(|s| s.eq_ignore_ascii_case(version.trim()))
    }
}

pub fn load_state_from(path: &Path) -> UpdateState {
    let Ok(text) = std::fs::read_to_string(path) else {
        return UpdateState::default();
    };
    serde_json::from_str(&text).unwrap_or_default()
}

pub fn save_state_to(path: &Path, state: &UpdateState) -> std::io::Result<()> {
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent)?;
    }
    let text = serde_json::to_string_pretty(state)
        .map_err(|e| std::io::Error::new(std::io::ErrorKind::InvalidData, e))?
        + "\n";
    let mut part = path.as_os_str().to_os_string();
    part.push(format!(".part-{}", std::process::id()));
    let part = std::path::PathBuf::from(part);
    std::fs::write(&part, text)?;
    #[cfg(windows)]
    let _ = std::fs::remove_file(path);
    std::fs::rename(&part, path)?;
    Ok(())
}

pub fn load_state() -> UpdateState {
    crate::paths::update_state_path()
        .map(|p| load_state_from(&p))
        .unwrap_or_default()
}

pub fn save_state(state: &UpdateState) -> std::io::Result<()> {
    let Some(p) = crate::paths::update_state_path() else {
        return Ok(());
    };
    save_state_to(&p, state)
}

// ── Persisted AI Build access key (`update-token`, 0600 on Unix) ──────────────────────────

pub fn load_access_token_from(path: &Path) -> Option<String> {
    let text = std::fs::read_to_string(path).ok()?;
    let trimmed = text.trim();
    if trimmed.is_empty() { None } else { Some(trimmed.to_string()) }
}

pub fn save_access_token_to(path: &Path, token: Option<&str>) -> std::io::Result<()> {
    let cleaned = token.map(str::trim).filter(|s| !s.is_empty());
    let Some(tok) = cleaned else {
        return match std::fs::remove_file(path) {
            Ok(()) => Ok(()),
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(()),
            Err(e) => Err(e),
        };
    };
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent)?;
    }
    let mut part = path.as_os_str().to_os_string();
    part.push(format!(".part-{}", std::process::id()));
    let part = std::path::PathBuf::from(part);
    std::fs::write(&part, format!("{tok}\n"))?;
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        let _ = std::fs::set_permissions(&part, std::fs::Permissions::from_mode(0o600));
    }
    #[cfg(windows)]
    let _ = std::fs::remove_file(path);
    std::fs::rename(&part, path)?;
    Ok(())
}

/// Resolve the AI Build update access key: `PHASIC_AI_ACCESS_KEY` env override first, then
/// `<user_dir>/update-token`.
pub fn resolve_access_token() -> Option<String> {
    if let Ok(v) = std::env::var("PHASIC_AI_ACCESS_KEY") {
        let trimmed = v.trim();
        if !trimmed.is_empty() {
            return Some(trimmed.to_string());
        }
    }
    crate::paths::update_token_path().and_then(|p| load_access_token_from(&p))
}

pub fn save_access_token(token: Option<&str>) -> std::io::Result<()> {
    let Some(p) = crate::paths::update_token_path() else {
        return Ok(());
    };
    save_access_token_to(&p, token)
}

/// Mask an access key for safe on-screen display (preserves `PHASIC-` prefix and last 4 chars).
pub fn mask_access_token(token: &str) -> String {
    let t = token.trim();
    let chars: Vec<char> = t.chars().collect();
    if chars.len() < 8 {
        return "••••".into();
    }
    let tail: String = chars[chars.len() - 4..].iter().collect();
    if t.starts_with("PHASIC-") && chars.len() >= 11 {
        format!("PHASIC-••••-{tail}")
    } else {
        format!("••••-{tail}")
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use ring::signature::{Ed25519KeyPair, KeyPair};

    #[test]
    fn embedded_public_key_parses_cleanly() {
        let pk = parse_public_key_hex(EMBEDDED_PUBLIC_KEY_HEX)
            .expect("valid embedded Ed25519 public key");
        assert_eq!(pk.len(), 32);
    }

    #[test]
    fn semver_parsing_and_ordering() {
        let v030 = SemVer::parse("0.3.0").unwrap();
        let v031_rc = SemVer::parse("v0.3.1-rc.1").unwrap();
        let v031 = SemVer::parse("0.3.1").unwrap();
        let v0100 = SemVer::parse("0.10.0").unwrap();
        assert!(v030 < v031_rc);
        assert!(v031_rc < v031);
        assert!(v031 < v0100);
        assert!(SemVer::parse("0.3").is_err());
        assert!(SemVer::parse("abc").is_err());
        assert!(SemVer::parse("0.3.0-").is_err());
    }

    #[test]
    fn ed25519_rfc8032_test_vector_1_verifies() {
        // RFC 8032 Section 7.1 TEST 1 (empty message)
        let pubkey_hex = "d75a980182b10ab7d54bfed3c964073a0ee172f3daa62325af021a68f707511a";
        let sig_hex = concat!(
            "e5564300c360ac729086e2cc806e828a84877f1eb8e5d974d873e06522490155",
            "5fb8821590a33bacc61e39701cf9b46bd25bf5f0595bbe24655141438e7a100b"
        );
        let pk = parse_public_key_hex(pubkey_hex).unwrap();
        verify_manifest_signature(b"", sig_hex.as_bytes(), &pk).unwrap();
        // Flip 1 byte in message -> must fail
        assert!(verify_manifest_signature(b"x", sig_hex.as_bytes(), &pk).is_err());
    }

    #[test]
    fn ed25519_sign_verify_and_tamper_rejection() {
        let seed = [0x42u8; 32];
        let kp = Ed25519KeyPair::from_seed_unchecked(&seed).unwrap();
        let pk: [u8; 32] = kp.public_key().as_ref().try_into().unwrap();
        let msg = br#"{"schema":1,"version":"0.3.1"}"#;
        let sig = kp.sign(msg);
        let sig_hex = format!("{}\n", encode_hex(sig.as_ref()));

        verify_manifest_signature(msg, sig_hex.as_bytes(), &pk).unwrap();
        verify_manifest_signature(msg, sig.as_ref(), &pk).unwrap();

        // Tamper 1 byte in payload
        let mut bad_msg = msg.to_vec();
        bad_msg[10] ^= 0x01;
        assert!(verify_manifest_signature(&bad_msg, sig_hex.as_bytes(), &pk).is_err());

        // Tamper 1 byte in signature
        let mut bad_sig = sig.as_ref().to_vec();
        bad_sig[0] ^= 0x01;
        assert!(verify_manifest_signature(msg, &bad_sig, &pk).is_err());

        // Wrong public key
        let wrong_kp = Ed25519KeyPair::from_seed_unchecked(&[0x99u8; 32]).unwrap();
        let wrong_pk: [u8; 32] = wrong_kp.public_key().as_ref().try_into().unwrap();
        assert!(verify_manifest_signature(msg, sig_hex.as_bytes(), &wrong_pk).is_err());

        // All-zero key rejected
        assert!(parse_public_key_hex(&"00".repeat(32)).is_err());
    }

    #[test]
    fn manifest_channel_isolation_and_url_policy() {
        let mut artifacts = BTreeMap::new();
        artifacts.insert(
            "linux-x86_64-tar".into(),
            ArtifactSpec {
                url:    "https://github.com/rednayan/Phasic/releases/download/v0.3.1/phasic-linux-x86_64.tar.gz".into(),
                sha256: "aa".repeat(32),
                size:   1024,
            },
        );
        let m = UpdateManifest {
            schema:      1,
            version:     "0.3.1".into(),
            channel:     "standard".into(),
            pub_date:    "2026-12-10".into(),
            notes:       "Fix Windows terminal flash".into(),
            release_url: Some("https://github.com/rednayan/Phasic/releases/tag/v0.3.1".into()),
            artifacts,
        };
        assert_eq!(
            m.validate(UpdateChannel::Standard, false).unwrap(),
            SemVer::parse("0.3.1").unwrap()
        );
        // Channel mismatch must be rejected
        assert!(m.validate(UpdateChannel::Ai, false).is_err());

        // HTTP URL rejected when loopback is disallowed
        assert!(validate_url("http://example.com/latest.json", false).is_err());
        assert!(validate_url("http://127.0.0.1:8080/latest.json", false).is_err());
        assert!(validate_url("http://127.0.0.1:8080/latest.json", true).is_ok());
        assert!(validate_url("file:///etc/passwd", true).is_err());
    }

    #[test]
    fn update_state_persistence_and_throttle() {
        let dir = std::env::temp_dir().join(format!("phasic-upd-state-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let path = dir.join("update-state.json");

        let mut st = load_state_from(&path);
        assert!(st.auto_check);
        assert!(st.should_auto_check(1_000_000));

        st.last_checked_unix = Some(1_000_000);
        st.skipped_version = Some("0.3.1".into());
        save_state_to(&path, &st).unwrap();

        let loaded = load_state_from(&path);
        assert_eq!(loaded, st);
        assert!(loaded.is_skipped("0.3.1"));
        assert!(!loaded.is_skipped("0.3.2"));
        assert!(!loaded.should_auto_check(1_000_000 + CHECK_INTERVAL_SECS - 1));
        assert!(loaded.should_auto_check(1_000_000 + CHECK_INTERVAL_SECS));

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn access_token_round_trip_mask_and_delete() {
        let dir = std::env::temp_dir().join(format!("phasic-upd-tok-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let path = dir.join("update-token");

        assert_eq!(load_access_token_from(&path), None);
        save_access_token_to(&path, Some("  PHASIC-ABCD-EFGH-IJKL-MNOP  ")).unwrap();
        assert_eq!(
            load_access_token_from(&path).as_deref(),
            Some("PHASIC-ABCD-EFGH-IJKL-MNOP")
        );
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let mode = std::fs::metadata(&path).unwrap().permissions().mode() & 0o777;
            assert_eq!(mode, 0o600);
        }
        assert_eq!(mask_access_token("PHASIC-ABCD-EFGH-IJKL-MNOP"), "PHASIC-••••-MNOP");
        assert_eq!(mask_access_token("custom-secret-9999"), "••••-9999");
        assert_eq!(mask_access_token("short"), "••••");

        save_access_token_to(&path, None).unwrap();
        assert!(!path.exists());
        assert_eq!(load_access_token_from(&path), None);
        // Deleting an already-absent file succeeds cleanly.
        save_access_token_to(&path, Some("   ")).unwrap();

        let _ = std::fs::remove_dir_all(&dir);
    }
}
