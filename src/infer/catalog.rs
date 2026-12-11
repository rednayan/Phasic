//! Install recipes — how a model gets onto disk *without Phasic ever distributing it*.
//!
//! Some models carry licences that forbid commercial use (SleepFM-clinical is CC BY-NC 4.0,
//! code and weights alike).  Phasic must therefore never ship their weights, the ONNX graphs
//! converted from them, or their code.  What it ships instead is a **recipe**: where the
//! authors publish the model (a pinned commit), the sha256 of every file the conversion
//! reads or executes, the licence the user must accept, and the converter — our own script,
//! which imports the authors' code at run time and contains none of it.  The user's machine
//! then downloads, verifies, converts and installs (`app::model_install`).
//! See `docs/roadmap/model-installer-plan.md`.
//!
//! Pure data and validation: no IO, no network.  The installer and the UI both read from
//! here, so what the user is asked to accept and what the installer actually fetches can
//! never disagree.

use sha2::{Digest, Sha256};
use crate::signal::ChannelKind;

/// Broad task bucket used for catalog filtering and display.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, serde::Serialize, serde::Deserialize)]
pub enum TaskCategory {
    Sleep,
    Seizure,
    Pathology,
    Artifacts,
    Erp,
    Bci,
    Foundation,
    Other,
}

impl TaskCategory {
    pub const ALL: &'static [Self] = &[
        Self::Sleep, Self::Seizure, Self::Pathology, Self::Artifacts,
        Self::Erp, Self::Bci, Self::Foundation, Self::Other,
    ];

    pub fn label(self) -> &'static str {
        match self {
            Self::Sleep      => "Sleep",
            Self::Seizure    => "Seizure",
            Self::Pathology  => "Pathology",
            Self::Artifacts  => "Artifacts",
            Self::Erp        => "ERP",
            Self::Bci        => "BCI",
            Self::Foundation => "Foundation",
            Self::Other      => "Other",
        }
    }

    /// Best-effort category inference for imported or local-zoo manifests that carry no
    /// explicit category tag.
    pub fn infer(name: &str, task: &str, labels: &[String], is_embedding: bool) -> Self {
        if is_embedding { return Self::Foundation; }
        if super::sleep::stage_roles(labels).is_some() { return Self::Sleep; }
        let hay = format!("{} {} {}", name, task, labels.join(" ")).to_ascii_lowercase();
        if hay.contains("sleep") || hay.contains("staging") { return Self::Sleep; }
        if hay.contains("seizure") || hay.contains("epilep") || hay.contains("ictal") { return Self::Seizure; }
        if hay.contains("abnormal") || hay.contains("patholog") || hay.contains("diagnos") { return Self::Pathology; }
        if hay.contains("artifact") || hay.contains("artefact") || hay.contains("blink") { return Self::Artifacts; }
        if hay.contains("erp") || hay.contains("p300") || hay.contains("n400") || hay.contains("evoked") { return Self::Erp; }
        if hay.contains("motor") || hay.contains("imagery") || hay.contains("ssvep") || hay.contains("bci") { return Self::Bci; }
        Self::Other
    }
}

/// How a catalog recipe reaches disk on the user's machine.
#[derive(Clone, Copy, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub enum InstallKind {
    /// Downloads upstream source + weights and converts to ONNX locally (required for
    /// restricted-licence models Phasic cannot redistribute).
    LocalConvert,
    /// Downloads pre-converted ONNX graphs directly and verifies SHA-256 (permissive licences).
    DirectOnnx,
}

impl InstallKind {
    pub fn label(self) -> &'static str {
        match self {
            Self::LocalConvert => "local convert",
            Self::DirectOnnx   => "direct download",
        }
    }
}

/// Lightweight input/output summary carried by a recipe before anything is downloaded, so
/// the Model Library can display requirements and estimate compatibility pre-install.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ModelSpecs {
    pub sfreq_hz:         f32,
    pub window_s:         f64,
    pub span_s:           Option<f64>,
    pub channels_summary: &'static str,
    pub modalities:       &'static [ChannelKind],
    pub classes:          &'static [&'static str],
    /// Approximate installed ONNX size on disk (MB), excluding temporary conversion tools.
    pub output_mb:        u32,
}

/// The licence a model is distributed under, as the user must see it before installing.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Licence {
    /// Short name — `"CC BY-NC 4.0"`.
    pub name:          &'static str,
    /// The licence text.
    pub url:           &'static str,
    /// `false` = commercial use is forbidden, so installing requires explicit consent.
    pub commercial_ok: bool,
}

/// One upstream file the conversion reads or executes, pinned by content.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PinnedFile {
    /// Path inside the upstream tree, `/`-separated, relative.
    pub path:   &'static str,
    /// Lowercase hex sha256 of the file's bytes.
    pub sha256: &'static str,
}

/// Where the authors publish the model, frozen at one commit.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Upstream {
    /// `owner/name` on GitHub.
    pub repo:   &'static str,
    /// Full 40-character commit hash.  Never a branch: a recipe that follows `main` would
    /// install whatever the authors pushed last, unverified.
    pub commit: &'static str,
}

impl Upstream {
    /// The source archive for exactly [`Self::commit`].
    ///
    /// The archive's own bytes are *not* what gets verified — GitHub does not promise
    /// byte-stable tarballs — the files extracted from it are (see [`InstallRecipe::files`]).
    pub fn tarball_url(&self) -> String {
        format!("https://codeload.github.com/{}/tar.gz/{}", self.repo, self.commit)
    }

    /// The single top-level directory GitHub wraps the tree in: `<name>-<commit>/`.
    pub fn root_prefix(&self) -> String {
        let name = self.repo.rsplit('/').next().unwrap_or(self.repo);
        format!("{name}-{}/", self.commit)
    }

    /// The project page, for the "source" link shown to the user.
    pub fn page_url(&self) -> String { format!("https://github.com/{}", self.repo) }
}

/// The converter Phasic runs on the user's machine: a PEP 723 script plus its `uv` lock.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Converter {
    pub script: &'static str,
    pub lock:   &'static str,
}

impl Converter {
    /// sha256 of the script — recorded in the installed manifest, so an installed model says
    /// exactly which converter produced it.
    pub fn sha256(&self) -> String { sha256_hex(self.script.as_bytes()) }
}

/// Rough cost of an install, measured on a cold cache (model-installer-plan, Phase 0b), so
/// the user knows what they are agreeing to before they click.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Approx {
    /// Peak disk the install needs, including the conversion tools.
    pub disk_mb: u32,
    /// Wall time on a fast connection.
    pub minutes: u32,
}

/// Everything needed to install one model.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct InstallRecipe {
    /// Directory name under the user model dir, and the recipe's identity.
    pub id:           &'static str,
    pub display_name: &'static str,
    /// One line on what the model does.
    pub task:         &'static str,
    pub category:     TaskCategory,
    pub install_kind: InstallKind,
    pub specs:        ModelSpecs,
    /// Practical guidance and caveats shown in the Model Library inspector.
    pub notes:        &'static str,
    pub licence:      Licence,
    /// The credit the licence requires, shown before install and recorded after.
    pub attribution:  &'static str,
    pub upstream:     Upstream,
    /// Every upstream file the converter reads or executes.  Anything outside this list is
    /// never extracted, so unverified upstream code cannot run.
    pub files:        &'static [PinnedFile],
    pub converter:    Converter,
    pub approx:       Approx,
}

/// Why a recipe is unusable.  Built-in recipes are validated by a test; the installer
/// validates again before touching the network, so a bad recipe can never half-run.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum RecipeError {
    BadId(String),
    BadRepo(String),
    BadCommit(String),
    NoFiles,
    BadHash   { path: String },
    BadPath   { path: String },
    DuplicatePath { path: String },
    /// A restricted licence must say whom to credit and link its terms — the user cannot
    /// meaningfully consent to terms they were not shown.
    MissingTerms,
    EmptyConverter,
    BadSpecs(&'static str),
    BadUrl { what: String },
    MissingManifest,
    MissingOnnx,
    MissingLicenseFile,
    BadSize { path: String },
    BundleTooLarge,
    UnsupportedCatalogVersion { found: u32, supported: u32 },
    DuplicateId(String),
}

impl std::fmt::Display for RecipeError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::BadId(id)               => write!(f, "invalid recipe id {id:?}"),
            Self::BadRepo(r)              => write!(f, "invalid upstream repo {r:?} (expected owner/name)"),
            Self::BadCommit(c)            => write!(f, "commit {c:?} is not a full 40-character hash"),
            Self::NoFiles                 => write!(f, "recipe pins no files"),
            Self::BadHash { path }        => write!(f, "{path}: sha256 is not 64 lowercase hex digits"),
            Self::BadPath { path }        => write!(f, "{path}: must be a relative path inside the source tree"),
            Self::DuplicatePath { path }  => write!(f, "{path}: pinned twice"),
            Self::MissingTerms            => write!(f, "restricted licence without attribution or licence link"),
            Self::EmptyConverter          => write!(f, "converter script or lock is empty"),
            Self::BadSpecs(what)          => write!(f, "invalid model specs: {what}"),
            Self::BadUrl { what }         => write!(f, "invalid download URL ({what})"),
            Self::MissingManifest         => write!(f, "direct bundle must include manifest.json"),
            Self::MissingOnnx             => write!(f, "direct bundle must include at least one .onnx file"),
            Self::MissingLicenseFile      => write!(f, "restricted-licence bundle must include a LICENSE file"),
            Self::BadSize { path }        => write!(f, "{path}: file byte size must be > 0 and within limit"),
            Self::BundleTooLarge          => write!(f, "total direct bundle size exceeds limit"),
            Self::UnsupportedCatalogVersion { found, supported } =>
                write!(f, "catalog schema_version {found} is not supported (expected {supported})"),
            Self::DuplicateId(id)         => write!(f, "duplicate model id {id:?} in catalog"),
        }
    }
}

impl std::error::Error for RecipeError {}

fn is_hex(s: &str, len: usize) -> bool {
    s.len() == len && s.bytes().all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b))
}

fn is_windows_reserved(comp: &str) -> bool {
    let stem = comp.split('.').next().unwrap_or(comp);
    matches!(
        stem.to_ascii_uppercase().as_str(),
        "CON" | "PRN" | "AUX" | "NUL"
        | "COM1" | "COM2" | "COM3" | "COM4" | "COM5" | "COM6" | "COM7" | "COM8" | "COM9"
        | "LPT1" | "LPT2" | "LPT3" | "LPT4" | "LPT5" | "LPT6" | "LPT7" | "LPT8" | "LPT9"
    )
}

fn is_valid_repo(repo: &str) -> bool {
    let Some((owner, name)) = repo.split_once('/') else { return false };
    if name.contains('/') { return false; }
    let ok = |s: &str| {
        !s.is_empty() && s != "." && s != ".."
            && s.bytes().all(|b| b.is_ascii_alphanumeric() || matches!(b, b'.' | b'_' | b'-'))
    };
    ok(owner) && ok(name)
}

/// A path that stays inside the tree it is joined onto: relative, `/`-separated, no empty,
/// `.` or `..` components, no control characters, no trailing dots/spaces, and no Windows
/// reserved device names.  This is what stands between a recipe and a write to `/etc`.
pub fn is_safe_relative(path: &str) -> bool {
    !path.is_empty()
        && !path.starts_with('/')
        && !path.contains('\\')
        && !path.contains(':')
        && !path.chars().any(char::is_control)
        && path.split('/').all(|c| {
            !c.is_empty()
                && c != "."
                && c != ".."
                && !c.ends_with(['.', ' '])
                && !is_windows_reserved(c)
        })
}

impl InstallRecipe {
    pub fn validate(&self) -> Result<(), RecipeError> {
        if !is_safe_relative(self.id) || self.id.contains('/') {
            return Err(RecipeError::BadId(self.id.into()));
        }
        if !is_valid_repo(self.upstream.repo) {
            return Err(RecipeError::BadRepo(self.upstream.repo.into()));
        }
        if !is_hex(self.upstream.commit, 40) {
            return Err(RecipeError::BadCommit(self.upstream.commit.into()));
        }
        if self.files.is_empty() { return Err(RecipeError::NoFiles); }
        let mut seen: Vec<String> = Vec::with_capacity(self.files.len());
        for f in self.files {
            if !is_safe_relative(f.path) { return Err(RecipeError::BadPath { path: f.path.into() }); }
            if !is_hex(f.sha256, 64)     { return Err(RecipeError::BadHash { path: f.path.into() }); }
            let low = f.path.to_ascii_lowercase();
            if seen.iter().any(|p| *p == low || p.starts_with(&format!("{low}/")) || low.starts_with(&format!("{p}/"))) {
                return Err(RecipeError::DuplicatePath { path: f.path.into() });
            }
            seen.push(low);
        }
        if !self.licence.commercial_ok
            && (self.attribution.trim().is_empty()
                || !self.licence.url.trim().starts_with("https://"))
        {
            return Err(RecipeError::MissingTerms);
        }
        if self.converter.script.trim().is_empty() || self.converter.lock.trim().is_empty() {
            return Err(RecipeError::EmptyConverter);
        }
        if !self.specs.sfreq_hz.is_finite() || self.specs.sfreq_hz <= 0.0 {
            return Err(RecipeError::BadSpecs("sfreq_hz must be finite and > 0"));
        }
        if !self.specs.window_s.is_finite() || self.specs.window_s <= 0.0 {
            return Err(RecipeError::BadSpecs("window_s must be finite and > 0"));
        }
        Ok(())
    }

    /// The pinned hash for `path`, if the recipe pins it.
    pub fn expected(&self, path: &str) -> Option<&'static str> {
        self.files.iter().find(|f| f.path == path).map(|f| f.sha256)
    }
}

/// Lowercase hex sha256.
pub fn sha256_hex(bytes: &[u8]) -> String {
    Sha256::digest(bytes).iter().map(|b| format!("{b:02x}")).collect()
}

// ── Direct SHA-256 ONNX bundles & remote catalog.json (v1) ───────────────────────────────

/// Current remote `catalog.json` schema version.
pub const CATALOG_SCHEMA_VERSION: u32 = 1;

/// Default remote catalog URL (official Hugging Face Hub org; overridable via
/// `PHASIC_CATALOG_URL` or custom catalog URLs in the Model Library).
pub const DEFAULT_CATALOG_URL: &str =
    "https://huggingface.co/phasicapp/catalog/resolve/main/catalog.json";

/// Maximum allowed size of a single direct-downloaded model file (4 GiB).
pub const MAX_DIRECT_FILE_BYTES: u64 = 4 * 1024 * 1024 * 1024;

/// Maximum allowed combined size of one direct-downloaded model bundle (8 GiB).
pub const MAX_DIRECT_BUNDLE_BYTES: u64 = 8 * 1024 * 1024 * 1024;

/// One pinned file inside a [`DirectRecipe`] bundle (`manifest.json`, `.onnx`, `LICENSE`, …).
#[derive(Clone, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct DirectFile {
    /// Relative `/`-separated destination path inside `<user_models_dir>/<id>/`.
    pub path:    String,
    /// Primary HTTPS download URL (pinned revision URL on HF Hub, GitHub Releases, R2, …).
    pub url:     String,
    /// Optional fallback HTTPS mirror URLs, all verified against the same `sha256` and `bytes`.
    #[serde(default)]
    pub mirrors: Vec<String>,
    /// Lowercase 64-character hex SHA-256 digest of the file.
    pub sha256:  String,
    /// Exact expected byte length of the file.
    pub bytes:   u64,
}

/// Owned serialisable model specification summary carried by remote `catalog.json` entries.
#[derive(Clone, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct OwnedModelSpecs {
    pub sfreq_hz:         f32,
    pub window_s:         f64,
    #[serde(default)]
    pub span_s:           Option<f64>,
    pub channels_summary: String,
    pub modalities:       Vec<ChannelKind>,
    #[serde(default)]
    pub classes:          Vec<String>,
    pub output_mb:        u32,
}

/// Owned serialisable licence descriptor carried by remote `catalog.json` entries.
#[derive(Clone, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct OwnedLicence {
    pub name:          String,
    pub url:           String,
    pub commercial_ok: bool,
}

/// A data-only pre-converted ONNX bundle installable directly over HTTPS with zero Python.
#[derive(Clone, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct DirectRecipe {
    pub id:           String,
    pub display_name: String,
    pub task:         String,
    pub category:     TaskCategory,
    pub specs:        OwnedModelSpecs,
    #[serde(default)]
    pub notes:        String,
    pub licence:      OwnedLicence,
    #[serde(default)]
    pub attribution:  String,
    pub source_url:   String,
    #[serde(default)]
    pub source_label: String,
    #[serde(default)]
    pub version:      String,
    #[serde(default)]
    pub parity_err:   Option<f64>,
    pub files:        Vec<DirectFile>,
}

/// A remote or local `catalog.json` index of [`DirectRecipe`] bundles.
#[derive(Clone, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct CatalogIndex {
    pub schema_version: u32,
    #[serde(default)]
    pub catalog_name:   String,
    #[serde(default)]
    pub updated_at:     String,
    pub models:         Vec<DirectRecipe>,
}

fn is_valid_url(url: &str, https_only: bool) -> bool {
    let trimmed = url.trim();
    if trimmed.is_empty()
        || trimmed != url
        || trimmed.chars().any(|c| c.is_control() || c.is_whitespace())
    {
        return false;
    }
    if https_only {
        trimmed.starts_with("https://") && trimmed.len() > "https://".len()
    } else {
        (trimmed.starts_with("https://") && trimmed.len() > "https://".len())
            || (trimmed.starts_with("http://") && trimmed.len() > "http://".len())
    }
}

fn is_root_license_file(path: &str) -> bool {
    !path.contains('/')
        && matches!(
            path.to_ascii_lowercase().as_str(),
            "license" | "license.txt" | "license.md"
        )
}

impl DirectRecipe {
    /// Combined expected download size in bytes across all pinned files.
    pub fn total_bytes(&self) -> u64 {
        self.files.iter().fold(0u64, |acc, f| acc.saturating_add(f.bytes))
    }

    /// Validate every path, hash, URL, size bound, licence term, and spec field before any
    /// network request or disk write is attempted.
    pub fn validate(&self, https_only: bool) -> Result<(), RecipeError> {
        if !is_safe_relative(&self.id) || self.id.contains('/') {
            return Err(RecipeError::BadId(self.id.clone()));
        }
        if self.display_name.trim().is_empty() {
            return Err(RecipeError::BadSpecs("display_name must not be empty"));
        }
        if self.licence.name.trim().is_empty() {
            return Err(RecipeError::BadSpecs("licence.name must not be empty"));
        }
        if !is_valid_url(&self.source_url, https_only) {
            return Err(RecipeError::BadUrl { what: format!("source_url {:?}", self.source_url) });
        }
        if !self.licence.url.is_empty() && !is_valid_url(&self.licence.url, https_only) {
            return Err(RecipeError::BadUrl { what: format!("licence.url {:?}", self.licence.url) });
        }
        if self.files.is_empty() {
            return Err(RecipeError::NoFiles);
        }

        let mut seen: Vec<String> = Vec::with_capacity(self.files.len());
        let mut total_bytes: u64 = 0;
        let mut has_manifest = false;
        let mut has_onnx = false;
        let mut has_license = false;

        for f in &self.files {
            if !is_safe_relative(&f.path) {
                return Err(RecipeError::BadPath { path: f.path.clone() });
            }
            if !is_hex(&f.sha256, 64) {
                return Err(RecipeError::BadHash { path: f.path.clone() });
            }
            if f.bytes == 0 || f.bytes > MAX_DIRECT_FILE_BYTES {
                return Err(RecipeError::BadSize { path: f.path.clone() });
            }
            if !is_valid_url(&f.url, https_only) {
                return Err(RecipeError::BadUrl { what: format!("{} url {:?}", f.path, f.url) });
            }
            for m in &f.mirrors {
                if !is_valid_url(m, https_only) {
                    return Err(RecipeError::BadUrl { what: format!("{} mirror {:?}", f.path, m) });
                }
            }
            total_bytes = total_bytes.checked_add(f.bytes).ok_or(RecipeError::BundleTooLarge)?;
            if total_bytes > MAX_DIRECT_BUNDLE_BYTES {
                return Err(RecipeError::BundleTooLarge);
            }
            let low = f.path.to_ascii_lowercase();
            if seen.iter().any(|p| *p == low || p.starts_with(&format!("{low}/")) || low.starts_with(&format!("{p}/"))) {
                return Err(RecipeError::DuplicatePath { path: f.path.clone() });
            }
            if low == "manifest.json" {
                has_manifest = true;
            }
            if low.ends_with(".onnx") {
                has_onnx = true;
            }
            if is_root_license_file(&f.path) {
                has_license = true;
            }
            seen.push(low);
        }

        if !has_manifest {
            return Err(RecipeError::MissingManifest);
        }
        if !has_onnx {
            return Err(RecipeError::MissingOnnx);
        }
        if !self.licence.commercial_ok {
            if self.attribution.trim().is_empty() || !is_valid_url(&self.licence.url, https_only) {
                return Err(RecipeError::MissingTerms);
            }
            if !has_license {
                return Err(RecipeError::MissingLicenseFile);
            }
        }
        if !self.specs.sfreq_hz.is_finite() || self.specs.sfreq_hz <= 0.0 {
            return Err(RecipeError::BadSpecs("sfreq_hz must be finite and > 0"));
        }
        if !self.specs.window_s.is_finite() || self.specs.window_s <= 0.0 {
            return Err(RecipeError::BadSpecs("window_s must be finite and > 0"));
        }
        if let Some(sp) = self.specs.span_s {
            if !sp.is_finite() || sp <= 0.0 {
                return Err(RecipeError::BadSpecs("span_s must be finite and > 0"));
            }
        }
        Ok(())
    }
}

impl CatalogIndex {
    /// Parse and strictly validate a `catalog.json` document.
    pub fn from_json_str(s: &str, https_only: bool) -> Result<Self, String> {
        let index: Self = serde_json::from_str(s)
            .map_err(|e| format!("invalid catalog JSON: {e}"))?;
        if index.schema_version != CATALOG_SCHEMA_VERSION {
            return Err(RecipeError::UnsupportedCatalogVersion {
                found: index.schema_version,
                supported: CATALOG_SCHEMA_VERSION,
            }.to_string());
        }
        let mut ids: Vec<String> = Vec::with_capacity(index.models.len());
        for m in &index.models {
            let low = m.id.to_ascii_lowercase();
            if ids.contains(&low) {
                return Err(RecipeError::DuplicateId(m.id.clone()).to_string());
            }
            m.validate(https_only)
                .map_err(|e| format!("model \"{}\": {e}", m.id))?;
            ids.push(low);
        }
        Ok(index)
    }
}

// ── uv, the converter's toolchain ─────────────────────────────────────────────────────────

/// The oldest `uv` on PATH we accept — the version the converter's lock was written and
/// tested with.  An older uv on PATH is ignored and the pinned release downloaded instead,
/// rather than trusting an untested `--locked --script` behaviour.
pub const UV_MIN: (u32, u32, u32) = (0, 9, 21);

/// The uv release downloaded when none is on PATH.  MIT / Apache-2.0.
pub const UV_PIN: &str = "0.9.21";

/// Pinned uv archives, by Rust target triple (Linux, macOS, and Windows).
pub const UV_ARCHIVES: &[(&str, &str)] = &[
    ("x86_64-unknown-linux-gnu",  "0a1ab27383c28ef1c041f85cbbc609d8e3752dfb4b238d2ad97b208a52232baf"),
    ("aarch64-unknown-linux-gnu", "416984484783a357170c43f98e7d2d203f1fb595d6b3b95131513c53e50986ef"),
    ("x86_64-apple-darwin",       "26390da48bd55e21ab62451a80ad240ef6df10d4c48ec199cbb34c18b4288983"),
    ("aarch64-apple-darwin",      "473977236ef8ac5937c80de08a3599cb6ed6021d0e015e10f88076767877a153"),
    ("x86_64-pc-windows-msvc",    "d27952e73183ef8f6ee8c2a50cf8b3f2e08e01b6a9279a00a85cb261ea8d8337"),
    ("aarch64-pc-windows-msvc",   "54f66a44108b1b68583c9da0a515195d011189874ec9547710c032801726e042"),
];

/// This build's target triple, as uv names its archives — `None` where no archive is pinned.
pub fn uv_triple() -> Option<&'static str> {
    if cfg!(all(target_os = "linux", target_env = "musl")) {
        return None;
    }
    let t = match (std::env::consts::ARCH, std::env::consts::OS) {
        ("x86_64",  "linux")   => "x86_64-unknown-linux-gnu",
        ("aarch64", "linux")   => "aarch64-unknown-linux-gnu",
        ("x86_64",  "macos")   => "x86_64-apple-darwin",
        ("aarch64", "macos")   => "aarch64-apple-darwin",
        ("x86_64",  "windows") => "x86_64-pc-windows-msvc",
        ("aarch64", "windows") => "aarch64-pc-windows-msvc",
        _ => return None,
    };
    Some(t)
}

/// Platforms where the pinned PyTorch / ONNX Runtime converter lockfile cannot succeed.
pub fn check_convert_platform() -> Result<(), &'static str> {
    if cfg!(all(target_os = "linux", target_env = "musl")) {
        return Err("in-app conversion requires glibc Linux (PyTorch/ONNX Runtime wheels are unavailable for musl); use Import converted folder…");
    }
    if cfg!(all(target_os = "macos", target_arch = "x86_64")) {
        return Err("in-app model conversion requires Apple Silicon on macOS (the pinned PyTorch lockfile has no Intel x86_64 wheel); use Import converted folder…");
    }
    Ok(())
}

/// Optional platform advisory shown in the "Get models" modal.
pub fn platform_convert_note() -> Option<&'static str> {
    if cfg!(all(target_os = "linux", target_arch = "aarch64")) {
        Some("Note: Linux ARM64 compiles h5py from source and requires gcc + libhdf5-dev.")
    } else {
        None
    }
}

/// Download URL and pinned sha256 of the uv archive for `triple`.
pub fn uv_archive(triple: &str) -> Option<(String, &'static str)> {
    UV_ARCHIVES.iter().find(|(t, _)| *t == triple).map(|(t, h)| {
        let ext = if t.contains("windows") { "zip" } else { "tar.gz" };
        (format!("https://github.com/astral-sh/uv/releases/download/{UV_PIN}/uv-{t}.{ext}"), *h)
    })
}

/// Parse `uv --version` output (`"uv 0.9.21 (abc 2025-…)"`) into a version triple.
pub fn parse_uv_version(out: &str) -> Option<(u32, u32, u32)> {
    let v = out.split_whitespace().nth(1)?;
    let mut it = v.split(['.', '-', '+']).map(|p| p.parse::<u32>().ok());
    Some((it.next()??, it.next()??, it.next().flatten().unwrap_or(0)))
}

// ── the built-in recipes ──────────────────────────────────────────────────────────────────

/// SleepFM-clinical sleep staging (Thapa et al., Nature Medicine 2026).
pub const SLEEPFM: InstallRecipe = InstallRecipe {
    id:           "sleepfm",
    display_name: "SleepFM-clinical — sleep staging",
    task:         "Sleep staging (Wake, N1, N2, N3, REM) from PSG: brain, respiratory, ECG and EMG channels",
    category:     TaskCategory::Sleep,
    install_kind: InstallKind::LocalConvert,
    specs: ModelSpecs {
        sfreq_hz:         128.0,
        window_s:         300.0,
        span_s:           Some(5.0),
        channels_summary: "Dynamic: EEG/EOG (BAS), Resp, ECG, EMG",
        modalities:       &[ChannelKind::Eeg, ChannelKind::Eog, ChannelKind::Resp, ChannelKind::Ecg, ChannelKind::Emg],
        classes:          &["Wake", "N1", "N2", "N3", "REM"],
        output_mb:        41,
    },
    notes:        "Expected agreement with human scoring is ~70–80% (human inter-scorer agreement is ~82%). \
                   Requires 5-minute (300 s) contiguous windows and all four PSG channel groups.",
    licence: Licence {
        name:          "CC BY-NC 4.0",
        url:           "https://creativecommons.org/licenses/by-nc/4.0/",
        commercial_ok: false,
    },
    // The copyright line is upstream's LICENSE verbatim; the citation is its README's BibTeX.
    attribution:  "SleepFM-clinical, Copyright (c) 2025 Rahul Thapa, licensed CC BY-NC 4.0. \
                   Cite: Thapa et al., \"A multimodal sleep foundation model for disease \
                   prediction\", Nature Medicine (2026). Converted to ONNX on this computer by \
                   Phasic; the conversion changes the format, not the model.",
    upstream: Upstream {
        repo:   "zou-group/sleepfm-clinical",
        commit: "2bcbae04c3592f61352addb7ac3d4193f0a3ca25",
    },
    // Everything the converter reads, imports or executes — and the licence itself, which
    // is installed beside the model so the terms travel with it.
    files: &[
        PinnedFile { path: "LICENSE",                                          sha256: "f81e24449024bc98a6f27ac25b9792965fa95aede0a647aa87f47eb997b9c200" },
        PinnedFile { path: "sleepfm/models/__init__.py",                       sha256: "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855" },
        PinnedFile { path: "sleepfm/models/models.py",                         sha256: "b4f66873f863c0205bba14d02ba27d54de623b038c674144f6ff04b742f81e9c" },
        PinnedFile { path: "sleepfm/models/dataset.py",                        sha256: "31ecb7c839f6c3de4180a2bb3094d6a3a75a86f24ad63fc62743b6f3e7db858d" },
        PinnedFile { path: "sleepfm/preprocessing/preprocessing.py",           sha256: "a8732ad3a3c698de8cb42a07510190a3d615bead7085e3312311fdbda24ee58e" },
        PinnedFile { path: "sleepfm/utils.py",                                 sha256: "8103b1bb76d68617d3af1df6d2fe9cb9b12ffc2ed2a2532d212f646e8b7ec5a6" },
        PinnedFile { path: "sleepfm/configs/channel_groups.json",              sha256: "03faba1ed1fd296ba345f98484f1677d856497ae4abc9812035296ed5de8ba43" },
        PinnedFile { path: "sleepfm/checkpoints/model_base/config.json",       sha256: "8ca2c62066ccdb19de18b44794c6050c1fa69c6dc2c62ea2767095c2fc3c2922" },
        PinnedFile { path: "sleepfm/checkpoints/model_base/best.pt",           sha256: "ffc9fc10233ebc4d0aae71abce87070db51b8bac6e4b16a5c1b4401a5f73f799" },
        PinnedFile { path: "sleepfm/checkpoints/model_sleep_staging/config.json", sha256: "ec814f93f479eb26bdb6fdfddcd6be56577a779f9c7b5b8375f4749d7b20d0ed" },
        PinnedFile { path: "sleepfm/checkpoints/model_sleep_staging/best.pth", sha256: "a742faf4dd9a1f5ebcccc464894081480217e683974750eb3f10e6c4d1b0fde9" },
        PinnedFile { path: "notebooks/demo_data/demo_psg.edf",                 sha256: "cfc81a358d8d53ccd3ad458d876f3061629f207294b6a31cf70e6052ecb18753" },
    ],
    converter: Converter {
        script: include_str!("../../scripts/export_sleepfm.py"),
        lock:   include_str!("../../scripts/export_sleepfm.py.lock"),
    },
    // Measured 2026-11-15 on a cold cache (Linux x86_64): 1.2 GB packages + 85 MB Python +
    // 50 MB source + ~41 MB model, 93 s end to end on a fast connection.
    approx: Approx { disk_mb: 1_400, minutes: 2 },
};

/// Meta Universal Brain (xtiny) — arbitrary-montage 200 Hz EEG foundation encoder.
pub const UNIVERSAL_BRAIN_XTINY: InstallRecipe = InstallRecipe {
    id:           "universal-brain-xtiny",
    display_name: "Universal Brain (xtiny) — EEG foundation encoder",
    task:         "Arbitrary-montage 200 Hz EEG foundation embeddings (128-D) with 3D electrode coordinates for few-shot probes",
    category:     TaskCategory::Foundation,
    install_kind: InstallKind::LocalConvert,
    specs: ModelSpecs {
        sfreq_hz:         200.0,
        window_s:         8.0,
        span_s:           None,
        channels_summary: "Dynamic: any EEG montage (auto 3D coords)",
        modalities:       &[ChannelKind::Eeg],
        classes:          &[],
        output_mb:        7,
    },
    notes:        "Zero-shot arbitrary-montage EEG encoder (1.82M EEG params, 7 MB ONNX). Extracts 128-D \
                   embeddings per 8 s window using Phasic's automatic 3D electrode coordinates; train a \
                   Cosine or Ridge few-shot probe from annotations in the Infer pane. Code is MIT; \
                   pretrained weights are CC BY-NC 4.0 (non-commercial research only).",
    licence: Licence {
        name:          "CC BY-NC 4.0",
        url:           "https://creativecommons.org/licenses/by-nc/4.0/",
        commercial_ok: false,
    },
    attribution:  "Universal Brain (xtiny), Copyright (c) Meta Platforms, Inc. and affiliates. \
                   Code licensed MIT; pretrained weights licensed CC BY-NC 4.0 (non-commercial use only). \
                   Converted to ONNX on this computer by Phasic; the conversion changes the format, not the model.",
    upstream: Upstream {
        repo:   "facebookresearch/universal-brain",
        commit: "8bb91c7dfe6336eb3839436aee4568d4b9bad0ed",
    },
    files: &[
        PinnedFile { path: "LICENSE", sha256: "da6d3703ed11cbe42bd212c725957c98da23cbff1998c05fa4b3d976d1a58e93" },
    ],
    converter: Converter {
        script: include_str!("../../scripts/export_universal_brain.py"),
        lock:   include_str!("../../scripts/export_universal_brain.py.lock"),
    },
    // Measured on Linux x86_64 (CPU-only PyTorch wheels): ~2.2 GB uv env + 185 MB HF checkpoint -> 7 MB ONNX.
    approx: Approx { disk_mb: 2_400, minutes: 3 },
};

/// The built-in local-convert models Phasic can install on this machine.
pub fn builtin() -> &'static [InstallRecipe] { &[SLEEPFM, UNIVERSAL_BRAIN_XTINY] }

/// Look a recipe up by id.
pub fn find(id: &str) -> Option<&'static InstallRecipe> { builtin().iter().find(|r| r.id == id) }

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn builtin_recipes_validate() {
        for r in builtin() {
            r.validate().unwrap_or_else(|e| panic!("{}: {e}", r.id));
        }
    }

    #[test]
    fn builtin_ids_are_unique() {
        let mut ids: Vec<_> = builtin().iter().map(|r| r.id).collect();
        ids.sort();
        ids.dedup();
        assert_eq!(ids.len(), builtin().len());
    }

    /// The licence-hygiene guard (model-installer-plan Phase 0a): the converter is embedded
    /// in the binary, so it must not restate upstream's code.  These are lines of upstream's
    /// `SetTransformer.forward`; the converter calls that method instead of copying it.
    #[test]
    fn embedded_converter_restates_no_upstream_code() {
        let script = SLEEPFM.converter.script;
        for marker in [
            "rearrange(x, 'b c s e -> (b s) c e')",
            "mask = rearrange(mask, 'b t c -> (b t) c')",
            "x = self.spatial_pooling(x, mask)",
            "e.patch_embedding(x)",
            "e.spatial_pooling(x, m)",
        ] {
            assert!(!script.contains(marker), "converter restates upstream: {marker}");
        }
        // …and it does drive upstream's own forward.
        assert!(script.contains("self.enc(x, mask)[1]"));
    }

    /// The converter must speak the headless protocol the installer reads.
    #[test]
    fn embedded_converter_is_headless() {
        let s = SLEEPFM.converter.script;
        assert!(s.contains("--json-progress"));
        assert!(s.contains("weights_only=True"));
        assert!(s.contains("EXIT_PARITY"));
    }

    #[test]
    fn rejects_bad_hash_path_and_commit() {
        const BAD_HASH: &[PinnedFile] = &[PinnedFile { path: "a.py", sha256: "ABC" }];
        const UPPER:    &[PinnedFile] = &[PinnedFile { path: "a.py", sha256: "F81E24449024BC98A6F27AC25B9792965FA95AEDE0A647AA87F47EB997B9C200" }];
        const ESCAPE:   &[PinnedFile] = &[PinnedFile { path: "../etc/passwd", sha256: SLEEPFM.files[0].sha256 }];
        const ABS:      &[PinnedFile] = &[PinnedFile { path: "/etc/passwd",   sha256: SLEEPFM.files[0].sha256 }];
        const DUP:      &[PinnedFile] = &[SLEEPFM.files[0], SLEEPFM.files[0]];

        let with = |files: &'static [PinnedFile]| InstallRecipe { files, ..SLEEPFM };
        assert!(matches!(with(BAD_HASH).validate(), Err(RecipeError::BadHash { .. })));
        assert!(matches!(with(UPPER).validate(),    Err(RecipeError::BadHash { .. })));
        assert!(matches!(with(ESCAPE).validate(),   Err(RecipeError::BadPath { .. })));
        assert!(matches!(with(ABS).validate(),      Err(RecipeError::BadPath { .. })));
        assert!(matches!(with(DUP).validate(),      Err(RecipeError::DuplicatePath { .. })));
        assert_eq!(with(&[]).validate(), Err(RecipeError::NoFiles));

        let branch = InstallRecipe { upstream: Upstream { commit: "main", ..SLEEPFM.upstream }, ..SLEEPFM };
        assert!(matches!(branch.validate(), Err(RecipeError::BadCommit(_))));

        let id = InstallRecipe { id: "../x", ..SLEEPFM };
        assert!(matches!(id.validate(), Err(RecipeError::BadId(_))));
    }

    #[test]
    fn restricted_licence_needs_terms() {
        let r = InstallRecipe { attribution: "  ", ..SLEEPFM };
        assert_eq!(r.validate(), Err(RecipeError::MissingTerms));
        // A permissive model may omit them.
        let ok = InstallRecipe { attribution: "",
                                 licence: Licence { commercial_ok: true, ..SLEEPFM.licence },
                                 ..SLEEPFM };
        assert_eq!(ok.validate(), Ok(()));
    }

    #[test]
    fn safe_relative_paths() {
        for ok in ["LICENSE", "a/b/c.py", "x.y/z"] { assert!(is_safe_relative(ok), "{ok}"); }
        for bad in ["", "/a", "a/../b", "./a", "a//b", "a\\b", "C:/x", "a/",
                    "a\0b", "a\nb", "CON", "dir/nul.txt", "trail.", "trail "] {
            assert!(!is_safe_relative(bad), "{bad}");
        }
    }

    #[test]
    fn validates_repo_case_duplicates_prefix_overlap_and_https_licence() {
        const CASE_DUP: &[PinnedFile] = &[
            PinnedFile { path: "A/b.py", sha256: SLEEPFM.files[0].sha256 },
            PinnedFile { path: "a/B.py", sha256: SLEEPFM.files[0].sha256 },
        ];
        const PREFIX: &[PinnedFile] = &[
            PinnedFile { path: "a",     sha256: SLEEPFM.files[0].sha256 },
            PinnedFile { path: "a/b.py", sha256: SLEEPFM.files[0].sha256 },
        ];
        let bad_repo = InstallRecipe { upstream: Upstream { repo: "bad repo/x", ..SLEEPFM.upstream }, ..SLEEPFM };
        assert!(matches!(bad_repo.validate(), Err(RecipeError::BadRepo(_))));
        assert!(matches!(InstallRecipe { files: CASE_DUP, ..SLEEPFM }.validate(), Err(RecipeError::DuplicatePath { .. })));
        assert!(matches!(InstallRecipe { files: PREFIX, ..SLEEPFM }.validate(), Err(RecipeError::DuplicatePath { .. })));
        let http_lic = InstallRecipe { licence: Licence { url: "http://example.invalid/l", ..SLEEPFM.licence }, ..SLEEPFM };
        assert_eq!(http_lic.validate(), Err(RecipeError::MissingTerms));
    }

    #[test]
    fn upstream_urls() {
        let u = SLEEPFM.upstream;
        assert_eq!(u.tarball_url(),
            "https://codeload.github.com/zou-group/sleepfm-clinical/tar.gz/2bcbae04c3592f61352addb7ac3d4193f0a3ca25");
        assert_eq!(u.root_prefix(), "sleepfm-clinical-2bcbae04c3592f61352addb7ac3d4193f0a3ca25/");
        assert_eq!(u.page_url(), "https://github.com/zou-group/sleepfm-clinical");
    }

    #[test]
    fn sha256_known_vectors() {
        assert_eq!(sha256_hex(b""), "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855");
        assert_eq!(sha256_hex(b"abc"), "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad");
        assert_eq!(SLEEPFM.converter.sha256().len(), 64);
    }

    #[test]
    fn uv_version_parsing_and_archives() {
        assert_eq!(parse_uv_version("uv 0.9.21 (0dc9556ad 2025-12-30)"), Some((0, 9, 21)));
        assert_eq!(parse_uv_version("uv 0.6.0"), Some((0, 6, 0)));
        assert_eq!(parse_uv_version("uv 1.2"), Some((1, 2, 0)));
        assert_eq!(parse_uv_version("garbage"), None);
        assert!((0, 9, 21) >= UV_MIN && (0, 9, 20) < UV_MIN && (0, 6, 0) < UV_MIN);
        for (t, h) in UV_ARCHIVES {
            assert!(is_hex(h, 64), "{t}");
            let ext = if t.contains("windows") { "zip" } else { "tar.gz" };
            assert!(uv_archive(t).unwrap().0.ends_with(&format!("uv-{t}.{ext}")));
        }
        assert!(uv_archive("x86_64-pc-windows-msvc").is_some());
        assert!(uv_archive("aarch64-pc-windows-msvc").is_some());
        assert!(uv_archive("unknown-target").is_none());
    }

    #[test]
    fn task_category_infers_known_domains() {
        let s = |v: &[&str]| v.iter().map(|x| x.to_string()).collect::<Vec<_>>();
        assert_eq!(TaskCategory::infer("SleepFM", "", &s(&["Wake", "N1", "N2", "N3", "REM"]), false), TaskCategory::Sleep);
        assert_eq!(TaskCategory::infer("BIOT", "seizure detection", &s(&["non_seizure", "seizure"]), false), TaskCategory::Seizure);
        assert_eq!(TaskCategory::infer("BIOT TUAB", "abnormal EEG", &s(&["normal", "abnormal"]), false), TaskCategory::Pathology);
        assert_eq!(TaskCategory::infer("REVE-base", "", &[], true), TaskCategory::Foundation);
        assert_eq!(TaskCategory::infer("Custom", "unknown", &s(&["a", "b"]), false), TaskCategory::Other);
    }

    #[test]
    fn sleepfm_specs_are_valid() {
        assert_eq!(SLEEPFM.category, TaskCategory::Sleep);
        assert_eq!(SLEEPFM.install_kind, InstallKind::LocalConvert);
        assert!(SLEEPFM.specs.sfreq_hz > 0.0 && SLEEPFM.specs.window_s > 0.0);
        assert_eq!(SLEEPFM.specs.classes.len(), 5);
        assert!(!SLEEPFM.specs.modalities.is_empty());
        let bad = InstallRecipe { specs: ModelSpecs { sfreq_hz: 0.0, ..SLEEPFM.specs }, ..SLEEPFM };
        assert!(matches!(bad.validate(), Err(RecipeError::BadSpecs(_))));
    }

    #[test]
    fn universal_brain_specs_are_valid() {
        UNIVERSAL_BRAIN_XTINY.validate().expect("universal-brain-xtiny recipe validates");
        assert_eq!(UNIVERSAL_BRAIN_XTINY.category, TaskCategory::Foundation);
        assert_eq!(UNIVERSAL_BRAIN_XTINY.install_kind, InstallKind::LocalConvert);
        assert!(!UNIVERSAL_BRAIN_XTINY.licence.commercial_ok);
        assert_eq!(UNIVERSAL_BRAIN_XTINY.specs.output_mb, 7);
        assert_eq!(UNIVERSAL_BRAIN_XTINY.specs.modalities, &[ChannelKind::Eeg]);
        assert!(UNIVERSAL_BRAIN_XTINY.specs.classes.is_empty());
        assert_eq!(UNIVERSAL_BRAIN_XTINY.upstream.commit.len(), 40);
        assert!(find("universal-brain-xtiny").is_some());
    }

    fn sample_direct_recipe() -> DirectRecipe {
        let h = "a".repeat(64);
        DirectRecipe {
            id:           "biot-chbmit".into(),
            display_name: "BIOT Seizure (CHB-MIT)".into(),
            task:         "Seizure detection on 16-ch bipolar EEG".into(),
            category:     TaskCategory::Seizure,
            specs: OwnedModelSpecs {
                sfreq_hz:         200.0,
                window_s:         10.0,
                span_s:           None,
                channels_summary: "16 bipolar EEG".into(),
                modalities:       vec![ChannelKind::Eeg],
                classes:          vec!["non_seizure".into(), "seizure".into()],
                output_mb:        14,
            },
            notes:        "Auto-derives bipolar montage from monopolar EEG.".into(),
            licence: OwnedLicence {
                name:          "MIT / ODC-By 1.0".into(),
                url:           "https://opensource.org/licenses/MIT".into(),
                commercial_ok: true,
            },
            attribution:  "Yang et al. (2023) BIOT; Shoeb (2009) CHB-MIT".into(),
            source_url:   "https://huggingface.co/phasicapp/biot-chbmit-onnx".into(),
            source_label: "phasicapp/biot-chbmit-onnx @ 0123456".into(),
            version:      "0123456789abcdef0123456789abcdef01234567".into(),
            parity_err:   Some(1.2e-6),
            files: vec![
                DirectFile {
                    path:    "manifest.json".into(),
                    url:     "https://huggingface.co/phasicapp/biot-chbmit-onnx/resolve/0123456/manifest.json".into(),
                    mirrors: Vec::new(),
                    sha256:  h.clone(),
                    bytes:   1024,
                },
                DirectFile {
                    path:    "classifier.onnx".into(),
                    url:     "https://huggingface.co/phasicapp/biot-chbmit-onnx/resolve/0123456/classifier.onnx".into(),
                    mirrors: vec!["https://mirror.example.org/biot/classifier.onnx".into()],
                    sha256:  h.clone(),
                    bytes:   14_000_000,
                },
                DirectFile {
                    path:    "LICENSE".into(),
                    url:     "https://huggingface.co/phasicapp/biot-chbmit-onnx/resolve/0123456/LICENSE".into(),
                    mirrors: Vec::new(),
                    sha256:  h,
                    bytes:   512,
                },
            ],
        }
    }

    #[test]
    fn catalog_index_round_trips_and_validates_direct_recipes() {
        let r = sample_direct_recipe();
        assert_eq!(r.validate(true), Ok(()));
        assert_eq!(r.total_bytes(), 1024 + 14_000_000 + 512);

        let idx = CatalogIndex {
            schema_version: CATALOG_SCHEMA_VERSION,
            catalog_name:   "Phasic Official".into(),
            updated_at:     "2026-12-08T00:00:00Z".into(),
            models:         vec![r.clone()],
        };
        let json = serde_json::to_string_pretty(&idx).unwrap();
        let parsed = CatalogIndex::from_json_str(&json, true).expect("valid catalog");
        assert_eq!(parsed, idx);

        // Unsupported schema version rejected.
        let bad_ver = CatalogIndex { schema_version: 99, ..idx.clone() };
        assert!(CatalogIndex::from_json_str(&serde_json::to_string(&bad_ver).unwrap(), true).is_err());

        // Duplicate IDs (case-insensitive) rejected.
        let mut r2 = r.clone();
        r2.id = "BIOT-CHBMIT".into();
        let dup = CatalogIndex { models: vec![r.clone(), r2], ..idx };
        assert!(CatalogIndex::from_json_str(&serde_json::to_string(&dup).unwrap(), true).is_err());
    }

    #[test]
    fn direct_recipe_rejects_bad_paths_hashes_urls_sizes_and_missing_files() {
        let base = sample_direct_recipe();

        // Unsafe path.
        let mut bad = base.clone();
        bad.files[1].path = "../escape.onnx".into();
        assert!(matches!(bad.validate(true), Err(RecipeError::BadPath { .. })));

        // Bad SHA-256 (uppercase / wrong length).
        let mut bad = base.clone();
        bad.files[0].sha256 = "A".repeat(64);
        assert!(matches!(bad.validate(true), Err(RecipeError::BadHash { .. })));

        // Non-HTTPS URL rejected in production mode, allowed in loopback test mode.
        let mut bad = base.clone();
        bad.files[1].url = "http://127.0.0.1:8080/classifier.onnx".into();
        assert!(matches!(bad.validate(true), Err(RecipeError::BadUrl { .. })));
        assert_eq!(bad.validate(false), Ok(()));

        // Missing manifest.json or .onnx.
        let mut bad = base.clone();
        bad.files.retain(|f| f.path != "manifest.json");
        assert_eq!(bad.validate(true), Err(RecipeError::MissingManifest));

        let mut bad = base.clone();
        bad.files.retain(|f| !f.path.ends_with(".onnx"));
        assert_eq!(bad.validate(true), Err(RecipeError::MissingOnnx));

        // Zero or oversized file bytes.
        let mut bad = base.clone();
        bad.files[0].bytes = 0;
        assert!(matches!(bad.validate(true), Err(RecipeError::BadSize { .. })));

        let mut bad = base.clone();
        bad.files[1].bytes = MAX_DIRECT_FILE_BYTES + 1;
        assert!(matches!(bad.validate(true), Err(RecipeError::BadSize { .. })));

        // Non-commercial bundle requires attribution, https licence URL, and LICENSE file.
        let mut nc = base.clone();
        nc.licence.commercial_ok = false;
        assert_eq!(nc.validate(true), Ok(()));
        nc.files.retain(|f| f.path != "LICENSE");
        assert_eq!(nc.validate(true), Err(RecipeError::MissingLicenseFile));
        let mut nc2 = base;
        nc2.licence.commercial_ok = false;
        nc2.attribution.clear();
        assert_eq!(nc2.validate(true), Err(RecipeError::MissingTerms));
    }

    #[test]
    fn publish_script_task_categories_match_rust_enum() {
        let script = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("scripts/publish_hf_model.py");
        let src = std::fs::read_to_string(&script)
            .expect("read scripts/publish_hf_model.py");
        let line = src.lines()
            .find(|l| l.trim_start().starts_with("TASK_CATEGORIES"))
            .expect("TASK_CATEGORIES line in publish_hf_model.py");
        let inner = line.split_once('(')
            .and_then(|(_, rest)| rest.rsplit_once(')'))
            .map(|(inside, _)| inside)
            .expect("parenthesised tuple in TASK_CATEGORIES");
        let parsed: Vec<TaskCategory> = inner.split(',')
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(|tok| serde_json::from_str::<TaskCategory>(tok)
                .unwrap_or_else(|e| panic!("unknown TaskCategory {tok} in publish_hf_model.py: {e}")))
            .collect();
        assert_eq!(parsed, TaskCategory::ALL);
    }
}
