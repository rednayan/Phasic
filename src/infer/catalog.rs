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
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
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
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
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

// ── uv, the converter's toolchain ─────────────────────────────────────────────────────────

/// The oldest `uv` on PATH we accept — the version the converter's lock was written and
/// tested with.  An older uv on PATH is ignored and the pinned release downloaded instead,
/// rather than trusting an untested `--locked --script` behaviour.
pub const UV_MIN: (u32, u32, u32) = (0, 9, 21);

/// The uv release downloaded when none is on PATH.  MIT / Apache-2.0.
pub const UV_PIN: &str = "0.9.21";

/// Pinned uv archives, by Rust target triple.  Windows is absent on purpose: its archive is
/// a zip and that platform's build is unverified, so a Windows user is asked to install uv.
pub const UV_ARCHIVES: &[(&str, &str)] = &[
    ("x86_64-unknown-linux-gnu",  "0a1ab27383c28ef1c041f85cbbc609d8e3752dfb4b238d2ad97b208a52232baf"),
    ("aarch64-unknown-linux-gnu", "416984484783a357170c43f98e7d2d203f1fb595d6b3b95131513c53e50986ef"),
    ("x86_64-apple-darwin",       "26390da48bd55e21ab62451a80ad240ef6df10d4c48ec199cbb34c18b4288983"),
    ("aarch64-apple-darwin",      "473977236ef8ac5937c80de08a3599cb6ed6021d0e015e10f88076767877a153"),
];

/// This build's target triple, as uv names its archives — `None` where no archive is pinned.
pub fn uv_triple() -> Option<&'static str> {
    if cfg!(all(target_os = "linux", target_env = "musl")) {
        return None;
    }
    let t = match (std::env::consts::ARCH, std::env::consts::OS) {
        ("x86_64",  "linux") => "x86_64-unknown-linux-gnu",
        ("aarch64", "linux") => "aarch64-unknown-linux-gnu",
        ("x86_64",  "macos") => "x86_64-apple-darwin",
        ("aarch64", "macos") => "aarch64-apple-darwin",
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
        return Err("in-app SleepFM conversion requires Apple Silicon on macOS (the pinned PyTorch 2.5.1 lockfile has no Intel x86_64 wheel); use Import converted folder…");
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
        (format!("https://github.com/astral-sh/uv/releases/download/{UV_PIN}/uv-{t}.tar.gz"), *h)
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

/// The models Phasic can install.  SleepFM only, for now.
pub fn builtin() -> &'static [InstallRecipe] { &[SLEEPFM] }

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
            assert!(uv_archive(t).unwrap().0.ends_with(&format!("uv-{t}.tar.gz")));
        }
        assert!(uv_archive("x86_64-pc-windows-msvc").is_none());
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
}
