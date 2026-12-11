//! The model installer — downloads a model from its authors, converts it to ONNX *on this
//! machine*, proves the conversion against the original, and installs it for this user.
//!
//! Why it works this way is a licence question, not an engineering one: some models
//! (SleepFM-clinical, CC BY-NC 4.0) may not be redistributed for commercial purposes, so
//! Phasic ships only a recipe (`infer::catalog`) and never the model itself.  See
//! `docs/roadmap/model-installer-plan.md`.
//!
//! One job at a time, off the render thread, in the same shape as the inference run
//! (`infer_view::spawn_run`): a worker thread, shared atomics for progress, a cancel flag,
//! and a repaint request on every change.  Every step is idempotent and the install is
//! atomic — a failure or cancel at any point leaves no half-installed model behind.

use std::io::{BufRead, Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU8, Ordering::Relaxed};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use sha2::{Digest, Sha256};

use crate::infer::catalog::{self, InstallRecipe};

const MAX_SOURCE_TARBALL_BYTES: u64 = 512 * 1024 * 1024;
const MAX_PINNED_FILE_BYTES:    u64 = 512 * 1024 * 1024;
const MAX_UV_ARCHIVE_BYTES:     u64 = 128 * 1024 * 1024;
const MAX_UV_BINARY_BYTES:      u64 = 128 * 1024 * 1024;
const MAX_CATALOG_JSON_BYTES:   u64 = 4 * 1024 * 1024;
const DOWNLOAD_READ_TIMEOUT_SECS:  u64 = 4;
const DOWNLOAD_STALL_TIMEOUT_SECS: u64 = 60;
const DOWNLOAD_MAX_TOTAL_SECS:     u64 = 1800;
const LOG_TAIL_MAX_BYTES:          u64 = 32 * 1024;

// ── progress ──────────────────────────────────────────────────────────────────────────────

/// The stages the user sees, in order.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub(crate) enum Step { Prepare, Tools, Download, Verify, Convert, Install }

impl Step {
    pub(crate) const ALL: [Step; 6] =
        [Step::Prepare, Step::Tools, Step::Download, Step::Verify, Step::Convert, Step::Install];
    pub(crate) const DIRECT: [Step; 4] =
        [Step::Prepare, Step::Download, Step::Verify, Step::Install];

    pub(crate) fn label(self) -> &'static str {
        match self {
            Step::Prepare  => "Preparing",
            Step::Tools    => "Getting conversion tools",
            Step::Download => "Downloading from the authors",
            Step::Verify   => "Verifying files",
            Step::Convert  => "Converting and checking accuracy",
            Step::Install  => "Installing",
        }
    }

    fn from_u8(v: u8) -> Step { Step::ALL.get(v as usize).copied().unwrap_or(Step::Install) }

    /// The share of the whole bar each step owns.  Conversion dominates for local-convert
    /// recipes; download dominates for direct-ONNX bundles.
    fn span_for(self, direct: bool) -> (f32, f32) {
        if direct {
            return match self {
                Step::Prepare  => (0.00, 0.03),
                Step::Tools    => (0.03, 0.03),
                Step::Download => (0.03, 0.88),
                Step::Verify   => (0.88, 0.96),
                Step::Convert  => (0.96, 0.96),
                Step::Install  => (0.96, 1.00),
            };
        }
        match self {
            Step::Prepare  => (0.00, 0.02),
            Step::Tools    => (0.02, 0.08),
            Step::Download => (0.08, 0.25),
            Step::Verify   => (0.25, 0.30),
            Step::Convert  => (0.30, 0.97),
            Step::Install  => (0.97, 1.00),
        }
    }
}

/// Shared between the worker and the UI.
#[derive(Default)]
pub(crate) struct InstallProgress {
    step:       AtomicU8,
    /// Overall fraction 0..=1, as `f32` bits.
    frac:       AtomicU32,
    detail:     Mutex<String>,
    cancel:     AtomicBool,
    direct:     AtomicBool,
    tools_only: AtomicBool,
}

impl InstallProgress {
    pub(crate) fn new_direct() -> Self {
        Self { direct: AtomicBool::new(true), ..Default::default() }
    }

    pub(crate) fn new_tools_only() -> Self {
        Self { tools_only: AtomicBool::new(true), ..Default::default() }
    }

    pub(crate) fn step(&self) -> Step     { Step::from_u8(self.step.load(Relaxed)) }
    pub(crate) fn fraction(&self) -> f32  { f32::from_bits(self.frac.load(Relaxed)) }
    pub(crate) fn detail(&self) -> String { self.detail.lock().map(|d| d.clone()).unwrap_or_default() }
    pub(crate) fn cancel(&self)           { self.cancel.store(true, Relaxed) }
    fn cancelled(&self) -> bool           { self.cancel.load(Relaxed) }

    /// Enter `step`, at `within` (0..=1) of its span, with a one-line detail.
    fn set(&self, step: Step, within: f32, detail: impl Into<String>) {
        let (a, b) = if self.tools_only.load(Relaxed) {
            (0.0, 1.0)
        } else {
            step.span_for(self.direct.load(Relaxed))
        };
        self.step.store(step as u8, Relaxed);
        self.frac.store((a + (b - a) * within.clamp(0.0, 1.0)).to_bits(), Relaxed);
        if let Ok(mut d) = self.detail.lock() { *d = detail.into(); }
    }
}

/// Why an install stopped, in words a user can act on.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) enum InstallError {
    Cancelled,
    Failed { step: Step, message: String },
}

impl std::fmt::Display for InstallError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Cancelled               => write!(f, "Cancelled."),
            Self::Failed { step, message } => write!(f, "{} failed: {message}", step.label()),
        }
    }
}

fn fail(step: Step, message: impl Into<String>) -> InstallError {
    InstallError::Failed { step, message: message.into() }
}

// ── environment ───────────────────────────────────────────────────────────────────────────

/// How the converter script is launched.
pub(crate) enum Runner {
    /// `uv run --locked --script …` with this `uv` binary — the real thing.
    Uv(PathBuf),
    /// A stand-in program, for tests: run as `<program> <script> <repo> <out>`.
    #[cfg(test)]
    Fake(PathBuf),
}

/// Everything the job touches outside the recipe — injectable so the tests run against a
/// local server, a temp dir and a fake converter, with no network and no Python.
pub(crate) struct Env {
    pub models_dir:   PathBuf,
    pub tools_dir:    PathBuf,
    /// Where to fetch the upstream source.  The recipe's own URL in production.
    pub tarball_url:  String,
    /// `None` = find or fetch uv (production).
    pub runner:       Option<Runner>,
    /// When the user accepted the licence (Unix seconds) — set by the consent step, recorded
    /// in the installed manifest.  `None` for a permissive model, or no interactive consent.
    pub consented_at: Option<u64>,
    /// Require HTTPS (including redirects).  Always `true` in production; `false` only for
    /// local TCP test fixtures.
    pub https_only:   bool,
}

impl Env {
    /// The real environment for `recipe`: the per-user dirs and the recipe's own URL.
    pub(crate) fn for_user(recipe: &InstallRecipe, consented_at: Option<u64>) -> Result<Env, InstallError> {
        let (Some(models_dir), Some(tools_dir)) = (crate::paths::user_models_dir(), crate::paths::tools_dir())
        else { return Err(fail(Step::Prepare, "this platform has no per-user data directory")) };
        Ok(Env {
            models_dir, tools_dir,
            tarball_url: recipe.upstream.tarball_url(),
            runner: None,
            consented_at,
            https_only: true,
        })
    }
}

/// Everything a direct-ONNX install needs outside the recipe (no Python, no `uv`).
pub(crate) struct DirectEnv {
    pub models_dir:   PathBuf,
    pub consented_at: Option<u64>,
    pub https_only:   bool,
}

impl DirectEnv {
    pub(crate) fn for_user(consented_at: Option<u64>) -> Result<DirectEnv, InstallError> {
        let Some(models_dir) = crate::paths::user_models_dir()
        else { return Err(fail(Step::Prepare, "this platform has no per-user data directory")) };
        Ok(DirectEnv { models_dir, consented_at, https_only: true })
    }
}

// ── the job ───────────────────────────────────────────────────────────────────────────────

/// A running install, owned by the UI.
pub(crate) struct InstallJob {
    pub id:           String,
    pub display_name: String,
    pub install_kind: catalog::InstallKind,
    pub progress:     Arc<InstallProgress>,
    pub rx:           std::sync::mpsc::Receiver<Result<PathBuf, InstallError>>,
}

/// Start installing a built-in local-convert `recipe` off-thread.
pub(crate) fn spawn(recipe: &'static InstallRecipe, env: Env, ctx: eframe::egui::Context) -> InstallJob {
    let progress = Arc::new(InstallProgress::default());
    let (tx, rx) = std::sync::mpsc::channel();
    let p = progress.clone();
    std::thread::spawn(move || {
        let repaint = || ctx.request_repaint();
        let out = install(recipe, &env, &p, &repaint);
        let _ = tx.send(out);
        ctx.request_repaint();
    });
    InstallJob {
        id: recipe.id.to_string(),
        display_name: recipe.display_name.to_string(),
        install_kind: recipe.install_kind,
        progress,
        rx,
    }
}

/// Start installing a `DirectOnnx` recipe off-thread (no Python or `uv`).
pub(crate) fn spawn_direct(recipe: catalog::DirectRecipe, env: DirectEnv, ctx: eframe::egui::Context) -> InstallJob {
    let progress = Arc::new(InstallProgress::new_direct());
    let (tx, rx) = std::sync::mpsc::channel();
    let id = recipe.id.clone();
    let display_name = recipe.display_name.clone();
    let p = progress.clone();
    std::thread::spawn(move || {
        let repaint = || ctx.request_repaint();
        let out = install_direct(&recipe, &env, &p, &repaint);
        let _ = tx.send(out);
        ctx.request_repaint();
    });
    InstallJob {
        id,
        display_name,
        install_kind: catalog::InstallKind::DirectOnnx,
        progress,
        rx,
    }
}

/// Portable, zero-unsafe estimate of free disk bytes on the filesystem containing `dir`.
fn available_disk_bytes(dir: &Path) -> Option<u64> {
    #[cfg(unix)]
    {
        let target = dir.ancestors().find(|p| p.exists())?;
        let out = std::process::Command::new("df")
            .arg("-Pk")
            .arg(target)
            .stdin(std::process::Stdio::null())
            .stderr(std::process::Stdio::null())
            .output()
            .ok()?;
        if !out.status.success() {
            return None;
        }
        let text = String::from_utf8_lossy(&out.stdout);
        let line = text.lines().nth(1)?;
        let avail_kib: u64 = line.split_whitespace().nth(3)?.parse().ok()?;
        avail_kib.checked_mul(1024)
    }
    #[cfg(not(unix))]
    {
        let _ = dir;
        None
    }
}

/// Install a `DirectOnnx` bundle directly from pinned HTTPS URLs with resumable `.part`
/// downloads, exact byte-size and SHA-256 verification. Never invokes `uv` or Python;
/// atomically swaps on success.
pub(crate) fn install_direct(
    recipe:   &catalog::DirectRecipe,
    env:      &DirectEnv,
    progress: &InstallProgress,
    tick:     &dyn Fn(),
) -> Result<PathBuf, InstallError> {
    let check = || if progress.cancelled() { Err(InstallError::Cancelled) } else { Ok(()) };

    // ── prepare ──
    check()?;
    progress.set(Step::Prepare, 0.0, "validating catalog entry");
    tick();
    recipe.validate(env.https_only)
        .map_err(|e| fail(Step::Prepare, format!("invalid catalog entry: {e}")))?;
    std::fs::create_dir_all(&env.models_dir)
        .map_err(|e| fail(Step::Prepare, format!("cannot create {}: {e}", env.models_dir.display())))?;
    let needed_bytes = recipe.total_bytes().saturating_add(recipe.total_bytes() / 10);
    if let Some(avail) = available_disk_bytes(&env.models_dir) {
        if avail < needed_bytes {
            return Err(fail(
                Step::Prepare,
                format!(
                    "not enough free disk space ({:.1} MB free, need ~{:.1} MB)",
                    avail as f64 / 1e6,
                    needed_bytes as f64 / 1e6,
                ),
            ));
        }
    }
    let resume_dir = env.models_dir.join(format!(".resume-{}", recipe.id));
    std::fs::create_dir_all(&resume_dir)
        .map_err(|e| fail(Step::Prepare, format!("cannot create staging directory: {e}")))?;
    progress.set(Step::Prepare, 1.0, "ready");
    tick();

    // ── download ──
    let total_bytes = recipe.total_bytes().max(1);
    let mut done_bytes: u64 = 0;
    let total_files = recipe.files.len();
    for (idx, file) in recipe.files.iter().enumerate() {
        if let Err(e) = check() {
            let _ = std::fs::remove_dir_all(&resume_dir);
            return Err(e);
        }
        let out = resume_dir.join(&file.path);
        if let Some(parent) = out.parent() {
            std::fs::create_dir_all(parent)
                .map_err(|e| fail(Step::Download, format!("cannot create {}: {e}", parent.display())))?;
        }
        let range_start = done_bytes as f32 / total_bytes as f32;
        let range_end = done_bytes.saturating_add(file.bytes) as f32 / total_bytes as f32;
        let label = format!("{} ({}/{total_files})", file.path, idx + 1);

        // Reuse an already-downloaded file of exact expected length from an earlier interrupted run
        // (still SHA-256 verified in Step::Verify below).
        if std::fs::metadata(&out).is_ok_and(|m| m.is_file() && m.len() == file.bytes) {
            done_bytes = done_bytes.saturating_add(file.bytes);
            progress.set(Step::Download, range_end, format!("{label} · cached"));
            tick();
            continue;
        }

        progress.set(Step::Download, range_start, label.clone());
        tick();

        let mut last_err = None;
        let mut downloaded = false;
        for url in std::iter::once(file.url.as_str()).chain(file.mirrors.iter().map(String::as_str)) {
            match download_ranged(
                url, &out, file.bytes, env.https_only, true,
                Step::Download, (range_start, range_end), &label,
                progress, tick, &check,
            ) {
                Ok(()) => { downloaded = true; break; }
                Err(InstallError::Cancelled) => {
                    let _ = std::fs::remove_dir_all(&resume_dir);
                    return Err(InstallError::Cancelled);
                }
                Err(e) => { last_err = Some(e); }
            }
        }
        if !downloaded {
            // Keep `resume_dir` on transient download failure so Try again… can resume via HTTP Range.
            return Err(last_err.unwrap_or_else(|| fail(Step::Download, format!("no download URL for {}", file.path))));
        }
        done_bytes = done_bytes.saturating_add(file.bytes);
    }

    // From Verify onward, any failure or cancel cleans `resume_dir` so corrupt bytes are never reused.
    let mut staging_guard = DirGuard(Some(resume_dir.clone()));

    // ── verify ──
    check()?;
    progress.set(Step::Verify, 0.0, "verifying SHA-256 checksums");
    tick();
    for (idx, file) in recipe.files.iter().enumerate() {
        check()?;
        let out = resume_dir.join(&file.path);
        let got_len = std::fs::metadata(&out)
            .map_err(|e| fail(Step::Verify, format!("cannot read {}: {e}", file.path)))?
            .len();
        if got_len != file.bytes {
            return Err(fail(
                Step::Verify,
                format!("{} size mismatch (got {got_len} bytes, expected {}). Nothing was installed", file.path, file.bytes),
            ));
        }
        let got_sha = sha256_file_hex(&out)
            .map_err(|e| fail(Step::Verify, format!("cannot hash {}: {e}", file.path)))?;
        if got_sha != file.sha256 {
            return Err(fail(
                Step::Verify,
                format!("{} does not match its pinned SHA-256 hash. Nothing was installed", file.path),
            ));
        }
        progress.set(
            Step::Verify,
            (idx + 1) as f32 / total_files.max(1) as f32,
            format!("verified {}/{total_files} files", idx + 1),
        );
        tick();
    }

    // ── install ──
    check()?;
    progress.set(Step::Install, 0.0, "writing the model");
    tick();
    finish_direct(recipe, &resume_dir, env.consented_at).map_err(|e| fail(Step::Install, e))?;
    let dest = env.models_dir.join(&recipe.id);
    replace_dir(&resume_dir, &dest)
        .map_err(|e| fail(Step::Install, format!("cannot install into {}: {e}", dest.display())))?;
    staging_guard.0 = None;
    progress.set(Step::Install, 1.0, "installed");
    tick();
    Ok(dest.join("manifest.json"))
}

/// The whole install, blocking.  `tick` is called whenever progress moves.
pub(crate) fn install(
    recipe:   &InstallRecipe,
    env:      &Env,
    progress: &InstallProgress,
    tick:     &dyn Fn(),
) -> Result<PathBuf, InstallError> {
    let check = || if progress.cancelled() { Err(InstallError::Cancelled) } else { Ok(()) };

    // ── prepare ──
    progress.set(Step::Prepare, 0.0, "checking the recipe");
    tick();
    recipe.validate().map_err(|e| fail(Step::Prepare, format!("the built-in recipe is invalid: {e}")))?;
    if matches!(env.runner, None | Some(Runner::Uv(_))) {
        catalog::check_convert_platform().map_err(|e| fail(Step::Prepare, e))?;
    }
    let pid = std::process::id();
    let legacy_work = env.tools_dir.join("work").join(recipe.id);
    let _ = std::fs::remove_dir_all(&legacy_work);
    let work = env.tools_dir.join("work").join(format!("{}-{pid}", recipe.id));
    let _ = std::fs::remove_dir_all(&work);              // a previous failed attempt
    for d in [&env.models_dir, &env.tools_dir, &work] {
        std::fs::create_dir_all(d)
            .map_err(|e| fail(Step::Prepare, format!("cannot create {}: {e}", d.display())))?;
    }
    // Whatever happens next, the scratch area goes; only the download cache survives.
    let result = install_in(recipe, env, progress, tick, &work, &check);
    let _ = std::fs::remove_dir_all(&work);
    result
}

/// Remove a staging directory on drop unless explicitly disarmed after a successful swap.
struct DirGuard(Option<PathBuf>);
impl Drop for DirGuard {
    fn drop(&mut self) {
        if let Some(p) = self.0.take() { let _ = std::fs::remove_dir_all(p); }
    }
}

/// Remove a `.part` temp file on drop unless disarmed after a successful rename.
struct FileGuard(Option<PathBuf>);
impl Drop for FileGuard {
    fn drop(&mut self) {
        if let Some(p) = self.0.take() { let _ = std::fs::remove_file(p); }
    }
}

fn append_os(base: &Path, suffix: &str) -> PathBuf {
    let mut s = base.as_os_str().to_os_string();
    s.push(suffix);
    PathBuf::from(s)
}

fn install_in(
    recipe:   &InstallRecipe,
    env:      &Env,
    progress: &InstallProgress,
    tick:     &dyn Fn(),
    work:     &Path,
    check:    &dyn Fn() -> Result<(), InstallError>,
) -> Result<PathBuf, InstallError> {
    // ── tools ──
    check()?;
    progress.set(Step::Tools, 0.0, "looking for uv");
    tick();
    let runner = match &env.runner {
        Some(Runner::Uv(p))   => Runner::Uv(p.clone()),
        #[cfg(test)]
        Some(Runner::Fake(p)) => Runner::Fake(p.clone()),
        None                  => Runner::Uv(find_or_fetch_uv(&env.tools_dir, env.https_only, progress, tick, check)?),
    };

    // ── download ──
    check()?;
    progress.set(Step::Download, 0.0, "contacting GitHub");
    tick();
    let cache = env.tools_dir.join("cache");
    std::fs::create_dir_all(&cache).map_err(|e| fail(Step::Download, e.to_string()))?;
    let tarball = cache.join(format!("{}-{}.tar.gz", recipe.id, recipe.upstream.commit));
    if !tarball.is_file() {
        download(&env.tarball_url, &tarball, MAX_SOURCE_TARBALL_BYTES, env.https_only,
                 Step::Download, progress, tick, check)?;
    }

    // ── verify ──
    check()?;
    progress.set(Step::Verify, 0.0, "unpacking and verifying pinned files");
    tick();
    let src = work.join("src");
    if let Err(e) = extract_and_verify_pinned(recipe, &tarball, &src) {
        // A corrupt or changed download must not be reused on the next attempt.
        let _ = std::fs::remove_file(&tarball);
        return Err(fail(Step::Verify, e));
    }
    progress.set(Step::Verify, 1.0, format!("{} files match their pinned hashes", recipe.files.len()));
    tick();

    // ── convert ──
    check()?;
    // Stage output inside `models_dir` so `replace_dir` stays on the same filesystem (no EXDEV).
    let out = env.models_dir.join(format!(".staging-{}-{}", recipe.id, std::process::id()));
    let _ = std::fs::remove_dir_all(&out);
    let mut out_guard = DirGuard(Some(out.clone()));
    convert(recipe, &runner, env, work, &src, &out, progress, tick, check)?;

    // ── install ──
    check()?;
    progress.set(Step::Install, 0.0, "writing the model");
    tick();
    let manifest = finish(recipe, &src, &out, env.consented_at).map_err(|e| fail(Step::Install, e))?;
    let dest = env.models_dir.join(recipe.id);
    replace_dir(&out, &dest).map_err(|e| fail(Step::Install, format!("cannot install into {}: {e}", dest.display())))?;
    out_guard.0 = None;
    progress.set(Step::Install, 1.0, "installed");
    tick();
    Ok(dest.join(manifest.file_name().unwrap_or_default()))
}

// ── download ──────────────────────────────────────────────────────────────────────────────

fn agent(https_only: bool) -> ureq::Agent {
    ureq::AgentBuilder::new()
        .timeout_connect(Duration::from_secs(20))
        .timeout_read(Duration::from_secs(DOWNLOAD_READ_TIMEOUT_SECS))
        .redirects(5)
        .https_only(https_only)
        .try_proxy_from_env(true)
        .user_agent(concat!("phasic-model-installer/", env!("CARGO_PKG_VERSION")))
        .build()
}

/// Stream `url` to `dest` (via a `.part` file renamed on completion, so an interrupted
/// download is never mistaken for a finished one).
#[allow(clippy::too_many_arguments)]
fn download(
    url:        &str,
    dest:       &Path,
    max_bytes:  u64,
    https_only: bool,
    step:       Step,
    progress:   &InstallProgress,
    tick:       &dyn Fn(),
    check:      &dyn Fn() -> Result<(), InstallError>,
) -> Result<(), InstallError> {
    download_ranged(url, dest, max_bytes, https_only, false, step, (0.0, 1.0), "", progress, tick, check)
}

#[allow(clippy::too_many_arguments)]
fn download_ranged(
    url:        &str,
    dest:       &Path,
    max_bytes:  u64,
    https_only: bool,
    resume:     bool,
    step:       Step,
    range:      (f32, f32),
    label:      &str,
    progress:   &InstallProgress,
    tick:       &dyn Fn(),
    check:      &dyn Fn() -> Result<(), InstallError>,
) -> Result<(), InstallError> {
    if https_only && !url.starts_with("https://") {
        return Err(fail(step, format!("refusing non-HTTPS download URL: {url}")));
    }
    let part = if resume {
        append_os(dest, ".part")
    } else {
        append_os(dest, &format!(".part-{}", std::process::id()))
    };

    let mut existing: u64 = if resume {
        std::fs::metadata(&part)
            .ok()
            .filter(|m| m.is_file() && m.len() > 0 && m.len() < max_bytes)
            .map(|m| m.len())
            .unwrap_or(0)
    } else {
        0
    };

    let ag = agent(https_only);
    let resp = loop {
        let mut req = ag.get(url);
        if existing > 0 {
            req = req.set("Range", &format!("bytes={existing}-"));
        }
        match req.call() {
            Ok(r) => break r,
            Err(ureq::Error::Status(416, _)) if existing > 0 => {
                let _ = std::fs::remove_file(&part);
                existing = 0;
                continue;
            }
            Err(e) => {
                return Err(fail(step, match e {
                    ureq::Error::Status(code, _) => format!("the server answered {code} for {url}"),
                    ureq::Error::Transport(t)    => format!("could not reach the server ({t}). Check the internet connection"),
                }));
            }
        }
    };

    let resumed_ok = existing > 0
        && resp.status() == 206
        && resp
            .header("Content-Range")
            .is_some_and(|cr| cr.starts_with(&format!("bytes {existing}-")));

    let base_offset = if resumed_ok { existing } else { 0 };
    let content_len: Option<u64> = resp.header("Content-Length").and_then(|v| v.parse().ok());
    let total: Option<u64> = content_len.map(|c| base_offset.saturating_add(c));
    if let Some(t) = total {
        if t > max_bytes {
            let _ = std::fs::remove_file(&part);
            return Err(fail(step, format!("download exceeds size limit ({t} > {max_bytes} bytes)")));
        }
    }

    let mut part_guard = if resume { FileGuard(None) } else { FileGuard(Some(part.clone())) };
    let mut file = if resumed_ok {
        std::fs::OpenOptions::new()
            .append(true)
            .open(&part)
            .map_err(|e| fail(step, e.to_string()))?
    } else {
        std::fs::File::create(&part).map_err(|e| fail(step, e.to_string()))?
    };

    let mut reader = resp.into_reader();
    let mut buf = vec![0u8; 1 << 16];
    let mut got: u64 = base_offset;
    let mut session_got: u64 = 0;
    let started = Instant::now();
    let mut last_data = Instant::now();
    let mut last_tick = Instant::now();
    loop {
        if let Err(e) = check() {
            let _ = std::fs::remove_file(&part);
            return Err(e);
        }
        if started.elapsed() > Duration::from_secs(DOWNLOAD_MAX_TOTAL_SECS) {
            return Err(fail(step, "the download exceeded the maximum allowed duration"));
        }
        let n = match reader.read(&mut buf) {
            Ok(n) => n,
            Err(e) if matches!(e.kind(), std::io::ErrorKind::WouldBlock | std::io::ErrorKind::TimedOut) => {
                if last_data.elapsed() > Duration::from_secs(DOWNLOAD_STALL_TIMEOUT_SECS) {
                    return Err(fail(step, "the download stalled (timed out waiting for data)"));
                }
                continue;
            }
            Err(e) => return Err(fail(step, format!("the download was interrupted ({e})"))),
        };
        if n == 0 { break; }
        last_data = Instant::now();
        got = got.saturating_add(n as u64);
        session_got = session_got.saturating_add(n as u64);
        if got > max_bytes {
            let _ = std::fs::remove_file(&part);
            return Err(fail(step, format!("download exceeded size limit ({max_bytes} bytes)")));
        }
        file.write_all(&buf[..n]).map_err(|e| fail(step, format!("cannot write the download ({e})")))?;
        if last_tick.elapsed().as_millis() > 100 {
            let mb = got as f64 / 1e6;
            let (local_frac, mut size_text) = match total {
                Some(t) if t > 0 => (got as f32 / t as f32, format!("{mb:.1} / {:.1} MB", t as f64 / 1e6)),
                _                => (0.5, format!("{mb:.1} MB")),
            };
            let elapsed_s = started.elapsed().as_secs_f64();
            if elapsed_s >= 0.5 {
                let rate = session_got as f64 / elapsed_s;
                if rate > 50_000.0 {
                    size_text.push_str(&format!(" · {:.1} MB/s", rate / 1e6));
                    if let Some(t) = total.filter(|&t| t > got) {
                        let eta = ((t - got) as f64 / rate).round() as u64;
                        if eta >= 60 {
                            size_text.push_str(&format!(" · ~{}m {}s left", eta / 60, eta % 60));
                        } else {
                            size_text.push_str(&format!(" · ~{eta}s left"));
                        }
                    }
                }
            }
            let within = range.0 + (range.1 - range.0) * local_frac.clamp(0.0, 1.0);
            let text = if label.is_empty() { size_text } else { format!("{label} · {size_text}") };
            progress.set(step, within, text);
            tick();
            last_tick = Instant::now();
        }
    }
    file.flush().map_err(|e| fail(step, e.to_string()))?;
    drop(file);
    #[cfg(windows)]
    let _ = std::fs::remove_file(dest);
    std::fs::rename(&part, dest).map_err(|e| fail(step, e.to_string()))?;
    part_guard.0 = None;
    Ok(())
}

// ── extract + verify ──────────────────────────────────────────────────────────────────────

/// Unpack **only** the recipe's pinned regular files from the GitHub archive into `dest`,
/// streaming each entry directly to disk while hashing it in one pass (no unbounded RAM
/// buffering).  Every pinned file must be present and byte-identical to its pinned sha256.
fn extract_and_verify_pinned(recipe: &InstallRecipe, tarball: &Path, dest: &Path) -> Result<(), String> {
    let f = std::fs::File::open(tarball).map_err(|e| e.to_string())?;
    let mut ar = tar::Archive::new(flate2::read::GzDecoder::new(f));
    let prefix = recipe.upstream.root_prefix();
    let entries = ar.entries().map_err(|e| format!("the download is not a valid archive ({e})"))?;
    let mut verified = std::collections::HashSet::<String>::new();
    let mut buf = vec![0u8; 1 << 16];
    for entry in entries {
        let entry = entry.map_err(|e| format!("the download is damaged ({e})"))?;
        if !entry.header().entry_type().is_file() { continue; }
        let path = entry.path().map_err(|e| e.to_string())?.to_string_lossy().replace('\\', "/");
        let Some(rel) = path.strip_prefix(&prefix) else { continue };
        let Some(expected_sha) = recipe.expected(rel) else { continue };
        // `rel` equals a pinned path, which `validate` proved is a safe relative path.
        let out = dest.join(rel);
        if let Some(parent) = out.parent() { std::fs::create_dir_all(parent).map_err(|e| e.to_string())?; }
        let mut out_file = std::fs::File::create(&out).map_err(|e| e.to_string())?;
        let mut hasher = Sha256::new();
        let mut written: u64 = 0;
        let mut limited = entry.take(MAX_PINNED_FILE_BYTES + 1);
        loop {
            let n = limited.read(&mut buf).map_err(|e| e.to_string())?;
            if n == 0 { break; }
            written = written.saturating_add(n as u64);
            if written > MAX_PINNED_FILE_BYTES {
                drop(out_file);
                let _ = std::fs::remove_file(&out);
                return Err(format!("{rel} exceeds the maximum allowed extracted file size"));
            }
            out_file.write_all(&buf[..n]).map_err(|e| e.to_string())?;
            hasher.update(&buf[..n]);
        }
        out_file.flush().map_err(|e| e.to_string())?;
        drop(out_file);
        let got: String = hasher.finalize().iter().map(|b| format!("{b:02x}")).collect();
        if got != expected_sha {
            let _ = std::fs::remove_file(&out);
            return Err(format!("{rel} does not match its pinned hash — the download is damaged, \
                                or the authors' files changed. Nothing was installed"));
        }
        verified.insert(rel.to_string());
    }
    for f in recipe.files {
        if !verified.contains(f.path) {
            return Err(format!("{} is missing from the download", f.path));
        }
    }
    Ok(())
}

/// Stream-hash a file on disk without loading it into RAM.
fn sha256_file_hex(path: &Path) -> std::io::Result<String> {
    let mut f = std::fs::File::open(path)?;
    let mut hasher = Sha256::new();
    let mut buf = vec![0u8; 1 << 16];
    loop {
        let n = f.read(&mut buf)?;
        if n == 0 { break; }
        hasher.update(&buf[..n]);
    }
    Ok(hasher.finalize().iter().map(|b| format!("{b:02x}")).collect())
}

// ── uv ────────────────────────────────────────────────────────────────────────────────────

/// Ensure a hash-verified `uv` binary is available (in `<user_dir>/tools/uv/` or on `PATH`),
/// downloading it if needed. Returns `(path, "uv X.Y.Z")`.
pub(crate) fn install_uv(
    progress: &InstallProgress,
    tick:     &dyn Fn(),
) -> Result<(PathBuf, String), InstallError> {
    let tools = crate::paths::tools_dir()
        .ok_or_else(|| fail(Step::Tools, "could not locate Phasic tools directory"))?;
    let check = || if progress.cancelled() { Err(InstallError::Cancelled) } else { Ok(()) };
    let uv_path = find_or_fetch_uv(&tools, true, progress, tick, &check)?;
    let ver = uv_version(&uv_path)
        .map(|(a, b, c)| format!("uv {a}.{b}.{c}"))
        .unwrap_or_else(|| format!("uv {}", catalog::UV_PIN));
    Ok((uv_path, ver))
}

/// Pure-Rust ZIP single-file extractor (Stored method 0 and Deflate method 8) with
/// CRC-32 verification, path-traversal rejection, and zip-bomb size cap.
fn extract_uv_zip_entry(
    archive:           &Path,
    expected_filename: &str,
    dest:              &Path,
    max_bytes:         u64,
) -> Result<(), String> {
    let mut f = std::fs::File::open(archive)
        .map_err(|e| format!("cannot open zip archive: {e}"))?;
    let file_len = f.metadata().map_err(|e| e.to_string())?.len();
    if file_len < 22 {
        return Err("zip archive is too small".into());
    }

    let tail_len = file_len.min(65_557) as usize;
    f.seek(SeekFrom::Start(file_len - tail_len as u64)).map_err(|e| e.to_string())?;
    let mut tail = vec![0u8; tail_len];
    f.read_exact(&mut tail).map_err(|e| e.to_string())?;

    let eocd_rel = (0..=tail_len.saturating_sub(22))
        .rev()
        .find(|&i| &tail[i..i + 4] == b"PK\x05\x06")
        .ok_or_else(|| "invalid zip: End of Central Directory not found".to_string())?;

    let cd_entries = u16::from_le_bytes([tail[eocd_rel + 10], tail[eocd_rel + 11]]) as usize;
    let cd_size = u32::from_le_bytes([
        tail[eocd_rel + 12], tail[eocd_rel + 13], tail[eocd_rel + 14], tail[eocd_rel + 15],
    ]) as usize;
    let cd_offset = u32::from_le_bytes([
        tail[eocd_rel + 16], tail[eocd_rel + 17], tail[eocd_rel + 18], tail[eocd_rel + 19],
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
        let safe = !raw_name.is_empty()
            && !raw_name.starts_with('/')
            && !raw_name.starts_with('\\')
            && !raw_name.contains('\\')
            && rel_path.components().all(|c| matches!(c, std::path::Component::Normal(_)));
        if !safe {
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
            return Err("extracted uv binary exceeds size limit".into());
        }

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
            8 => Box::new(flate2::read::DeflateDecoder::new(limited)),
            m => return Err(format!("unsupported zip compression method {m}")),
        };

        if let Some(parent) = dest.parent() {
            std::fs::create_dir_all(parent).map_err(|e| e.to_string())?;
        }
        let mut out = std::fs::File::create(dest).map_err(|e| e.to_string())?;
        let mut crc = flate2::Crc::new();
        let mut written = 0u64;
        let mut buf = vec![0u8; 1 << 16];
        loop {
            let n = decoder.read(&mut buf).map_err(|e| format!("failed decompressing zip entry: {e}"))?;
            if n == 0 { break; }
            written = written.saturating_add(n as u64);
            if written > max_bytes {
                return Err("extracted uv binary exceeds size limit".into());
            }
            crc.update(&buf[..n]);
            out.write_all(&buf[..n]).map_err(|e| e.to_string())?;
        }
        out.flush().map_err(|e| e.to_string())?;
        if written != uncomp_size {
            return Err(format!("zip entry size mismatch: expected {uncomp_size}, got {written}"));
        }
        if crc.sum() != expected_crc {
            return Err("zip entry CRC-32 mismatch".into());
        }
        return Ok(());
    }
    Err(format!("the uv download did not contain {expected_filename}"))
}

/// A uv we can use: a previously fetched (hash-verified) copy first, then one on PATH
/// (new enough), or the pinned release downloaded now and verified against its hash.
fn find_or_fetch_uv(
    tools:      &Path,
    https_only: bool,
    progress:   &InstallProgress,
    tick:       &dyn Fn(),
    check:      &dyn Fn() -> Result<(), InstallError>,
) -> Result<PathBuf, InstallError> {
    let exe = if cfg!(windows) { "uv.exe" } else { "uv" };
    let cached = tools.join("uv").join(exe);
    for candidate in [cached.clone(), PathBuf::from(exe)] {
        if let Some(v) = uv_version(&candidate) {
            if v >= catalog::UV_MIN {
                progress.set(Step::Tools, 1.0, format!("using uv {}.{}.{}", v.0, v.1, v.2));
                tick();
                return Ok(candidate);
            }
        }
    }
    let Some((url, sha)) = catalog::uv_triple().and_then(catalog::uv_archive) else {
        return Err(fail(Step::Tools, "uv is not available for this platform. \
                                      Install it from https://docs.astral.sh/uv/ and try again"));
    };
    std::fs::create_dir_all(tools).map_err(|e| fail(Step::Tools, e.to_string()))?;
    progress.set(Step::Tools, 0.1, format!("downloading uv {}", catalog::UV_PIN));
    tick();
    let is_zip = url.ends_with(".zip");
    let ext = if is_zip { "zip" } else { "tar.gz" };
    let archive = tools.join(format!("uv-{}-{}.{ext}", catalog::UV_PIN, std::process::id()));
    let _archive_guard = FileGuard(Some(archive.clone()));
    download(&url, &archive, MAX_UV_ARCHIVE_BYTES, https_only, Step::Tools, progress, tick, check)?;
    let got_sha = sha256_file_hex(&archive).map_err(|e| fail(Step::Tools, e.to_string()))?;
    if got_sha != sha {
        return Err(fail(Step::Tools, "the uv download does not match its pinned hash"));
    }
    if is_zip {
        std::fs::create_dir_all(cached.parent().unwrap_or(tools)).map_err(|e| fail(Step::Tools, e.to_string()))?;
        let tmp = append_os(&cached, &format!(".tmp-{}", std::process::id()));
        let mut tmp_guard = FileGuard(Some(tmp.clone()));
        extract_uv_zip_entry(&archive, exe, &tmp, MAX_UV_BINARY_BYTES)
            .map_err(|e| fail(Step::Tools, e))?;
        #[cfg(windows)]
        let _ = std::fs::remove_file(&cached);
        std::fs::rename(&tmp, &cached).map_err(|e| fail(Step::Tools, e.to_string()))?;
        tmp_guard.0 = None;
    } else {
        let f = std::fs::File::open(&archive).map_err(|e| fail(Step::Tools, e.to_string()))?;
        let mut ar = tar::Archive::new(flate2::read::GzDecoder::new(f));
        let mut found = false;
        let mut buf = vec![0u8; 1 << 16];
        for entry in ar.entries().map_err(|e| fail(Step::Tools, e.to_string()))? {
            let entry = entry.map_err(|e| fail(Step::Tools, e.to_string()))?;
            if !entry.header().entry_type().is_file() { continue; }
            let is_uv = entry.path().ok().and_then(|p| p.file_name().map(|n| n == exe)).unwrap_or(false);
            if !is_uv { continue; }
            std::fs::create_dir_all(cached.parent().unwrap_or(tools)).map_err(|e| fail(Step::Tools, e.to_string()))?;
            let tmp = append_os(&cached, &format!(".tmp-{}", std::process::id()));
            let mut tmp_guard = FileGuard(Some(tmp.clone()));
            let mut out_file = std::fs::File::create(&tmp).map_err(|e| fail(Step::Tools, e.to_string()))?;
            let mut written: u64 = 0;
            let mut limited = entry.take(MAX_UV_BINARY_BYTES + 1);
            loop {
                let n = limited.read(&mut buf).map_err(|e| fail(Step::Tools, e.to_string()))?;
                if n == 0 { break; }
                written = written.saturating_add(n as u64);
                if written > MAX_UV_BINARY_BYTES {
                    return Err(fail(Step::Tools, "extracted uv binary exceeds size limit"));
                }
                out_file.write_all(&buf[..n]).map_err(|e| fail(Step::Tools, e.to_string()))?;
            }
            out_file.flush().map_err(|e| fail(Step::Tools, e.to_string()))?;
            drop(out_file);
            #[cfg(unix)]
            {
                use std::os::unix::fs::PermissionsExt;
                std::fs::set_permissions(&tmp, std::fs::Permissions::from_mode(0o755))
                    .map_err(|e| fail(Step::Tools, e.to_string()))?;
            }
            #[cfg(windows)]
            let _ = std::fs::remove_file(&cached);
            std::fs::rename(&tmp, &cached).map_err(|e| fail(Step::Tools, e.to_string()))?;
            tmp_guard.0 = None;
            found = true;
            break;
        }
        if !found { return Err(fail(Step::Tools, "the uv download did not contain uv")); }
    }
    progress.set(Step::Tools, 1.0, format!("uv {} ready", catalog::UV_PIN));
    tick();
    Ok(cached)
}

fn uv_version(uv: &Path) -> Option<(u32, u32, u32)> {
    let mut cmd = std::process::Command::new(uv);
    crate::script::env::hide_console_window(&mut cmd);
    let mut child = cmd
        .arg("--version")
        .stdout(std::process::Stdio::piped())
        .stderr(std::process::Stdio::null())
        .stdin(std::process::Stdio::null())
        .spawn().ok()?;
    let deadline = Instant::now() + Duration::from_secs(5);
    loop {
        match child.try_wait() {
            Ok(Some(st)) => {
                if !st.success() { return None; }
                let mut out = String::new();
                if let Some(mut s) = child.stdout.take() { let _ = s.read_to_string(&mut out); }
                return catalog::parse_uv_version(&out);
            }
            Ok(None) if Instant::now() < deadline => std::thread::sleep(Duration::from_millis(20)),
            _ => {
                let _ = child.kill();
                let _ = child.wait();
                return None;
            }
        }
    }
}

// ── convert ───────────────────────────────────────────────────────────────────────────────

/// The converter's exit codes (see `EXIT_*` in the script), in plain words.
fn exit_message(code: Option<i32>) -> String {
    match code {
        Some(2) => "the authors' model code could not be loaded".into(),
        Some(3) => "the converted model did not reproduce the original exactly, so it was not installed".into(),
        Some(4) => "a file could not be read or written (is the disk full?)".into(),
        Some(c) => format!("the converter stopped with code {c}"),
        None    => "the converter was stopped".into(),
    }
}

#[allow(clippy::too_many_arguments)]
fn convert(
    recipe:   &InstallRecipe,
    runner:   &Runner,
    env:      &Env,
    work:     &Path,
    src:      &Path,
    out:      &Path,
    progress: &InstallProgress,
    tick:     &dyn Fn(),
    check:    &dyn Fn() -> Result<(), InstallError>,
) -> Result<(), InstallError> {
    let script = work.join("convert.py");
    std::fs::write(&script, recipe.converter.script)
        .and_then(|()| std::fs::write(work.join("convert.py.lock"), recipe.converter.lock))
        .map_err(|e| fail(Step::Convert, e.to_string()))?;
    let log_path = work.join("convert.log");
    let log = std::fs::File::create(&log_path).map_err(|e| fail(Step::Convert, e.to_string()))?;

    let tmp_dir = work.join("tmp");
    std::fs::create_dir_all(&tmp_dir).map_err(|e| fail(Step::Convert, e.to_string()))?;

    let mut cmd = match runner {
        Runner::Uv(uv) => {
            let mut c = std::process::Command::new(uv);
            // Scrub inherited Python / uv variables so the user's environment cannot hijack
            // imports, TLS checks, or package/interpreter mirrors.
            for (k, _) in std::env::vars_os() {
                let s = k.to_string_lossy();
                if s.starts_with("PYTHON") || s.starts_with("UV_") || s == "VIRTUAL_ENV" {
                    c.env_remove(&k);
                }
            }
            c.args(["run", "--no-config", "--locked", "--script"]).arg(&script)
             .arg("--repo").arg(src).arg("--out").arg(out).arg("--json-progress")
             // Keep everything the conversion downloads in the tools dir, so "free conversion
             // tools" really frees it, and never touch the user's own Python setup.
             .env("UV_CACHE_DIR", env.tools_dir.join("uv-cache"))
             .env("UV_PYTHON_INSTALL_DIR", env.tools_dir.join("python"))
             .env("HF_HOME", env.tools_dir.join("hf-cache"))
             .env("UV_PYTHON_PREFERENCE", "only-managed")
             .env("UV_NO_PROGRESS", "1")
             .env("PYTHONUTF8", "1")
             .env("PYTHONIOENCODING", "utf-8");
            c
        }
        #[cfg(test)]
        Runner::Fake(p) => {
            let mut c = std::process::Command::new(p);
            c.arg(&script).arg(src).arg(out);
            c
        }
    };
    cmd.env("TMPDIR", &tmp_dir).env("TEMP", &tmp_dir).env("TMP", &tmp_dir);
    cmd.stdout(std::process::Stdio::piped()).stderr(log).stdin(std::process::Stdio::null());
    crate::script::env::hide_console_window(&mut cmd);
    // Its own process group, so a cancel reaches the Python process uv starts, not only uv.
    #[cfg(unix)]
    {
        use std::os::unix::process::CommandExt;
        cmd.process_group(0);
    }

    progress.set(Step::Convert, 0.0, "starting the converter (the first run downloads Python and PyTorch)");
    tick();
    let mut child = cmd.spawn().map_err(|e| fail(Step::Convert, format!("could not start the converter ({e})")))?;

    // Read progress on its own thread so the loop below can notice a cancel while the child
    // is silent (package downloads print nothing for a long time).
    let stdout = child.stdout.take();
    let (tx, rx) = std::sync::mpsc::channel::<String>();
    let reader = std::thread::spawn(move || {
        if let Some(s) = stdout {
            for line in std::io::BufReader::new(s).lines().map_while(Result::ok) {
                if tx.send(line).is_err() { break; }
            }
        }
    });

    let status = loop {
        if progress.cancelled() {
            kill_tree(&mut child);
            // The reader is not joined: a grandchild that outlived the kill could still hold
            // the pipe open, and a cancel must return now.  It ends when the pipe closes.
            drop(reader);
            return Err(InstallError::Cancelled);
        }
        while let Ok(line) = rx.try_recv() {
            if let Some((frac, msg)) = parse_progress(&line) {
                progress.set(Step::Convert, frac, msg);
                tick();
            }
        }
        match child.try_wait() {
            Ok(Some(st)) => break st,
            Ok(None)     => std::thread::sleep(Duration::from_millis(150)),
            Err(e)       => {
                kill_tree(&mut child);
                drop(reader);
                return Err(fail(Step::Convert, e.to_string()));
            }
        }
    };
    let _ = reader.join();
    while let Ok(line) = rx.try_recv() {
        if let Some((frac, msg)) = parse_progress(&line) { progress.set(Step::Convert, frac, msg); }
    }
    check()?;
    if !status.success() {
        let tail = read_log_tail(&log_path, LOG_TAIL_MAX_BYTES);
        let tail: Vec<&str> = tail.lines().rev().filter(|l| !l.trim().is_empty()).take(3).collect();
        let mut msg = exit_message(status.code());
        if !tail.is_empty() {
            msg.push_str(&format!(" — {}", tail.into_iter().rev().collect::<Vec<_>>().join(" / ")));
        }
        return Err(fail(Step::Convert, msg));
    }
    if !out.join("manifest.json").is_file() {
        return Err(fail(Step::Convert, "the converter finished but wrote no manifest"));
    }
    Ok(())
}

fn read_log_tail(path: &Path, max_bytes: u64) -> String {
    let Ok(mut f) = std::fs::File::open(path) else { return String::new() };
    if let Ok(len) = f.metadata().map(|m| m.len()) {
        if len > max_bytes { let _ = f.seek(SeekFrom::End(-(max_bytes as i64))); }
    }
    let mut buf = Vec::new();
    let _ = f.take(max_bytes).read_to_end(&mut buf);
    String::from_utf8_lossy(&buf).into_owned()
}

/// Stop the converter and everything it started.  On Unix it leads its own process group
/// (see `convert`), so signalling the group reaches uv's Python child too.
fn kill_tree(child: &mut std::process::Child) {
    crate::script::runner::kill_process_tree(child);
}

/// One JSON-lines progress record from the converter → (fraction, message).
fn parse_progress(line: &str) -> Option<(f32, String)> {
    let v: serde_json::Value = serde_json::from_str(line).ok()?;
    let frac = v.get("frac")?.as_f64()? as f32;
    let msg  = v.get("msg").and_then(|m| m.as_str()).unwrap_or("").to_string();
    Some((frac, msg))
}

// ── install ───────────────────────────────────────────────────────────────────────────────

pub(crate) fn now_unix() -> u64 {
    std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map(|d| d.as_secs()).unwrap_or(0)
}

fn validate_manifest_graph_paths(m: &crate::infer::ModelManifest) -> Result<(), String> {
    use crate::infer::manifest::{ModelBackend, StageKind};
    if let ModelBackend::Python { script, .. } = &m.backend {
        if !catalog::is_safe_relative(script) {
            return Err(format!("unsafe Python script path in manifest: {script:?}"));
        }
        return Ok(());
    }
    for stage in m.stages() {
        let check = |file: &str| {
            if !file.is_empty() && !catalog::is_safe_relative(file) {
                return Err(format!("unsafe graph path in manifest: {file:?}"));
            }
            Ok(())
        };
        match &stage.kind {
            StageKind::Windows { graph } | StageKind::Sequence { graph } => check(&graph.file)?,
            StageKind::PerGroup { graph, single_channel } => {
                check(&graph.file)?;
                if let Some(sc) = single_channel { check(&sc.file)?; }
            }
        }
    }
    Ok(())
}

fn validate_manifest_graphs_present(m: &crate::infer::ModelManifest, dir: &Path) -> Result<(), String> {
    use crate::infer::manifest::StageKind;
    for stage in m.stages() {
        let check = |file: &str| {
            if !file.is_empty() && !dir.join(file).is_file() {
                return Err(format!("manifest references missing ONNX graph: {file}"));
            }
            Ok(())
        };
        match &stage.kind {
            StageKind::Windows { graph } | StageKind::Sequence { graph } => check(&graph.file)?,
            StageKind::PerGroup { graph, single_channel } => {
                check(&graph.file)?;
                if let Some(sc) = single_channel { check(&sc.file)?; }
            }
        }
    }
    Ok(())
}

/// Stamp provenance into a `DirectOnnx` bundle's `manifest.json` and verify that it parses as
/// a valid `ModelManifest` whose referenced ONNX graphs all exist in `staging`.
fn finish_direct(recipe: &catalog::DirectRecipe, staging: &Path, consented_at: Option<u64>) -> Result<PathBuf, String> {
    let path = staging.join("manifest.json");
    let text = std::fs::read_to_string(&path).map_err(|e| e.to_string())?;
    let mut v: serde_json::Value = serde_json::from_str(&text)
        .map_err(|e| format!("the downloaded manifest is unreadable ({e})"))?;
    let obj = v.as_object_mut().ok_or("the manifest is not a JSON object")?;
    if !recipe.source_url.is_empty() {
        obj.insert("_source".into(), recipe.source_url.clone().into());
    }
    obj.insert("_license".into(), recipe.licence.name.clone().into());
    if !recipe.attribution.is_empty() {
        obj.insert("_attribution".into(), recipe.attribution.clone().into());
    }
    let files_sha256: serde_json::Map<String, serde_json::Value> = recipe.files.iter()
        .map(|f| (f.path.clone(), serde_json::Value::String(f.sha256.clone())))
        .collect();
    obj.insert("_installed_by".into(), serde_json::json!({
        "phasic":              env!("CARGO_PKG_VERSION"),
        "recipe":              recipe.id,
        "install_kind":        "direct_onnx",
        "version":             recipe.version,
        "files_sha256":        files_sha256,
        "installed_unix_time": now_unix(),
        "consent_unix_time":   consented_at,
    }));
    let text = serde_json::to_string_pretty(&v).map_err(|e| e.to_string())? + "\n";
    let parsed = serde_json::from_str::<crate::infer::ModelManifest>(&text)
        .map_err(|e| format!("the downloaded manifest is not a valid model ({e})"))?;
    if parsed.is_python() {
        return Err("remote direct catalogs may not install executable Python model backends".into());
    }
    validate_manifest_graph_paths(&parsed)?;
    validate_manifest_graphs_present(&parsed, staging)?;
    std::fs::write(&path, text).map_err(|e| e.to_string())?;
    Ok(path)
}

/// Stamp provenance into the converted manifest, check it parses as a model, and put the
/// authors' licence beside it so the terms travel with the model.
fn finish(recipe: &InstallRecipe, src: &Path, out: &Path, consented_at: Option<u64>) -> Result<PathBuf, String> {
    let path = out.join("manifest.json");
    let text = std::fs::read_to_string(&path).map_err(|e| e.to_string())?;
    let mut v: serde_json::Value = serde_json::from_str(&text)
        .map_err(|e| format!("the converter wrote an unreadable manifest ({e})"))?;
    let obj = v.as_object_mut().ok_or("the manifest is not a JSON object")?;
    obj.insert("_source".into(), recipe.upstream.page_url().into());
    obj.insert("_source_commit".into(), recipe.upstream.commit.into());
    obj.insert("_license".into(), recipe.licence.name.into());
    obj.insert("_attribution".into(), recipe.attribution.into());
    obj.insert("_installed_by".into(), serde_json::json!({
        "phasic":            env!("CARGO_PKG_VERSION"),
        "recipe":            recipe.id,
        "converter_sha256":  recipe.converter.sha256(),
        "installed_unix_time": now_unix(),
        // When the licence was accepted in the consent step; null if there was none.
        "consent_unix_time": consented_at,
    }));
    let text = serde_json::to_string_pretty(&v).map_err(|e| e.to_string())? + "\n";
    let parsed = serde_json::from_str::<crate::infer::ModelManifest>(&text)
        .map_err(|e| format!("the converted manifest is not a valid model ({e})"))?;
    validate_manifest_graph_paths(&parsed)?;
    std::fs::write(&path, text).map_err(|e| e.to_string())?;
    match std::fs::read(src.join("LICENSE")) {
        Ok(lic) => std::fs::write(out.join("LICENSE"), lic).map_err(|e| e.to_string())?,
        Err(e) if !recipe.licence.commercial_ok => {
            return Err(format!("could not copy upstream LICENSE ({e})"));
        }
        Err(_) => {}
    }
    Ok(path)
}

fn is_cross_device(err: &std::io::Error) -> bool {
    #[cfg(unix)]
    { err.raw_os_error() == Some(18) }
    #[cfg(windows)]
    { err.raw_os_error() == Some(17) }
    #[cfg(not(any(unix, windows)))]
    { let _ = err; false }
}

/// Move `from` into place as `to`, replacing any previous install only once the new one is
/// fully in position.  Appends `.old` to the path string (never `with_extension`, which
/// breaks names containing dots or `.old`) and falls back to a sibling copy on `EXDEV`.
fn replace_dir(from: &Path, to: &Path) -> std::io::Result<()> {
    let old = append_os(to, ".old");
    if std::fs::symlink_metadata(&old).is_ok() { let _ = std::fs::remove_dir_all(&old); }
    let had = std::fs::symlink_metadata(to).is_ok();
    if had { std::fs::rename(to, &old)?; }
    let moved = match std::fs::rename(from, to) {
        Ok(()) => Ok(()),
        Err(e) if is_cross_device(&e) => {
            let sib = append_os(to, &format!(".xfer-{}", std::process::id()));
            let _ = std::fs::remove_dir_all(&sib);
            let mut sib_guard = DirGuard(Some(sib.clone()));
            let res = copy_dir(from, &sib).and_then(|()| std::fs::rename(&sib, to));
            if res.is_ok() {
                sib_guard.0 = None;
                let _ = std::fs::remove_dir_all(from);
            }
            res
        }
        Err(e) => Err(e),
    };
    if let Err(e) = moved {
        if had { let _ = std::fs::rename(&old, to); }
        return Err(e);
    }
    if std::fs::symlink_metadata(&old).is_ok() { let _ = std::fs::remove_dir_all(&old); }
    Ok(())
}

// ── management ────────────────────────────────────────────────────────────────────────────

/// Path to `<user_models_dir>/<id>/manifest.json` when installed for this user.
pub(crate) fn installed_manifest_path(id: &str) -> Option<PathBuf> {
    let p = crate::paths::user_models_dir()?.join(id).join("manifest.json");
    p.is_file().then_some(p)
}

/// Delete an installed model.  Only ever under the user model dir, and only a known recipe id.
pub(crate) fn remove(id: &str) -> std::io::Result<()> {
    if !catalog::is_safe_relative(id) || id.contains('/') || catalog::find(id).is_none() {
        return Err(std::io::Error::new(std::io::ErrorKind::InvalidInput, format!("unknown model id: {id:?}")));
    }
    let Some(dir) = crate::paths::user_models_dir() else { return Ok(()) };
    let target = dir.join(id);
    if std::fs::symlink_metadata(&target).is_ok() { std::fs::remove_dir_all(target)?; }
    Ok(())
}

/// Delete an imported non-builtin model directory strictly under the user model dir.
pub(crate) fn remove_user_model(dir_name: &str) -> std::io::Result<()> {
    let Some(base) = crate::paths::user_models_dir() else { return Ok(()) };
    remove_user_model_in(&base, dir_name)
}

fn remove_user_model_in(base: &Path, dir_name: &str) -> std::io::Result<()> {
    use std::io::{Error, ErrorKind};
    if !catalog::is_safe_relative(dir_name) || dir_name.contains('/') {
        return Err(Error::new(ErrorKind::InvalidInput, format!("invalid model directory: {dir_name:?}")));
    }
    let target = base.join(dir_name);
    let meta = match std::fs::symlink_metadata(&target) {
        Ok(m) => m,
        Err(e) if e.kind() == ErrorKind::NotFound => return Ok(()),
        Err(e) => return Err(e),
    };
    if meta.file_type().is_symlink() || !meta.is_dir() {
        return Err(Error::new(ErrorKind::InvalidInput, "refusing to delete non-directory or symlink"));
    }
    if !target.join("manifest.json").is_file() {
        return Err(Error::new(ErrorKind::InvalidInput, "directory does not contain a manifest.json"));
    }
    let canon_base   = base.canonicalize()?;
    let canon_target = target.canonicalize()?;
    if !canon_target.starts_with(&canon_base) || canon_target == canon_base {
        return Err(Error::new(ErrorKind::InvalidInput, "model directory resolves outside user models dir"));
    }
    std::fs::remove_dir_all(&canon_target)
}

/// Bytes the conversion tools occupy (uv, Python, packages, cached downloads).
pub(crate) fn tools_size() -> u64 {
    crate::paths::tools_dir().map(|d| disk_usage(&d)).unwrap_or(0)
}

/// Bytes under `dir`, counting each file once.  uv hard-links installed packages to its
/// cache, so a naive walk counts PyTorch twice and roughly doubles the figure — the number
/// the user is offered to free has to be the one they would actually get back.
fn disk_usage(dir: &Path) -> u64 {
    fn walk(p: &Path, seen: &mut std::collections::HashSet<(u64, u64)>) -> u64 {
        let Ok(md) = std::fs::symlink_metadata(p) else { return 0 };
        if md.is_dir() {
            let Ok(rd) = std::fs::read_dir(p) else { return 0 };
            return rd.filter_map(Result::ok).map(|e| walk(&e.path(), seen)).sum();
        }
        #[cfg(unix)]
        {
            use std::os::unix::fs::MetadataExt;
            if md.nlink() > 1 && !seen.insert((md.dev(), md.ino())) { return 0; }
        }
        md.len()
    }
    walk(dir, &mut std::collections::HashSet::new())
}

/// Delete the conversion tools.  Installed models are untouched; a later install fetches
/// the tools again.
pub(crate) fn free_tools() -> std::io::Result<()> {
    match crate::paths::tools_dir() {
        Some(d) if std::fs::symlink_metadata(&d).is_ok() => std::fs::remove_dir_all(d),
        _ => Ok(()),
    }
}

/// If importing `src` would overwrite an already-installed folder in `user_models_dir()`,
/// return that folder's name so the UI can ask for confirmation first.
pub(crate) fn import_target_exists(src: &Path) -> Option<String> {
    let name = src.file_name()?.to_str()?;
    if !catalog::is_safe_relative(name) || name.contains('/') || name.starts_with('.') || name.ends_with(".old") {
        return None;
    }
    let dir = crate::paths::user_models_dir()?;
    let dest = dir.join(name);
    if std::fs::symlink_metadata(&dest).is_ok() { Some(name.to_string()) } else { None }
}

/// Copy an already-converted model folder (one with a `manifest.json`) into the user model
/// dir — the offline route.  Returns the installed manifest.
pub(crate) fn import_folder(src: &Path, allow_overwrite: bool) -> Result<PathBuf, String> {
    let dir = crate::paths::user_models_dir().ok_or("this platform has no per-user data directory")?;
    import_folder_into(src, &dir, allow_overwrite)
}

fn import_folder_into(src: &Path, dir: &Path, allow_overwrite: bool) -> Result<PathBuf, String> {
    let manifest = src.join("manifest.json");
    let text = std::fs::read_to_string(&manifest)
        .map_err(|_| format!("{} has no manifest.json", src.display()))?;
    let parsed = serde_json::from_str::<crate::infer::ModelManifest>(&text)
        .map_err(|e| format!("manifest.json is not a valid model ({e})"))?;
    validate_manifest_graph_paths(&parsed)?;
    if let crate::infer::manifest::ModelBackend::Python { script, .. } = &parsed.backend {
        if !src.join(script).is_file() {
            return Err(format!("manifest references missing Python script: {script}"));
        }
    }
    let name = src.file_name().and_then(|n| n.to_str()).ok_or("the folder has no name")?;
    if !catalog::is_safe_relative(name) || name.contains('/') || name.starts_with('.') || name.ends_with(".old") {
        return Err(format!("invalid model folder name: {name:?}"));
    }
    std::fs::create_dir_all(dir).map_err(|e| e.to_string())?;
    let canon_src = std::fs::canonicalize(src).map_err(|e| e.to_string())?;
    let canon_dir = std::fs::canonicalize(dir).map_err(|e| e.to_string())?;
    if canon_src == canon_dir || canon_dir.starts_with(&canon_src) {
        return Err("cannot import the models directory or one of its ancestors".into());
    }
    let dest = dir.join(name);
    if let Ok(canon_dest) = std::fs::canonicalize(&dest) {
        if canon_src == canon_dest {
            return Err(format!("{} is already installed in place", name));
        }
    }
    if std::fs::symlink_metadata(&dest).is_ok() && !allow_overwrite {
        return Err(format!("model \"{name}\" is already installed"));
    }
    let tmp = dir.join(format!(".import-{name}-{}", std::process::id()));
    if let Ok(canon_tmp) = std::fs::canonicalize(&tmp) {
        if canon_src == canon_tmp {
            return Err("cannot import from the installer's staging folder".into());
        }
    }
    let _ = std::fs::remove_dir_all(&tmp);
    let mut tmp_guard = DirGuard(Some(tmp.clone()));
    copy_dir(src, &tmp).map_err(|e| e.to_string())?;
    replace_dir(&tmp, &dest).map_err(|e| e.to_string())?;
    tmp_guard.0 = None;
    Ok(dest.join("manifest.json"))
}

fn copy_dir(from: &Path, to: &Path) -> std::io::Result<()> {
    std::fs::create_dir_all(to)?;
    for e in std::fs::read_dir(from)? {
        let e = e?;
        let ft = e.file_type()?;
        if ft.is_symlink() {
            return Err(std::io::Error::new(
                std::io::ErrorKind::InvalidInput,
                format!("refusing to import symlink {}", e.path().display()),
            ));
        }
        let t = to.join(e.file_name());
        if ft.is_dir() {
            copy_dir(&e.path(), &t)?;
        } else if ft.is_file() {
            std::fs::copy(e.path(), t)?;
        } else {
            return Err(std::io::Error::new(
                std::io::ErrorKind::InvalidInput,
                format!("refusing to import non-regular file {}", e.path().display()),
            ));
        }
    }
    Ok(())
}

fn shell_quote(s: &str) -> String {
    #[cfg(windows)]
    {
        format!("\"{}\"", s.replace('"', "\\\""))
    }
    #[cfg(not(windows))]
    {
        format!("'{}'", s.replace('\'', "'\\''"))
    }
}

/// The terminal equivalent of the in-app install, for a converter saved at `script`.
/// Running it by hand skips the hash checks the app does, so the commit is pinned here too.
pub(crate) fn manual_command(recipe: &InstallRecipe, script: &Path, models: &Path) -> String {
    let name = recipe.upstream.repo.rsplit('/').next().unwrap_or(recipe.id);
    let url = format!("https://github.com/{}", recipe.upstream.repo);
    format!("# {display} — {licence} (manual run skips SHA-256 verification; keep upstream LICENSE)\n\
             git clone -- {url} && git -C {name} checkout {commit}\n\
             uv run --no-config --locked --script {script} --repo {name} --out {out}",
            display = recipe.display_name, licence = recipe.licence.name,
            url = shell_quote(&url), name = shell_quote(name), commit = shell_quote(recipe.upstream.commit),
            script = shell_quote(&script.display().to_string()),
            out = shell_quote(&models.join(recipe.id).display().to_string()))
}

/// Provenance metadata stamped into `_installed_by` by `finish_direct`.
#[derive(Clone, Debug, Default)]
pub(crate) struct InstalledMeta {
    pub version:      String,
    pub files_sha256: std::collections::BTreeMap<String, String>,
}

/// Read `_installed_by.{version, files_sha256}` from an installed `manifest.json`.
pub(crate) fn read_installed_meta(manifest_path: &Path) -> Option<InstalledMeta> {
    let text = std::fs::read_to_string(manifest_path).ok()?;
    let v: serde_json::Value = serde_json::from_str(&text).ok()?;
    let inst = v.get("_installed_by")?.as_object()?;
    let version = inst
        .get("version")
        .and_then(|x| x.as_str())
        .unwrap_or("")
        .to_string();
    let mut files_sha256 = std::collections::BTreeMap::new();
    if let Some(map) = inst.get("files_sha256").and_then(|x| x.as_object()) {
        for (k, val) in map {
            if let Some(s) = val.as_str() {
                files_sha256.insert(k.clone(), s.to_string());
            }
        }
    }
    Some(InstalledMeta { version, files_sha256 })
}

/// True when `recipe` has a newer version or different pinned file hashes than the
/// installed `manifest.json` on disk.
pub(crate) fn direct_update_available(recipe: &catalog::DirectRecipe, manifest_path: &Path) -> bool {
    let Some(meta) = read_installed_meta(manifest_path) else {
        return false;
    };
    if !recipe.version.is_empty() && !meta.version.is_empty() && meta.version != recipe.version {
        return true;
    }
    if meta.files_sha256.is_empty() {
        return false;
    }
    recipe.files.iter().any(|f| {
        meta.files_sha256.get(&f.path).map(String::as_str) != Some(f.sha256.as_str())
    })
}

/// Re-verify an installed `DirectOnnx` bundle on disk against `recipe`'s pinned sizes and
/// SHA-256 digests (excluding `manifest.json`, which is stamped with provenance and instead
/// checked for valid `ModelManifest` parsing). Returns the number of verified files.
pub(crate) fn verify_installed_direct(
    recipe:        &catalog::DirectRecipe,
    manifest_path: &Path,
) -> Result<usize, String> {
    let dir = manifest_path.parent().ok_or("manifest has no parent directory")?;
    let text = std::fs::read_to_string(manifest_path)
        .map_err(|e| format!("cannot read manifest.json: {e}"))?;
    let parsed = serde_json::from_str::<crate::infer::ModelManifest>(&text)
        .map_err(|e| format!("manifest.json is invalid: {e}"))?;
    validate_manifest_graph_paths(&parsed)?;
    validate_manifest_graphs_present(&parsed, dir)?;

    let mut verified = 1usize; // manifest.json parsed + graphs present
    for f in &recipe.files {
        if f.path.eq_ignore_ascii_case("manifest.json") {
            continue;
        }
        let p = dir.join(&f.path);
        let meta = std::fs::metadata(&p)
            .map_err(|e| format!("missing or unreadable {}: {e}", f.path))?;
        if meta.len() != f.bytes {
            return Err(format!(
                "{} size mismatch (on disk {} bytes, expected {})",
                f.path,
                meta.len(),
                f.bytes
            ));
        }
        let sha = sha256_file_hex(&p)
            .map_err(|e| format!("cannot hash {}: {e}", f.path))?;
        if sha != f.sha256 {
            return Err(format!("{} SHA-256 mismatch (file was modified or corrupted)", f.path));
        }
        verified += 1;
    }
    Ok(verified)
}

// ── remote catalog cache & fetch ──────────────────────────────────────────────────────────

/// Persisted snapshot of the last manual catalog refresh (`<user_dir>/catalog-cache.json`).
#[derive(Clone, Debug, Default, serde::Serialize, serde::Deserialize)]
pub(crate) struct CachedCatalog {
    #[serde(default)]
    pub fetched_unix_s: u64,
    #[serde(default)]
    pub sources: Vec<String>,
    #[serde(default)]
    pub models: Vec<catalog::DirectRecipe>,
}

fn atomic_write_json<T: serde::Serialize>(path: &Path, value: &T) -> std::io::Result<()> {
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent)?;
    }
    let text = serde_json::to_string_pretty(value)
        .map_err(|e| std::io::Error::new(std::io::ErrorKind::InvalidData, e))? + "\n";
    let part = append_os(path, &format!(".part-{}", std::process::id()));
    let mut guard = FileGuard(Some(part.clone()));
    std::fs::write(&part, text)?;
    #[cfg(windows)]
    let _ = std::fs::remove_file(path);
    std::fs::rename(&part, path)?;
    guard.0 = None;
    Ok(())
}

/// Load the cached remote catalog, silently discarding missing/corrupt files or invalid entries.
pub(crate) fn load_cached_catalog() -> CachedCatalog {
    let Some(path) = crate::paths::catalog_cache_path() else { return CachedCatalog::default() };
    let Ok(text) = std::fs::read_to_string(path) else { return CachedCatalog::default() };
    let Ok(mut cached) = serde_json::from_str::<CachedCatalog>(&text) else {
        return CachedCatalog::default();
    };
    cached.models.retain(|m| m.validate(true).is_ok() && catalog::find(&m.id).is_none());
    cached
}

pub(crate) fn save_cached_catalog(cache: &CachedCatalog) -> std::io::Result<()> {
    let Some(path) = crate::paths::catalog_cache_path() else { return Ok(()) };
    atomic_write_json(&path, cache)
}

pub(crate) fn clear_cached_catalog() -> std::io::Result<()> {
    let Some(path) = crate::paths::catalog_cache_path() else { return Ok(()) };
    match std::fs::remove_file(path) {
        Ok(()) => Ok(()),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(()),
        Err(e) => Err(e),
    }
}

pub(crate) fn load_custom_catalog_urls() -> Vec<String> {
    let Some(path) = crate::paths::catalog_sources_path() else { return Vec::new() };
    let Ok(text) = std::fs::read_to_string(path) else { return Vec::new() };
    let Ok(urls) = serde_json::from_str::<Vec<String>>(&text) else { return Vec::new() };
    urls.into_iter()
        .map(|u| u.trim().to_string())
        .filter(|u| u.starts_with("https://"))
        .collect()
}

pub(crate) fn save_custom_catalog_urls(urls: &[String]) -> std::io::Result<()> {
    let Some(path) = crate::paths::catalog_sources_path() else { return Ok(()) };
    let cleaned: Vec<String> = urls.iter()
        .map(|u| u.trim().to_string())
        .filter(|u| u.starts_with("https://"))
        .collect();
    atomic_write_json(&path, &cleaned)
}

/// Effective catalog URLs: default (or `PHASIC_CATALOG_URL` override) followed by deduped custom URLs.
pub(crate) fn effective_catalog_urls(custom_urls: &[String]) -> Vec<String> {
    let primary = crate::paths::catalog_url_override()
        .unwrap_or_else(|| catalog::DEFAULT_CATALOG_URL.to_string());
    let mut out = vec![primary];
    for u in custom_urls {
        let trimmed = u.trim();
        if !trimmed.is_empty() && !out.iter().any(|e| e == trimmed) {
            out.push(trimmed.to_string());
        }
    }
    out
}

/// Fetch and validate one `catalog.json` document from `url`.
pub(crate) fn fetch_catalog_index(url: &str, https_only: bool) -> Result<catalog::CatalogIndex, String> {
    if https_only && !url.starts_with("https://") {
        return Err(format!("refusing non-HTTPS catalog URL: {url}"));
    }
    let resp = agent(https_only).get(url).call().map_err(|e| match e {
        ureq::Error::Status(code, _) => format!("HTTP {code}"),
        ureq::Error::Transport(t)    => format!("network error ({t})"),
    })?;
    if let Some(len) = resp.header("Content-Length").and_then(|v| v.parse::<u64>().ok()) {
        if len > MAX_CATALOG_JSON_BYTES {
            return Err(format!("catalog exceeds size limit ({len} > {MAX_CATALOG_JSON_BYTES} bytes)"));
        }
    }
    let mut reader = resp.into_reader();
    let mut bytes = Vec::new();
    let mut buf = [0u8; 8192];
    let mut last_data = Instant::now();
    loop {
        match reader.read(&mut buf) {
            Ok(0) => break,
            Ok(n) => {
                last_data = Instant::now();
                if bytes.len().saturating_add(n) as u64 > MAX_CATALOG_JSON_BYTES {
                    return Err(format!("catalog exceeds size limit ({MAX_CATALOG_JSON_BYTES} bytes)"));
                }
                bytes.extend_from_slice(&buf[..n]);
            }
            Err(e) if matches!(e.kind(), std::io::ErrorKind::WouldBlock | std::io::ErrorKind::TimedOut) => {
                if last_data.elapsed() > Duration::from_secs(DOWNLOAD_STALL_TIMEOUT_SECS) {
                    return Err("timed out waiting for catalog data".into());
                }
            }
            Err(e) => return Err(format!("read failed ({e})")),
        }
    }
    let text = String::from_utf8(bytes).map_err(|e| format!("catalog is not UTF-8 ({e})"))?;
    catalog::CatalogIndex::from_json_str(&text, https_only)
}

/// Fetch every catalog URL in order, deduplicating models by lowercase `id` and skipping any id
/// that collides with a compiled-in recipe. Returns the merged cache and any per-source warnings.
pub(crate) fn fetch_and_merge_catalogs(urls: &[String], https_only: bool) -> (CachedCatalog, Vec<String>) {
    let mut models = Vec::new();
    let mut seen_ids = std::collections::HashSet::<String>::new();
    let mut sources = Vec::new();
    let mut warnings = Vec::new();
    for url in urls {
        match fetch_catalog_index(url, https_only) {
            Ok(idx) => {
                sources.push(url.clone());
                for m in idx.models {
                    let key = m.id.to_ascii_lowercase();
                    if catalog::find(&m.id).is_some() || !seen_ids.insert(key) {
                        continue;
                    }
                    models.push(m);
                }
            }
            Err(e) => warnings.push(format!("{url}: {e}")),
        }
    }
    (CachedCatalog { fetched_unix_s: now_unix(), sources, models }, warnings)
}

// ── the global job, for the UI ────────────────────────────────────────────────────────────

/// The one install in flight (or its last result), shared by every inference pane.  Global
/// for the same reason as the model recents: the pane is drawn inside an `egui_tiles`
/// behaviour with no route to `App`.
pub(crate) static JOB: Mutex<Option<InstallJob>> = Mutex::new(None);

/// Cancel any in-flight model install when the application exits so `uv`/Python cannot
/// survive as orphaned background processes.
pub(crate) fn shutdown_active_job() {
    let active = JOB.lock().ok().and_then(|mut g| g.take());
    if let Some(j) = active {
        j.progress.cancel();
        let _ = j.rx.recv_timeout(Duration::from_millis(1200));
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::infer::catalog::{Approx, Converter, Licence, PinnedFile, Upstream};

    const COMMIT: &str = "0123456789abcdef0123456789abcdef01234567";

    fn leak(s: String) -> &'static str { Box::leak(s.into_boxed_str()) }

    /// A recipe pinning `files` (path, contents) under a fake upstream.
    fn recipe(files: &[(&str, &[u8])]) -> InstallRecipe {
        let pinned: Vec<PinnedFile> = files.iter()
            .map(|(p, b)| PinnedFile { path: leak(p.to_string()), sha256: leak(catalog::sha256_hex(b)) })
            .collect();
        InstallRecipe {
            id: "fake", display_name: "Fake", task: "test",
            category: catalog::TaskCategory::Other,
            install_kind: catalog::InstallKind::LocalConvert,
            specs: catalog::ModelSpecs {
                modalities: &[crate::signal::ChannelKind::Eeg],
                sfreq_hz: 128.0,
                window_s: 30.0,
                span_s: None,
                channels_summary: "1 EEG channel",
                classes: &["A", "B"],
                output_mb: 1,
            },
            notes: "",
            licence: Licence { name: "CC BY-NC 4.0", url: "https://example.invalid/l", commercial_ok: false },
            attribution: "Fake authors",
            upstream: Upstream { repo: "someone/fakemodel", commit: COMMIT },
            files: Box::leak(pinned.into_boxed_slice()),
            converter: Converter { script: "# converter\n", lock: "# lock\n" },
            approx: Approx { disk_mb: 1, minutes: 1 },
        }
    }

    /// A GitHub-style archive: everything under `fakemodel-<commit>/`, plus `extra` files.
    fn tarball(files: &[(&str, &[u8])]) -> Vec<u8> {
        let mut b = tar::Builder::new(flate2::write::GzEncoder::new(Vec::new(), flate2::Compression::fast()));
        for (p, data) in files {
            let mut h = tar::Header::new_gnu();
            h.set_size(data.len() as u64);
            h.set_mode(0o644);
            h.set_cksum();
            b.append_data(&mut h, format!("fakemodel-{COMMIT}/{p}"), *data).unwrap();
        }
        b.into_inner().unwrap().finish().unwrap()
    }

    /// Serve `body` once per connection on a local port; returns the URL.
    fn serve(body: Vec<u8>) -> String {
        let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        std::thread::spawn(move || {
            for stream in listener.incoming() {
                let Ok(mut s) = stream else { continue };
                let mut req = [0u8; 4096];
                let _ = s.read(&mut req);
                let head = format!("HTTP/1.1 200 OK\r\nContent-Length: {}\r\nConnection: close\r\n\r\n", body.len());
                let _ = s.write_all(head.as_bytes());
                let _ = s.write_all(&body);
            }
        });
        format!("http://{addr}/archive.tar.gz")
    }

    /// A fake converter: a shell script run as `<it> <script> <repo> <out>`.
    fn fake_converter(dir: &Path, body: &str) -> PathBuf {
        let p = dir.join("fake-convert.sh");
        std::fs::write(&p, format!("#!/bin/sh\nset -e\n{body}\n")).unwrap();
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            std::fs::set_permissions(&p, std::fs::Permissions::from_mode(0o755)).unwrap();
        }
        p
    }

    /// A minimal manifest that parses as a v2 model.
    const MANIFEST: &str = r#"{"version":2,"name":"Fake","input":{"sfreq_hz":100,"window_s":1,"hop_s":1,"pad_last":false,"patch":null,
        "resample":"Linear","normalize":"ZScore","clamp":null,"dtype":"F32","input_name":""},
        "groups":[{"name":"eeg","count":1,"select":{"Kinds":{"kinds":["Eeg"]}},"on_missing":"Error","input_name":""}],
        "stages":[{"id":"s","kind":{"Windows":{"graph":{"file":"m.onnx","inputs":[{"name":"x","role":"Data","dtype":"F32","group":null}],"output":"y"}}}}],
        "output":{"kind":"Logits","dim":2,"labels":["a","b"],"output_name":"y"}}"#;

    struct Fixture { dir: PathBuf, env: Env }

    fn fixture(name: &str, files: &[(&str, &[u8])], extra: &[(&str, &[u8])], converter: &str) -> Fixture {
        let dir = std::env::temp_dir().join(format!("phasic-install-{name}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let mut all: Vec<(&str, &[u8])> = files.to_vec();
        all.extend_from_slice(extra);
        let url = serve(tarball(&all));
        let conv = fake_converter(&dir, converter);
        let env = Env { models_dir: dir.join("models"), tools_dir: dir.join("tools"),
                        tarball_url: url, runner: Some(Runner::Fake(conv)),
                        consented_at: Some(1_700_000_000), https_only: false };
        Fixture { dir, env }
    }

    fn writes_manifest() -> String {
        format!("echo '{{\"step\":\"export\",\"frac\":0.5,\"msg\":\"half\"}}'\n\
                 test -f \"$2/model.py\"\n\
                 test ! -e \"$2/unpinned.py\"\n\
                 mkdir -p \"$3\"\ncat > \"$3/manifest.json\" <<'EOF'\n{MANIFEST}\nEOF")
    }

    const FILES: &[(&str, &[u8])] = &[("LICENSE", b"licence text"), ("model.py", b"print('model')")];

    #[test]
    #[cfg(unix)]
    fn installs_end_to_end_and_extracts_only_pinned_files() {
        let fx = fixture("ok", FILES, &[("unpinned.py", b"evil()")], &writes_manifest());
        let r = recipe(FILES);
        let manifest = install(&r, &fx.env, &InstallProgress::default(), &|| {}).expect("install");
        assert_eq!(manifest, fx.env.models_dir.join("fake/manifest.json"));
        let v: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(&manifest).unwrap()).unwrap();
        assert_eq!(v["_license"], "CC BY-NC 4.0");
        assert_eq!(v["_installed_by"]["recipe"], "fake");
        assert_eq!(v["_installed_by"]["converter_sha256"].as_str().unwrap().len(), 64);
        assert_eq!(v["_installed_by"]["consent_unix_time"], 1_700_000_000);
        assert_eq!(v["_source_commit"], COMMIT);
        assert_eq!(std::fs::read(fx.env.models_dir.join("fake/LICENSE")).unwrap(), b"licence text");
        // The scratch area is gone; the download cache stays for the next attempt.
        assert!(!fx.env.tools_dir.join("work/fake").exists());
        assert!(fx.env.tools_dir.join(format!("cache/fake-{COMMIT}.tar.gz")).is_file());
        std::fs::remove_dir_all(&fx.dir).unwrap();
    }

    #[test]
    #[cfg(unix)]
    fn a_hash_mismatch_installs_nothing_and_drops_the_cached_download() {
        let fx = fixture("hash", &[("LICENSE", b"licence text"), ("model.py", b"TAMPERED")], &[], &writes_manifest());
        let r = recipe(FILES);
        let err = install(&r, &fx.env, &InstallProgress::default(), &|| {}).unwrap_err();
        assert!(matches!(&err, InstallError::Failed { step: Step::Verify, message } if message.contains("model.py")), "{err:?}");
        assert!(!fx.env.models_dir.join("fake").exists());
        assert!(!fx.env.tools_dir.join(format!("cache/fake-{COMMIT}.tar.gz")).exists());
        std::fs::remove_dir_all(&fx.dir).unwrap();
    }

    #[test]
    #[cfg(unix)]
    fn a_failing_converter_reports_in_words_and_installs_nothing() {
        let fx = fixture("parity", FILES, &[], "echo 'tolerance exceeded' >&2\nexit 3");
        let err = install(&recipe(FILES), &fx.env, &InstallProgress::default(), &|| {}).unwrap_err();
        match err {
            InstallError::Failed { step: Step::Convert, message } => {
                assert!(message.contains("did not reproduce the original"), "{message}");
                assert!(message.contains("tolerance exceeded"), "{message}");
            }
            e => panic!("{e:?}"),
        }
        assert!(!fx.env.models_dir.join("fake").exists());
        assert!(!fx.env.tools_dir.join("work/fake").exists());
        std::fs::remove_dir_all(&fx.dir).unwrap();
    }

    #[test]
    #[cfg(unix)]
    fn cancel_kills_the_converter_and_installs_nothing() {
        let fx = fixture("cancel", FILES, &[], "sleep 30");
        let progress = Arc::new(InstallProgress::default());
        let p = progress.clone();
        let canceller = std::thread::spawn(move || {
            while p.step() != Step::Convert { std::thread::sleep(std::time::Duration::from_millis(20)); }
            std::thread::sleep(std::time::Duration::from_millis(200));
            p.cancel();
        });
        let started = std::time::Instant::now();
        let err = install(&recipe(FILES), &fx.env, &progress, &|| {}).unwrap_err();
        canceller.join().unwrap();
        assert_eq!(err, InstallError::Cancelled);
        assert!(started.elapsed().as_secs() < 10, "cancel did not stop the converter");
        assert!(!fx.env.models_dir.join("fake").exists());
        std::fs::remove_dir_all(&fx.dir).unwrap();
    }

    #[test]
    #[cfg(unix)]
    fn reinstall_replaces_the_previous_install() {
        let fx = fixture("again", FILES, &[], &writes_manifest());
        let r = recipe(FILES);
        std::fs::create_dir_all(fx.env.models_dir.join("fake")).unwrap();
        std::fs::write(fx.env.models_dir.join("fake/stale.onnx"), b"old").unwrap();
        install(&r, &fx.env, &InstallProgress::default(), &|| {}).expect("install");
        assert!(!fx.env.models_dir.join("fake/stale.onnx").exists());
        assert!(!fx.env.models_dir.join("fake.old").exists());
        std::fs::remove_dir_all(&fx.dir).unwrap();
    }

    #[test]
    fn https_only_rejects_http_url_and_size_cap_cleans_part() {
        let dir = std::env::temp_dir().join(format!("phasic-dl-sec-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let dest = dir.join("out.bin");
        let err = download("http://127.0.0.1:9/a", &dest, 1024, true,
                           Step::Download, &InstallProgress::default(), &|| {}, &|| Ok(())).unwrap_err();
        assert!(matches!(err, InstallError::Failed { step: Step::Download, .. }));

        let url = serve(vec![b'x'; 2048]);
        let err = download(&url, &dest, 1024, false,
                           Step::Download, &InstallProgress::default(), &|| {}, &|| Ok(())).unwrap_err();
        assert!(matches!(err, InstallError::Failed { step: Step::Download, .. }));
        assert!(!dest.exists());
        assert!(!append_os(&dest, &format!(".part-{}", std::process::id())).exists());
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn replace_dir_handles_dots_and_dot_old_names() {
        let dir = std::env::temp_dir().join(format!("phasic-rdir-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        for name in ["model-v1.2", "model.old"] {
            let from = dir.join(format!("src-{name}"));
            let to = dir.join(name);
            std::fs::create_dir_all(&from).unwrap();
            std::fs::create_dir_all(&to).unwrap();
            std::fs::write(from.join("new.txt"), b"new").unwrap();
            std::fs::write(to.join("old.txt"), b"old").unwrap();
            replace_dir(&from, &to).unwrap();
            assert!(to.join("new.txt").is_file());
            assert!(!to.join("old.txt").exists());
            assert!(!append_os(&to, ".old").exists());
        }
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    #[cfg(unix)]
    fn import_folder_rejects_symlinks_and_ancestor_recursion() {
        let dir = std::env::temp_dir().join(format!("phasic-imp-sec-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let models = dir.join("models");
        std::fs::create_dir_all(&models).unwrap();

        // Ancestor recursion check: `dir` contains `models` and has a manifest.json.
        std::fs::write(dir.join("manifest.json"), MANIFEST).unwrap();
        let err = import_folder_into(&dir, &models, true).unwrap_err();
        assert!(err.contains("ancestor"), "{err}");

        // Symlink check: reject symlink inside imported folder.
        let src = dir.join("good_model");
        std::fs::create_dir_all(&src).unwrap();
        std::fs::write(src.join("manifest.json"), MANIFEST).unwrap();
        std::os::unix::fs::symlink("/etc/hosts", src.join("leak")).unwrap();
        let err = import_folder_into(&src, &models, true).unwrap_err();
        assert!(err.contains("symlink"), "{err}");
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn manual_command_quotes_shell_metacharacters_and_remove_rejects_unknown_id() {
        let r = recipe(FILES);
        let cmd = manual_command(&r, Path::new("/tmp/a$(id) `x` 'y'/conv.py"), Path::new("/tmp/m\"z"));
        assert!(cmd.contains("--no-config"));
        #[cfg(unix)]
        {
            assert!(cmd.contains("'/tmp/a$(id) `x` '\\''y'\\''/conv.py'"), "{cmd}");
            assert!(cmd.contains("'/tmp/m\"z/fake'"), "{cmd}");
        }
        assert!(remove("../etc").is_err());
        assert!(remove("not-a-real-recipe").is_err());
    }

    /// The real thing: network, uv, Python, PyTorch, the authors' files, parity checks.
    /// Minutes and ≈1.4 GB on a cold cache, so opt-in:
    ///   PHASIC_INSTALL_TEST_DIR=/some/scratch cargo test --features onnx -- --ignored real_sleepfm
    #[test]
    #[ignore = "network + ~1.4 GB; run explicitly"]
    fn real_sleepfm_install() {
        let base = PathBuf::from(std::env::var("PHASIC_INSTALL_TEST_DIR").expect("set PHASIC_INSTALL_TEST_DIR"));
        let env = Env { models_dir: base.join("models"), tools_dir: base.join("tools"),
                        tarball_url: catalog::SLEEPFM.upstream.tarball_url(), runner: None,
                        consented_at: None, https_only: true };
        let p = InstallProgress::default();
        let last = Mutex::new(String::new());
        let manifest = install(&catalog::SLEEPFM, &env, &p, &|| {
            let line = format!("{:>5.1}% {:<34} {}", p.fraction() * 100.0, p.step().label(), p.detail());
            let mut l = last.lock().unwrap();
            if *l != line { eprintln!("{line}"); *l = line; }
        }).expect("install");
        let m: crate::infer::ModelManifest =
            serde_json::from_str(&std::fs::read_to_string(&manifest).unwrap()).unwrap();
        assert!(m.licence_is_restrictive());
        for g in ["encoder.onnx", "encoder_1ch.onnx", "staging.onnx", "LICENSE"] {
            assert!(manifest.parent().unwrap().join(g).is_file(), "{g}");
        }
    }

    #[test]
    #[cfg(unix)]
    fn disk_usage_counts_hard_links_once() {
        let dir = std::env::temp_dir().join(format!("phasic-du-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(dir.join("a")).unwrap();
        std::fs::write(dir.join("a/f"), vec![0u8; 1000]).unwrap();
        std::fs::hard_link(dir.join("a/f"), dir.join("g")).unwrap();
        std::fs::write(dir.join("h"), vec![0u8; 10]).unwrap();
        assert_eq!(disk_usage(&dir), 1010);
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn progress_is_monotonic_across_steps() {
        let p = InstallProgress::default();
        let mut last = -1.0;
        for s in Step::ALL {
            for w in [0.0, 0.5, 1.0] {
                p.set(s, w, "");
                assert!(p.fraction() >= last, "{s:?} {w}");
                last = p.fraction();
            }
        }
        assert!((last - 1.0).abs() < 1e-6);
    }

    #[test]
    fn converter_progress_lines_parse() {
        assert_eq!(parse_progress(r#"{"step":"export","frac":0.55,"msg":"converting"}"#),
                   Some((0.55, "converting".into())));
        assert_eq!(parse_progress("Downloading torch"), None);
        assert!(exit_message(Some(3)).contains("not installed"));
    }

    #[test]
    fn remove_user_model_in_guards_paths_and_deletes_valid_model() {
        let base = std::env::temp_dir().join(format!("phasic-rm-user-model-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&base);
        std::fs::create_dir_all(base.join("custom_model")).unwrap();
        std::fs::write(base.join("custom_model/manifest.json"), "{}").unwrap();
        std::fs::create_dir_all(base.join("not_a_model")).unwrap();

        assert!(remove_user_model_in(&base, "../escape").is_err());
        assert!(remove_user_model_in(&base, "a/b").is_err());
        assert!(remove_user_model_in(&base, "not_a_model").is_err());
        assert!(base.join("not_a_model").is_dir());

        remove_user_model_in(&base, "custom_model").expect("valid imported model removed");
        assert!(!base.join("custom_model").exists());
        // Already absent is a no-op.
        remove_user_model_in(&base, "custom_model").expect("absent is ok");
        std::fs::remove_dir_all(&base).unwrap();
    }

    fn serve_routes(routes: Vec<(String, u16, Vec<u8>)>) -> String {
        let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        std::thread::spawn(move || {
            for stream in listener.incoming() {
                let Ok(mut s) = stream else { continue };
                let mut req = [0u8; 4096];
                let n = s.read(&mut req).unwrap_or(0);
                let first_line = std::str::from_utf8(&req[..n]).unwrap_or("").lines().next().unwrap_or("");
                let req_path = first_line.split_whitespace().nth(1).unwrap_or("/");
                let (status, body) = routes.iter()
                    .find(|(p, _, _)| p == req_path)
                    .map(|(_, st, b)| (*st, b.as_slice()))
                    .unwrap_or((404, b"not found"));
                let reason = match status { 200 => "OK", 500 => "Internal Server Error", _ => "Not Found" };
                let head = format!(
                    "HTTP/1.1 {status} {reason}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                    body.len()
                );
                let _ = s.write_all(head.as_bytes());
                let _ = s.write_all(body);
            }
        });
        format!("http://{addr}")
    }

    fn direct_recipe_for(id: &str, files: Vec<catalog::DirectFile>) -> catalog::DirectRecipe {
        catalog::DirectRecipe {
            id: id.into(),
            display_name: "Direct Test Model".into(),
            version: "1.0.0".into(),
            task: "5-class sleep staging".into(),
            category: catalog::TaskCategory::Sleep,
            specs: catalog::OwnedModelSpecs {
                modalities: vec![crate::signal::ChannelKind::Eeg],
                sfreq_hz: 100.0,
                window_s: 30.0,
                span_s: None,
                channels_summary: "1 EEG channel".into(),
                classes: vec!["W".into(), "N1".into()],
                output_mb: 1,
            },
            licence: catalog::OwnedLicence {
                name: "MIT".into(),
                url: "https://opensource.org/license/mit".into(),
                commercial_ok: true,
            },
            attribution: "Test Authors".into(),
            notes: "Test note".into(),
            source_url: "https://example.org/model".into(),
            source_label: "example.org/model".into(),
            parity_err: None,
            files,
        }
    }

    #[test]
    fn direct_install_happy_path_stamps_provenance_without_uv() {
        let onnx = b"fake-onnx-bytes";
        let lic = b"MIT License";
        let manifest = MANIFEST.as_bytes();
        let base_url = serve_routes(vec![
            ("/manifest.json".into(), 200, manifest.to_vec()),
            ("/m.onnx".into(), 200, onnx.to_vec()),
            ("/LICENSE".into(), 200, lic.to_vec()),
        ]);
        let recipe = direct_recipe_for("direct_happy", vec![
            catalog::DirectFile {
                path: "manifest.json".into(),
                url: format!("{base_url}/manifest.json"),
                mirrors: vec![],
                bytes: manifest.len() as u64,
                sha256: catalog::sha256_hex(manifest),
            },
            catalog::DirectFile {
                path: "m.onnx".into(),
                url: format!("{base_url}/m.onnx"),
                mirrors: vec![],
                bytes: onnx.len() as u64,
                sha256: catalog::sha256_hex(onnx),
            },
            catalog::DirectFile {
                path: "LICENSE".into(),
                url: format!("{base_url}/LICENSE"),
                mirrors: vec![],
                bytes: lic.len() as u64,
                sha256: catalog::sha256_hex(lic),
            },
        ]);
        let dir = std::env::temp_dir().join(format!("phasic-direct-happy-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let env = DirectEnv { models_dir: dir.join("models"), consented_at: None, https_only: false };
        let p = InstallProgress::new_direct();
        let manifest_path = install_direct(&recipe, &env, &p, &|| {}).expect("direct install");
        assert!(manifest_path.is_file());
        assert!(dir.join("models/direct_happy/m.onnx").is_file());
        assert!(dir.join("models/direct_happy/LICENSE").is_file());
        let text = std::fs::read_to_string(&manifest_path).unwrap();
        let v: serde_json::Value = serde_json::from_str(&text).unwrap();
        assert_eq!(v["_installed_by"]["install_kind"], "direct_onnx");
        assert_eq!(v["_installed_by"]["recipe"], "direct_happy");
        assert_eq!(v["_license"], "MIT");
        assert_eq!(v["_installed_by"]["files_sha256"]["m.onnx"], catalog::sha256_hex(onnx));
        assert!((p.fraction() - 1.0).abs() < 1e-6);
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn direct_install_falls_back_to_mirror_on_primary_500() {
        let onnx = b"mirror-onnx-bytes";
        let lic = b"MIT";
        let manifest = MANIFEST.as_bytes();
        let base_url = serve_routes(vec![
            ("/manifest.json".into(), 200, manifest.to_vec()),
            ("/bad-onnx".into(), 500, b"boom".to_vec()),
            ("/mirror-onnx".into(), 200, onnx.to_vec()),
            ("/LICENSE".into(), 200, lic.to_vec()),
        ]);
        let recipe = direct_recipe_for("direct_mirror", vec![
            catalog::DirectFile {
                path: "manifest.json".into(),
                url: format!("{base_url}/manifest.json"),
                mirrors: vec![],
                bytes: manifest.len() as u64,
                sha256: catalog::sha256_hex(manifest),
            },
            catalog::DirectFile {
                path: "m.onnx".into(),
                url: format!("{base_url}/bad-onnx"),
                mirrors: vec![format!("{base_url}/mirror-onnx")],
                bytes: onnx.len() as u64,
                sha256: catalog::sha256_hex(onnx),
            },
            catalog::DirectFile {
                path: "LICENSE".into(),
                url: format!("{base_url}/LICENSE"),
                mirrors: vec![],
                bytes: lic.len() as u64,
                sha256: catalog::sha256_hex(lic),
            },
        ]);
        let dir = std::env::temp_dir().join(format!("phasic-direct-mirror-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let env = DirectEnv { models_dir: dir.join("models"), consented_at: None, https_only: false };
        let p = InstallProgress::new_direct();
        let manifest_path = install_direct(&recipe, &env, &p, &|| {}).expect("mirror fallback");
        assert_eq!(std::fs::read(manifest_path.parent().unwrap().join("m.onnx")).unwrap(), onnx);
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn direct_install_rejects_bad_hash_and_preserves_existing_model() {
        let onnx = b"corrupted-onnx";
        let lic = b"MIT";
        let manifest = MANIFEST.as_bytes();
        let base_url = serve_routes(vec![
            ("/manifest.json".into(), 200, manifest.to_vec()),
            ("/m.onnx".into(), 200, onnx.to_vec()),
            ("/LICENSE".into(), 200, lic.to_vec()),
        ]);
        let recipe = direct_recipe_for("direct_bad_hash", vec![
            catalog::DirectFile {
                path: "manifest.json".into(),
                url: format!("{base_url}/manifest.json"),
                mirrors: vec![],
                bytes: manifest.len() as u64,
                sha256: catalog::sha256_hex(manifest),
            },
            catalog::DirectFile {
                path: "m.onnx".into(),
                url: format!("{base_url}/m.onnx"),
                mirrors: vec![],
                bytes: onnx.len() as u64,
                sha256: "f".repeat(64),
            },
            catalog::DirectFile {
                path: "LICENSE".into(),
                url: format!("{base_url}/LICENSE"),
                mirrors: vec![],
                bytes: lic.len() as u64,
                sha256: catalog::sha256_hex(lic),
            },
        ]);
        let dir = std::env::temp_dir().join(format!("phasic-direct-badhash-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let existing = dir.join("models/direct_bad_hash");
        std::fs::create_dir_all(&existing).unwrap();
        std::fs::write(existing.join("sentinel.txt"), "keep-me").unwrap();
        let env = DirectEnv { models_dir: dir.join("models"), consented_at: None, https_only: false };
        let p = InstallProgress::new_direct();
        let err = install_direct(&recipe, &env, &p, &|| {}).unwrap_err();
        assert!(matches!(err, InstallError::Failed { step: Step::Verify, .. }), "unexpected: {err:?}");
        assert_eq!(std::fs::read_to_string(existing.join("sentinel.txt")).unwrap(), "keep-me");
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn direct_install_rejects_manifest_missing_referenced_graph() {
        let other_onnx = b"other-onnx";
        let lic = b"MIT";
        let manifest = MANIFEST.as_bytes(); // references m.onnx, not other.onnx
        let base_url = serve_routes(vec![
            ("/manifest.json".into(), 200, manifest.to_vec()),
            ("/other.onnx".into(), 200, other_onnx.to_vec()),
            ("/LICENSE".into(), 200, lic.to_vec()),
        ]);
        let recipe = direct_recipe_for("direct_missing_graph", vec![
            catalog::DirectFile {
                path: "manifest.json".into(),
                url: format!("{base_url}/manifest.json"),
                mirrors: vec![],
                bytes: manifest.len() as u64,
                sha256: catalog::sha256_hex(manifest),
            },
            catalog::DirectFile {
                path: "other.onnx".into(),
                url: format!("{base_url}/other.onnx"),
                mirrors: vec![],
                bytes: other_onnx.len() as u64,
                sha256: catalog::sha256_hex(other_onnx),
            },
            catalog::DirectFile {
                path: "LICENSE".into(),
                url: format!("{base_url}/LICENSE"),
                mirrors: vec![],
                bytes: lic.len() as u64,
                sha256: catalog::sha256_hex(lic),
            },
        ]);
        let dir = std::env::temp_dir().join(format!("phasic-direct-missing-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let env = DirectEnv { models_dir: dir.join("models"), consented_at: None, https_only: false };
        let p = InstallProgress::new_direct();
        let err = install_direct(&recipe, &env, &p, &|| {}).unwrap_err();
        assert!(matches!(err, InstallError::Failed { step: Step::Install, .. }), "unexpected: {err:?}");
        assert!(!dir.join("models/direct_missing_graph").exists());
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn fetch_and_merge_catalogs_deduplicates_and_tolerates_unreachable_source() {
        let make_files = |prefix: &str| vec![
            catalog::DirectFile {
                path: "manifest.json".into(),
                url: format!("{prefix}/manifest.json"),
                mirrors: vec![],
                bytes: 10,
                sha256: "a".repeat(64),
            },
            catalog::DirectFile {
                path: "m.onnx".into(),
                url: format!("{prefix}/m.onnx"),
                mirrors: vec![],
                bytes: 20,
                sha256: "b".repeat(64),
            },
            catalog::DirectFile {
                path: "LICENSE".into(),
                url: format!("{prefix}/LICENSE"),
                mirrors: vec![],
                bytes: 5,
                sha256: "c".repeat(64),
            },
        ];
        let mut r1 = direct_recipe_for("alpha", make_files("http://127.0.0.1/a"));
        r1.display_name = "Alpha Primary".into();
        let mut r1_dup = direct_recipe_for("ALPHA", make_files("http://127.0.0.1/a2"));
        r1_dup.display_name = "Alpha Duplicate".into();
        let r_builtin = direct_recipe_for("sleepfm", make_files("http://127.0.0.1/s"));
        let r2 = direct_recipe_for("beta", make_files("http://127.0.0.1/b"));

        let cat1 = serde_json::to_vec(&catalog::CatalogIndex {
            schema_version: catalog::CATALOG_SCHEMA_VERSION,
            catalog_name: "Cat 1".into(),
            updated_at: "2026-04-01T00:00:00Z".into(),
            models: vec![r1, r_builtin],
        }).unwrap();
        let cat2 = serde_json::to_vec(&catalog::CatalogIndex {
            schema_version: catalog::CATALOG_SCHEMA_VERSION,
            catalog_name: "Cat 2".into(),
            updated_at: "2026-04-01T00:00:00Z".into(),
            models: vec![r1_dup, r2],
        }).unwrap();
        let base_url = serve_routes(vec![
            ("/cat1.json".into(), 200, cat1),
            ("/cat2.json".into(), 200, cat2),
            ("/broken.json".into(), 500, b"err".to_vec()),
        ]);
        let urls = vec![
            format!("{base_url}/cat1.json"),
            format!("{base_url}/broken.json"),
            format!("{base_url}/cat2.json"),
        ];
        let (cached, warnings) = fetch_and_merge_catalogs(&urls, false);
        assert_eq!(cached.sources.len(), 2);
        assert_eq!(warnings.len(), 1);
        let ids: Vec<&str> = cached.models.iter().map(|m| m.id.as_str()).collect();
        assert_eq!(ids, vec!["alpha", "beta"]);
        assert_eq!(cached.models[0].display_name, "Alpha Primary");
    }

    #[test]
    fn direct_install_rejects_python_backend_manifest() {
        let py_manifest = r#"{"version":2,"name":"RemotePy","backend":{"Python":{"script":"predict.py"}},
            "input":{"sfreq_hz":100,"window_s":1,"hop_s":1,"pad_last":false,"patch":null,
            "resample":"Linear","normalize":"Off","clamp":null,"dtype":"F32","input_name":""},
            "groups":[{"name":"eeg","count":1,"select":{"Kinds":{"kinds":["Eeg"]}},"on_missing":"Error","input_name":""}],
            "stages":[],
            "output":{"kind":"Logits","dim":2,"labels":["a","b"],"output_name":"y"}}"#;
        let onnx = b"dummy-onnx";
        let lic = b"MIT";
        let base_url = serve_routes(vec![
            ("/manifest.json".into(), 200, py_manifest.as_bytes().to_vec()),
            ("/m.onnx".into(), 200, onnx.to_vec()),
            ("/LICENSE".into(), 200, lic.to_vec()),
        ]);
        let recipe = direct_recipe_for("remote_py_blocked", vec![
            catalog::DirectFile {
                path: "manifest.json".into(),
                url: format!("{base_url}/manifest.json"),
                mirrors: vec![],
                bytes: py_manifest.len() as u64,
                sha256: catalog::sha256_hex(py_manifest.as_bytes()),
            },
            catalog::DirectFile {
                path: "m.onnx".into(),
                url: format!("{base_url}/m.onnx"),
                mirrors: vec![],
                bytes: onnx.len() as u64,
                sha256: catalog::sha256_hex(onnx),
            },
            catalog::DirectFile {
                path: "LICENSE".into(),
                url: format!("{base_url}/LICENSE"),
                mirrors: vec![],
                bytes: lic.len() as u64,
                sha256: catalog::sha256_hex(lic),
            },
        ]);
        let dir = std::env::temp_dir().join(format!("phasic-direct-nopy-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let env = DirectEnv { models_dir: dir.join("models"), consented_at: None, https_only: false };
        let p = InstallProgress::new_direct();
        let err = install_direct(&recipe, &env, &p, &|| {}).unwrap_err();
        assert!(matches!(err, InstallError::Failed { step: Step::Install, .. }), "unexpected: {err:?}");
        assert!(!dir.join("models/remote_py_blocked").exists());
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn import_folder_validates_local_python_model() {
        let py_manifest = r#"{"version":2,"name":"LocalPy","backend":{"Python":{"script":"predict.py"}},
            "input":{"sfreq_hz":100,"window_s":1,"hop_s":1,"pad_last":false,"patch":null,
            "resample":"Linear","normalize":"Off","clamp":null,"dtype":"F32","input_name":""},
            "groups":[{"name":"eeg","count":1,"select":{"Kinds":{"kinds":["Eeg"]}},"on_missing":"Error","input_name":""}],
            "stages":[],
            "output":{"kind":"Logits","dim":2,"labels":["a","b"],"output_name":"y"}}"#;
        let base = std::env::temp_dir().join(format!("phasic-import-py-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&base);
        let src = base.join("src/my_py_model");
        let dest = base.join("models");
        std::fs::create_dir_all(&src).unwrap();
        std::fs::write(src.join("manifest.json"), py_manifest).unwrap();

        // Missing predict.py must fail.
        assert!(import_folder_into(&src, &dest, false).is_err());

        // Present predict.py succeeds.
        std::fs::write(src.join("predict.py"), "print('ok')\n").unwrap();
        let installed = import_folder_into(&src, &dest, false).expect("local Python model import");
        assert!(installed.is_file());
        assert!(dest.join("my_py_model/predict.py").is_file());
        let _ = std::fs::remove_dir_all(&base);
    }

    #[test]
    fn direct_install_resumes_partial_download_with_http_206() {
        let manifest = MANIFEST.as_bytes().to_vec();
        let onnx: Vec<u8> = (0..16_384).map(|i| (i % 251) as u8).collect();
        let lic = b"MIT License".to_vec();
        let split_at = 4096usize;

        let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        let m_srv = manifest.clone();
        let o_srv = onnx.clone();
        let l_srv = lic.clone();
        let onnx_hits = Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let onnx_hits_srv = Arc::clone(&onnx_hits);
        let saw_range = Arc::new(AtomicBool::new(false));
        let saw_range_srv = Arc::clone(&saw_range);

        std::thread::spawn(move || {
            use std::io::{BufRead, Write};
            for stream in listener.incoming().flatten() {
                let mut reader = std::io::BufReader::new(stream.try_clone().unwrap());
                let mut req_line = String::new();
                if reader.read_line(&mut req_line).is_err() {
                    continue;
                }
                let path = req_line.split_whitespace().nth(1).unwrap_or("").to_string();
                let mut range_start: Option<usize> = None;
                loop {
                    let mut h = String::new();
                    if reader.read_line(&mut h).unwrap_or(0) == 0 || h == "\r\n" || h == "\n" {
                        break;
                    }
                    let low = h.to_ascii_lowercase();
                    if let Some(rest) = low.strip_prefix("range: bytes=") {
                        if let Some(s) = rest.trim().strip_suffix('-') {
                            range_start = s.parse::<usize>().ok();
                        }
                    }
                }
                let mut stream = stream;
                match path.as_str() {
                    "/manifest.json" => {
                        let hdr = format!(
                            "HTTP/1.1 200 OK\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                            m_srv.len()
                        );
                        let _ = stream.write_all(hdr.as_bytes());
                        let _ = stream.write_all(&m_srv);
                    }
                    "/LICENSE" => {
                        let hdr = format!(
                            "HTTP/1.1 200 OK\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                            l_srv.len()
                        );
                        let _ = stream.write_all(hdr.as_bytes());
                        let _ = stream.write_all(&l_srv);
                    }
                    "/m.onnx" => {
                        let hit = onnx_hits_srv.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                        if hit == 0 {
                            // Claim full Content-Length, send only `split_at` bytes, then drop TCP.
                            let hdr = format!(
                                "HTTP/1.1 200 OK\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                                o_srv.len()
                            );
                            let _ = stream.write_all(hdr.as_bytes());
                            let _ = stream.write_all(&o_srv[..split_at]);
                            let _ = stream.flush();
                        } else if let Some(start) = range_start {
                            saw_range_srv.store(true, std::sync::atomic::Ordering::Relaxed);
                            let slice = &o_srv[start..];
                            let end = o_srv.len() - 1;
                            let hdr = format!(
                                "HTTP/1.1 206 Partial Content\r\nContent-Range: bytes {start}-{end}/{}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                                o_srv.len(),
                                slice.len()
                            );
                            let _ = stream.write_all(hdr.as_bytes());
                            let _ = stream.write_all(slice);
                        } else {
                            let hdr = format!(
                                "HTTP/1.1 200 OK\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                                o_srv.len()
                            );
                            let _ = stream.write_all(hdr.as_bytes());
                            let _ = stream.write_all(&o_srv);
                        }
                    }
                    _ => {
                        let _ = stream.write_all(b"HTTP/1.1 404 Not Found\r\nContent-Length: 0\r\nConnection: close\r\n\r\n");
                    }
                }
            }
        });

        let base_url = format!("http://{addr}");
        let recipe = direct_recipe_for("direct_resume_ok", vec![
            catalog::DirectFile {
                path: "manifest.json".into(),
                url: format!("{base_url}/manifest.json"),
                mirrors: vec![],
                bytes: manifest.len() as u64,
                sha256: catalog::sha256_hex(&manifest),
            },
            catalog::DirectFile {
                path: "m.onnx".into(),
                url: format!("{base_url}/m.onnx"),
                mirrors: vec![],
                bytes: onnx.len() as u64,
                sha256: catalog::sha256_hex(&onnx),
            },
            catalog::DirectFile {
                path: "LICENSE".into(),
                url: format!("{base_url}/LICENSE"),
                mirrors: vec![],
                bytes: lic.len() as u64,
                sha256: catalog::sha256_hex(&lic),
            },
        ]);

        let dir = std::env::temp_dir().join(format!("phasic-direct-resume-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let models_dir = dir.join("models");
        let env = DirectEnv { models_dir: models_dir.clone(), consented_at: None, https_only: false };

        // First attempt drops mid-stream and must preserve the `.resume-<id>` staging dir.
        let p1 = InstallProgress::new_direct();
        let err = install_direct(&recipe, &env, &p1, &|| {}).unwrap_err();
        assert!(matches!(err, InstallError::Failed { step: Step::Download, .. }), "unexpected: {err:?}");
        let resume_dir = models_dir.join(".resume-direct_resume_ok");
        assert!(resume_dir.is_dir(), "expected partial resume dir to be preserved");
        let part_len = std::fs::metadata(resume_dir.join("m.onnx.part")).unwrap().len();
        assert_eq!(part_len, split_at as u64);

        // Second attempt must send HTTP Range, finish via 206, verify SHA-256, and clean `.resume-*`.
        let p2 = InstallProgress::new_direct();
        let installed = install_direct(&recipe, &env, &p2, &|| {}).expect("resumed install should succeed");
        assert!(saw_range.load(std::sync::atomic::Ordering::Relaxed), "expected HTTP Range request on resume");
        assert!(installed.is_file());
        assert_eq!(std::fs::read(models_dir.join("direct_resume_ok/m.onnx")).unwrap(), onnx);
        assert!(!resume_dir.exists(), "resume staging dir should be removed after swap");
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn direct_update_available_and_verify_integrity_detect_changes_and_tampering() {
        let onnx = b"onnx-payload-v1".to_vec();
        let lic = b"MIT".to_vec();
        let manifest = MANIFEST.as_bytes().to_vec();
        let base_url = serve_routes(vec![
            ("/manifest.json".into(), 200, manifest.clone()),
            ("/m.onnx".into(), 200, onnx.clone()),
            ("/LICENSE".into(), 200, lic.clone()),
        ]);
        let recipe_v1 = direct_recipe_for("direct_verify_test", vec![
            catalog::DirectFile {
                path: "manifest.json".into(),
                url: format!("{base_url}/manifest.json"),
                mirrors: vec![],
                bytes: manifest.len() as u64,
                sha256: catalog::sha256_hex(&manifest),
            },
            catalog::DirectFile {
                path: "m.onnx".into(),
                url: format!("{base_url}/m.onnx"),
                mirrors: vec![],
                bytes: onnx.len() as u64,
                sha256: catalog::sha256_hex(&onnx),
            },
            catalog::DirectFile {
                path: "LICENSE".into(),
                url: format!("{base_url}/LICENSE"),
                mirrors: vec![],
                bytes: lic.len() as u64,
                sha256: catalog::sha256_hex(&lic),
            },
        ]);

        let dir = std::env::temp_dir().join(format!("phasic-direct-verify-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let models_dir = dir.join("models");
        let env = DirectEnv { models_dir: models_dir.clone(), consented_at: None, https_only: false };
        let p = InstallProgress::new_direct();
        let manifest_path = install_direct(&recipe_v1, &env, &p, &|| {}).expect("install v1");
        let model_dir = manifest_path.parent().unwrap();

        // Matching catalog entry: no update available, integrity check passes.
        assert!(!direct_update_available(&recipe_v1, &manifest_path));
        verify_installed_direct(&recipe_v1, &manifest_path).expect("clean bundle should verify");

        // Changed version or changed file digest: update available.
        let mut recipe_v2 = recipe_v1.clone();
        recipe_v2.version = "2.0.0".into();
        assert!(direct_update_available(&recipe_v2, &manifest_path));

        let mut recipe_new_hash = recipe_v1.clone();
        recipe_new_hash.files[1].sha256 = "e".repeat(64);
        assert!(direct_update_available(&recipe_new_hash, &manifest_path));

        // Mutating a byte in m.onnx must fail integrity verification.
        std::fs::write(model_dir.join("m.onnx"), b"onnx-payload-XX").unwrap();
        assert!(verify_installed_direct(&recipe_v1, &manifest_path).is_err());

        // Removing LICENSE must fail integrity verification.
        std::fs::write(model_dir.join("m.onnx"), &onnx).unwrap();
        std::fs::remove_file(model_dir.join("LICENSE")).unwrap();
        assert!(verify_installed_direct(&recipe_v1, &manifest_path).is_err());

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn publish_hf_model_dry_run_parses_as_rust_catalog_index() {
        let dir = std::env::temp_dir().join(format!("phasic-pub-dryrun-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let bundle = dir.join("my_model");
        std::fs::create_dir_all(&bundle).unwrap();
        std::fs::write(bundle.join("manifest.json"), MANIFEST).unwrap();
        std::fs::write(bundle.join("m.onnx"), b"fake-onnx-bytes").unwrap();
        std::fs::write(bundle.join("LICENSE"), b"MIT License\n").unwrap();

        let py = if cfg!(windows) { "python" } else { "python3" };
        let script = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("scripts/publish_hf_model.py");
        let out = std::process::Command::new(py)
            .arg("-B")
            .arg(&script)
            .arg(&bundle)
            .args([
                "--org", "testorg",
                "--id", "my_model",
                "--license-name", "MIT",
                "--category", "Sleep",
                "--dry-run",
            ])
            .output()
            .expect("run publish_hf_model.py --dry-run");
        assert!(
            out.status.success(),
            "publish_hf_model.py failed: {}",
            String::from_utf8_lossy(&out.stderr)
        );
        let stdout = String::from_utf8(out.stdout).expect("utf-8 catalog json");
        let index = catalog::CatalogIndex::from_json_str(&stdout, true)
            .expect("Rust CatalogIndex must parse publish_hf_model.py --dry-run output");
        assert_eq!(index.models.len(), 1);
        assert_eq!(index.models[0].id, "my_model");
        assert_eq!(index.models[0].files.len(), 3);

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn package_chbmit_and_publish_dry_run_validates_catalog() {
        let root = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
        let chbmit_onnx = root.join("models/chbmit/classifier.onnx");
        if !chbmit_onnx.is_file() {
            eprintln!("SKIP package_chbmit_and_publish_dry_run_validates_catalog: models/chbmit/classifier.onnx absent");
            return;
        }
        let dir = std::env::temp_dir().join(format!("phasic-biot-pkg-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let py = if cfg!(windows) { "python" } else { "python3" };

        let pkg_out = std::process::Command::new(py)
            .arg("-B")
            .arg(root.join("scripts/package_chbmit_bundle.py"))
            .args(["--out"])
            .arg(&dir)
            .output()
            .expect("run package_chbmit_bundle.py");
        assert!(
            pkg_out.status.success(),
            "package_chbmit_bundle.py failed: {}",
            String::from_utf8_lossy(&pkg_out.stderr)
        );
        assert!(dir.join("LICENSE").is_file());

        let pub_out = std::process::Command::new(py)
            .arg("-B")
            .arg(root.join("scripts/publish_hf_model.py"))
            .arg(&dir)
            .args([
                "--org", "phasicapp",
                "--id", "biot-chbmit",
                "--category", "Seizure",
                "--license-name", "MIT",
                "--dry-run",
            ])
            .output()
            .expect("run publish_hf_model.py --dry-run on BIOT");
        assert!(
            pub_out.status.success(),
            "publish_hf_model.py failed: {}",
            String::from_utf8_lossy(&pub_out.stderr)
        );
        let stdout = String::from_utf8(pub_out.stdout).expect("utf-8 catalog");
        let idx = catalog::CatalogIndex::from_json_str(&stdout, true)
            .expect("Rust CatalogIndex must accept packaged BIOT CHB-MIT bundle");
        assert_eq!(idx.models.len(), 1);
        assert_eq!(idx.models[0].id, "biot-chbmit");
        assert_eq!(idx.models[0].files.len(), 3);

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn extract_uv_zip_entry_handles_stored_deflate_and_rejects_traversal() {
        fn build_zip(name: &str, payload: &[u8], deflate: bool) -> Vec<u8> {
            let mut crc = flate2::Crc::new();
            crc.update(payload);
            let crc_val = crc.sum();
            let (method, comp): (u16, Vec<u8>) = if deflate {
                let mut enc = flate2::write::DeflateEncoder::new(Vec::new(), flate2::Compression::default());
                enc.write_all(payload).unwrap();
                (8, enc.finish().unwrap())
            } else {
                (0, payload.to_vec())
            };
            let name_bytes = name.as_bytes();
            let mut zip = Vec::new();
            zip.extend_from_slice(b"PK\x03\x04");
            zip.extend_from_slice(&20u16.to_le_bytes());
            zip.extend_from_slice(&0u16.to_le_bytes());
            zip.extend_from_slice(&method.to_le_bytes());
            zip.extend_from_slice(&0u32.to_le_bytes());
            zip.extend_from_slice(&crc_val.to_le_bytes());
            zip.extend_from_slice(&(comp.len() as u32).to_le_bytes());
            zip.extend_from_slice(&(payload.len() as u32).to_le_bytes());
            zip.extend_from_slice(&(name_bytes.len() as u16).to_le_bytes());
            zip.extend_from_slice(&0u16.to_le_bytes());
            zip.extend_from_slice(name_bytes);
            zip.extend_from_slice(&comp);

            let cd_offset = zip.len() as u32;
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
            zip.extend_from_slice(&0u32.to_le_bytes());
            zip.extend_from_slice(name_bytes);

            let cd_size = zip.len() as u32 - cd_offset;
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

        let dir = std::env::temp_dir().join(format!("phasic-uv-zip-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let payload = b"MZ-fake-uv-executable-payload";
        for (idx, deflate) in [false, true].into_iter().enumerate() {
            let zpath = dir.join(format!("uv-{idx}.zip"));
            let out = dir.join(format!("out-{idx}.exe"));
            std::fs::write(&zpath, build_zip("uv.exe", payload, deflate)).unwrap();
            extract_uv_zip_entry(&zpath, "uv.exe", &out, 4096).unwrap();
            assert_eq!(std::fs::read(&out).unwrap(), payload);
        }
        let evil = dir.join("evil.zip");
        std::fs::write(&evil, build_zip("../uv.exe", payload, false)).unwrap();
        assert!(extract_uv_zip_entry(&evil, "uv.exe", &dir.join("never.exe"), 4096).is_err());
        let _ = std::fs::remove_dir_all(&dir);
    }
}
