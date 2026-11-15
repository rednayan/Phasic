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

use std::io::{BufRead, Read, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU8, Ordering::Relaxed};
use std::sync::{Arc, Mutex};

use crate::infer::catalog::{self, InstallRecipe};

// ── progress ──────────────────────────────────────────────────────────────────────────────

/// The stages the user sees, in order.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub(crate) enum Step { Prepare, Tools, Download, Verify, Convert, Install }

impl Step {
    pub(crate) const ALL: [Step; 6] =
        [Step::Prepare, Step::Tools, Step::Download, Step::Verify, Step::Convert, Step::Install];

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

    /// The share of the whole bar each step owns.  Conversion dominates: it is a first-run
    /// package download (≈1.2 GB, cached afterwards) plus the export and its parity checks.
    fn span(self) -> (f32, f32) {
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
    step:   AtomicU8,
    /// Overall fraction 0..=1, as `f32` bits.
    frac:   AtomicU32,
    detail: Mutex<String>,
    cancel: AtomicBool,
}

impl InstallProgress {
    pub(crate) fn step(&self) -> Step     { Step::from_u8(self.step.load(Relaxed)) }
    pub(crate) fn fraction(&self) -> f32  { f32::from_bits(self.frac.load(Relaxed)) }
    pub(crate) fn detail(&self) -> String { self.detail.lock().map(|d| d.clone()).unwrap_or_default() }
    pub(crate) fn cancel(&self)           { self.cancel.store(true, Relaxed) }
    fn cancelled(&self) -> bool           { self.cancel.load(Relaxed) }

    /// Enter `step`, at `within` (0..=1) of its span, with a one-line detail.
    fn set(&self, step: Step, within: f32, detail: impl Into<String>) {
        let (a, b) = step.span();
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
    pub models_dir:  PathBuf,
    pub tools_dir:   PathBuf,
    /// Where to fetch the upstream source.  The recipe's own URL in production.
    pub tarball_url: String,
    /// `None` = find or fetch uv (production).
    pub runner:      Option<Runner>,
    /// When the user accepted the licence (Unix seconds) — set by the consent step, recorded
    /// in the installed manifest.  `None` for a permissive model, or no interactive consent.
    pub consented_at: Option<u64>,
}

impl Env {
    /// The real environment for `recipe`: the per-user dirs and the recipe's own URL.
    pub(crate) fn for_user(recipe: &InstallRecipe, consented_at: Option<u64>) -> Result<Env, InstallError> {
        let (Some(models_dir), Some(tools_dir)) = (crate::paths::user_models_dir(), crate::paths::tools_dir())
        else { return Err(fail(Step::Prepare, "this platform has no per-user data directory")) };
        Ok(Env { models_dir, tools_dir, tarball_url: recipe.upstream.tarball_url(), runner: None, consented_at })
    }
}

// ── the job ───────────────────────────────────────────────────────────────────────────────

/// A running install, owned by the UI.
pub(crate) struct InstallJob {
    pub recipe:   &'static InstallRecipe,
    pub progress: Arc<InstallProgress>,
    pub rx:       std::sync::mpsc::Receiver<Result<PathBuf, InstallError>>,
}

/// Start installing `recipe` off-thread.  The result is the installed `manifest.json`.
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
    InstallJob { recipe, progress, rx }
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
    let work = env.tools_dir.join("work").join(recipe.id);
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
        None                  => Runner::Uv(find_or_fetch_uv(&env.tools_dir, progress, tick, check)?),
    };

    // ── download ──
    check()?;
    progress.set(Step::Download, 0.0, "contacting GitHub");
    tick();
    let cache = env.tools_dir.join("cache");
    std::fs::create_dir_all(&cache).map_err(|e| fail(Step::Download, e.to_string()))?;
    let tarball = cache.join(format!("{}-{}.tar.gz", recipe.id, recipe.upstream.commit));
    if !tarball.is_file() {
        download(&env.tarball_url, &tarball, Step::Download, progress, tick, check)?;
    }

    // ── verify ──
    check()?;
    progress.set(Step::Verify, 0.0, "unpacking the pinned files");
    tick();
    let src = work.join("src");
    let verified = extract_pinned(recipe, &tarball, &src)
        .and_then(|()| verify_pinned(recipe, &src));
    if let Err(e) = verified {
        // A corrupt or changed download must not be reused on the next attempt.
        let _ = std::fs::remove_file(&tarball);
        return Err(fail(Step::Verify, e));
    }
    progress.set(Step::Verify, 1.0, format!("{} files match their pinned hashes", recipe.files.len()));
    tick();

    // ── convert ──
    check()?;
    let out = work.join("out");
    convert(recipe, &runner, env, work, &src, &out, progress, tick, check)?;

    // ── install ──
    check()?;
    progress.set(Step::Install, 0.0, "writing the model");
    tick();
    let manifest = finish(recipe, &src, &out, env.consented_at).map_err(|e| fail(Step::Install, e))?;
    let dest = env.models_dir.join(recipe.id);
    replace_dir(&out, &dest).map_err(|e| fail(Step::Install, format!("cannot install into {}: {e}", dest.display())))?;
    progress.set(Step::Install, 1.0, "installed");
    tick();
    Ok(dest.join(manifest.file_name().unwrap_or_default()))
}

// ── download ──────────────────────────────────────────────────────────────────────────────

fn agent() -> ureq::Agent {
    ureq::AgentBuilder::new()
        .timeout_connect(std::time::Duration::from_secs(20))
        .timeout_read(std::time::Duration::from_secs(60))
        .user_agent(concat!("phasic-model-installer/", env!("CARGO_PKG_VERSION")))
        .build()
}

/// Stream `url` to `dest` (via a `.part` file renamed on completion, so an interrupted
/// download is never mistaken for a finished one).
fn download(
    url:      &str,
    dest:     &Path,
    step:     Step,
    progress: &InstallProgress,
    tick:     &dyn Fn(),
    check:    &dyn Fn() -> Result<(), InstallError>,
) -> Result<(), InstallError> {
    let resp = agent().get(url).call().map_err(|e| fail(step, match e {
        ureq::Error::Status(code, _) => format!("the server answered {code} for {url}"),
        ureq::Error::Transport(t)    => format!("could not reach the server ({t}). Check the internet connection"),
    }))?;
    let total: Option<u64> = resp.header("Content-Length").and_then(|v| v.parse().ok());
    let part = dest.with_extension("part");
    let mut file = std::fs::File::create(&part).map_err(|e| fail(step, e.to_string()))?;
    let mut reader = resp.into_reader();
    let mut buf = vec![0u8; 1 << 16];
    let mut got: u64 = 0;
    let mut last_tick = std::time::Instant::now();
    loop {
        if let Err(e) = check() { drop(file); let _ = std::fs::remove_file(&part); return Err(e); }
        let n = reader.read(&mut buf).map_err(|e| fail(step, format!("the download was interrupted ({e})")))?;
        if n == 0 { break; }
        file.write_all(&buf[..n]).map_err(|e| fail(step, format!("cannot write the download ({e})")))?;
        got += n as u64;
        if last_tick.elapsed().as_millis() > 100 {
            let mb = got as f64 / 1e6;
            let (within, text) = match total {
                Some(t) if t > 0 => (got as f32 / t as f32, format!("{mb:.0} of {:.0} MB", t as f64 / 1e6)),
                _                => (0.5, format!("{mb:.0} MB")),
            };
            progress.set(step, within, text);
            tick();
            last_tick = std::time::Instant::now();
        }
    }
    file.flush().map_err(|e| fail(step, e.to_string()))?;
    drop(file);
    std::fs::rename(&part, dest).map_err(|e| fail(step, e.to_string()))
}

// ── extract + verify ──────────────────────────────────────────────────────────────────────

/// Unpack **only** the recipe's pinned files from the GitHub archive into `dest`, stripping
/// the archive's `<name>-<commit>/` wrapper.  Nothing else in the archive is ever written —
/// so no unverified upstream file can be imported or executed later.
fn extract_pinned(recipe: &InstallRecipe, tarball: &Path, dest: &Path) -> Result<(), String> {
    let f = std::fs::File::open(tarball).map_err(|e| e.to_string())?;
    let mut ar = tar::Archive::new(flate2::read::GzDecoder::new(f));
    let prefix = recipe.upstream.root_prefix();
    let entries = ar.entries().map_err(|e| format!("the download is not a valid archive ({e})"))?;
    for entry in entries {
        let mut entry = entry.map_err(|e| format!("the download is damaged ({e})"))?;
        if !entry.header().entry_type().is_file() { continue; }
        let path = entry.path().map_err(|e| e.to_string())?.to_string_lossy().replace('\\', "/");
        let Some(rel) = path.strip_prefix(&prefix) else { continue };
        if recipe.expected(rel).is_none() { continue; }
        // `rel` equals a pinned path, which `validate` proved is a safe relative path.
        let out = dest.join(rel);
        if let Some(parent) = out.parent() { std::fs::create_dir_all(parent).map_err(|e| e.to_string())?; }
        let mut bytes = Vec::new();
        entry.read_to_end(&mut bytes).map_err(|e| e.to_string())?;
        std::fs::write(&out, bytes).map_err(|e| e.to_string())?;
    }
    Ok(())
}

/// Every pinned file present and byte-identical to what the recipe expects.
fn verify_pinned(recipe: &InstallRecipe, src: &Path) -> Result<(), String> {
    for f in recipe.files {
        let bytes = std::fs::read(src.join(f.path))
            .map_err(|_| format!("{} is missing from the download", f.path))?;
        if catalog::sha256_hex(&bytes) != f.sha256 {
            return Err(format!("{} does not match its pinned hash — the download is damaged, \
                                or the authors' files changed. Nothing was installed", f.path));
        }
    }
    Ok(())
}

// ── uv ────────────────────────────────────────────────────────────────────────────────────

/// A uv we can use: one already on PATH (new enough), a previously fetched copy, or the
/// pinned release downloaded now and verified against its hash.
fn find_or_fetch_uv(
    tools:    &Path,
    progress: &InstallProgress,
    tick:     &dyn Fn(),
    check:    &dyn Fn() -> Result<(), InstallError>,
) -> Result<PathBuf, InstallError> {
    let exe = if cfg!(windows) { "uv.exe" } else { "uv" };
    let cached = tools.join("uv").join(exe);
    for candidate in [PathBuf::from(exe), cached.clone()] {
        if let Some(v) = uv_version(&candidate) {
            if v >= catalog::UV_MIN {
                progress.set(Step::Tools, 1.0, format!("using uv {}.{}.{}", v.0, v.1, v.2));
                tick();
                return Ok(candidate);
            }
        }
    }
    let Some((url, sha)) = catalog::uv_triple().and_then(catalog::uv_archive) else {
        return Err(fail(Step::Tools, "uv is needed to convert models and could not be found. \
                                      Install it from https://docs.astral.sh/uv/ and try again"));
    };
    progress.set(Step::Tools, 0.1, format!("downloading uv {}", catalog::UV_PIN));
    tick();
    let archive = tools.join(format!("uv-{}.tar.gz", catalog::UV_PIN));
    download(&url, &archive, Step::Tools, progress, tick, check)?;
    let bytes = std::fs::read(&archive).map_err(|e| fail(Step::Tools, e.to_string()))?;
    if catalog::sha256_hex(&bytes) != sha {
        let _ = std::fs::remove_file(&archive);
        return Err(fail(Step::Tools, "the uv download does not match its pinned hash"));
    }
    let mut ar = tar::Archive::new(flate2::read::GzDecoder::new(&bytes[..]));
    let mut found = false;
    for entry in ar.entries().map_err(|e| fail(Step::Tools, e.to_string()))? {
        let mut entry = entry.map_err(|e| fail(Step::Tools, e.to_string()))?;
        let is_uv = entry.path().ok().and_then(|p| p.file_name().map(|n| n == exe)).unwrap_or(false);
        if !is_uv { continue; }
        std::fs::create_dir_all(cached.parent().unwrap_or(tools)).map_err(|e| fail(Step::Tools, e.to_string()))?;
        let mut data = Vec::new();
        entry.read_to_end(&mut data).map_err(|e| fail(Step::Tools, e.to_string()))?;
        std::fs::write(&cached, data).map_err(|e| fail(Step::Tools, e.to_string()))?;
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let _ = std::fs::set_permissions(&cached, std::fs::Permissions::from_mode(0o755));
        }
        found = true;
        break;
    }
    let _ = std::fs::remove_file(&archive);
    if !found { return Err(fail(Step::Tools, "the uv download did not contain uv")); }
    progress.set(Step::Tools, 1.0, format!("uv {} ready", catalog::UV_PIN));
    tick();
    Ok(cached)
}

fn uv_version(uv: &Path) -> Option<(u32, u32, u32)> {
    let out = std::process::Command::new(uv).arg("--version").output().ok()?;
    if !out.status.success() { return None; }
    catalog::parse_uv_version(&String::from_utf8_lossy(&out.stdout))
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

    let mut cmd = match runner {
        Runner::Uv(uv) => {
            let mut c = std::process::Command::new(uv);
            c.args(["run", "--no-config", "--locked", "--script"]).arg(&script)
             .arg("--repo").arg(src).arg("--out").arg(out).arg("--json-progress")
             // Keep everything the conversion downloads in the tools dir, so "free conversion
             // tools" really frees it, and never touch the user's own Python setup.
             .env("UV_CACHE_DIR", env.tools_dir.join("uv-cache"))
             .env("UV_PYTHON_INSTALL_DIR", env.tools_dir.join("python"))
             .env("UV_PYTHON_PREFERENCE", "only-managed")
             .env("UV_NO_PROGRESS", "1");
            c
        }
        #[cfg(test)]
        Runner::Fake(p) => {
            let mut c = std::process::Command::new(p);
            c.arg(&script).arg(src).arg(out);
            c
        }
    };
    cmd.stdout(std::process::Stdio::piped()).stderr(log).stdin(std::process::Stdio::null());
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
            Ok(None)     => std::thread::sleep(std::time::Duration::from_millis(150)),
            Err(e)       => return Err(fail(Step::Convert, e.to_string())),
        }
    };
    let _ = reader.join();
    while let Ok(line) = rx.try_recv() {
        if let Some((frac, msg)) = parse_progress(&line) { progress.set(Step::Convert, frac, msg); }
    }
    check()?;
    if !status.success() {
        let tail = std::fs::read_to_string(&log_path).unwrap_or_default();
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

/// Stop the converter and everything it started.  On Unix it leads its own process group
/// (see `convert`), so signalling the group reaches uv's Python child too.
fn kill_tree(child: &mut std::process::Child) {
    #[cfg(unix)]
    {
        let _ = std::process::Command::new("kill")
            .args(["-KILL", "--", &format!("-{}", child.id())])
            .stdout(std::process::Stdio::null()).stderr(std::process::Stdio::null())
            .status();
    }
    let _ = child.kill();
    let _ = child.wait();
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
    serde_json::from_str::<crate::infer::ModelManifest>(&text)
        .map_err(|e| format!("the converted manifest is not a valid model ({e})"))?;
    std::fs::write(&path, text).map_err(|e| e.to_string())?;
    if let Ok(lic) = std::fs::read(src.join("LICENSE")) {
        std::fs::write(out.join("LICENSE"), lic).map_err(|e| e.to_string())?;
    }
    Ok(path)
}

/// Move `from` into place as `to`, replacing any previous install only once the new one is
/// fully in position.  Both live under the user dir, so the renames stay on one filesystem.
fn replace_dir(from: &Path, to: &Path) -> std::io::Result<()> {
    let old = to.with_extension("old");
    let _ = std::fs::remove_dir_all(&old);
    let had = to.exists();
    if had { std::fs::rename(to, &old)?; }
    if let Err(e) = std::fs::rename(from, to) {
        if had { let _ = std::fs::rename(&old, to); }
        return Err(e);
    }
    let _ = std::fs::remove_dir_all(&old);
    Ok(())
}

// ── management ────────────────────────────────────────────────────────────────────────────

/// Is `id` installed for this user?
pub(crate) fn installed(id: &str) -> bool {
    crate::paths::user_models_dir().is_some_and(|d| d.join(id).join("manifest.json").is_file())
}

/// Delete an installed model.  Only ever under the user model dir, and only a recipe id.
pub(crate) fn remove(id: &str) -> std::io::Result<()> {
    let Some(dir) = crate::paths::user_models_dir() else { return Ok(()) };
    if !catalog::is_safe_relative(id) || id.contains('/') { return Ok(()); }
    let target = dir.join(id);
    if target.exists() { std::fs::remove_dir_all(target)?; }
    Ok(())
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
        Some(d) if d.exists() => std::fs::remove_dir_all(d),
        _ => Ok(()),
    }
}

/// Copy an already-converted model folder (one with a `manifest.json`) into the user model
/// dir — the offline route.  Returns the installed manifest.
pub(crate) fn import_folder(src: &Path) -> Result<PathBuf, String> {
    let manifest = src.join("manifest.json");
    let text = std::fs::read_to_string(&manifest)
        .map_err(|_| format!("{} has no manifest.json", src.display()))?;
    serde_json::from_str::<crate::infer::ModelManifest>(&text)
        .map_err(|e| format!("manifest.json is not a valid model ({e})"))?;
    let name = src.file_name().and_then(|n| n.to_str()).ok_or("the folder has no name")?;
    let dir = crate::paths::user_models_dir().ok_or("this platform has no per-user data directory")?;
    let tmp = dir.join(format!(".import-{name}"));
    let _ = std::fs::remove_dir_all(&tmp);
    copy_dir(src, &tmp).map_err(|e| e.to_string())?;
    let dest = dir.join(name);
    replace_dir(&tmp, &dest).map_err(|e| e.to_string())?;
    Ok(dest.join("manifest.json"))
}

fn copy_dir(from: &Path, to: &Path) -> std::io::Result<()> {
    std::fs::create_dir_all(to)?;
    for e in std::fs::read_dir(from)? {
        let e = e?;
        let t = to.join(e.file_name());
        if e.file_type()?.is_dir() { copy_dir(&e.path(), &t)?; } else { std::fs::copy(e.path(), t)?; }
    }
    Ok(())
}

/// The terminal equivalent of the in-app install, for a converter saved at `script`.
/// Running it by hand skips the hash checks the app does, so the commit is pinned here too.
pub(crate) fn manual_command(recipe: &InstallRecipe, script: &Path, models: &Path) -> String {
    let name = recipe.upstream.repo.rsplit('/').next().unwrap_or(recipe.id);
    format!("# {display} — {licence}\n\
             git clone https://github.com/{repo} && git -C {name} checkout {commit}\n\
             uv run --locked --script \"{script}\" --repo {name} --out \"{out}\"",
            display = recipe.display_name, licence = recipe.licence.name,
            repo = recipe.upstream.repo, commit = recipe.upstream.commit,
            script = script.display(), out = models.join(recipe.id).display())
}

// ── the global job, for the UI ────────────────────────────────────────────────────────────

/// The one install in flight (or its last result), shared by every inference pane.  Global
/// for the same reason as the model recents: the pane is drawn inside an `egui_tiles`
/// behaviour with no route to `App`.
pub(crate) static JOB: Mutex<Option<InstallJob>> = Mutex::new(None);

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
                        tarball_url: url, runner: Some(Runner::Fake(conv)), consented_at: Some(1_700_000_000) };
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

    /// The real thing: network, uv, Python, PyTorch, the authors' files, parity checks.
    /// Minutes and ≈1.4 GB on a cold cache, so opt-in:
    ///   PHASIC_INSTALL_TEST_DIR=/some/scratch cargo test --features onnx -- --ignored real_sleepfm
    #[test]
    #[ignore = "network + ~1.4 GB; run explicitly"]
    fn real_sleepfm_install() {
        let base = PathBuf::from(std::env::var("PHASIC_INSTALL_TEST_DIR").expect("set PHASIC_INSTALL_TEST_DIR"));
        let env = Env { models_dir: base.join("models"), tools_dir: base.join("tools"),
                        tarball_url: catalog::SLEEPFM.upstream.tarball_url(), runner: None,
                        consented_at: None };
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
}
