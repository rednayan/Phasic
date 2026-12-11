//! Out-of-process Python runner with process-group cancellation, live stdout/stderr
//! streaming, temp mmap lifecycle management, and global shutdown hooks.

use std::collections::VecDeque;
use std::io::{BufRead, BufReader, Write};
use std::path::{Path, PathBuf};
use std::process::{Child, ChildStdin, Command, Stdio};
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, AtomicUsize, Ordering::Relaxed};
use std::sync::mpsc::Receiver;
use std::sync::{Arc, Mutex, Weak};
use std::time::{Duration, Instant};

use crate::io::{Annotation, ExportChannel, ExportData};
use crate::signal::ChannelKind;

use super::env::{find_uv, hide_console_window, PythonEnv};
use super::protocol::{
    parse_stdout_line, read_f32_mmap, write_f32_mmap, AnnotationItem, ChannelDesc,
    ModelRequestMeta, ScriptMode, ScriptRequest, ScriptResponse, StdoutEvent, PROTOCOL_VERSION,
};
use super::sdk::PHASIC_PY;

const MAX_LOG_LINES: usize = 2000;
const MAX_LOG_BYTES: usize = 256 * 1024;
static RUN_SEQ: AtomicU64 = AtomicU64::new(1);

// ── Process-group kill & global shutdown registry ─────────────────────────────────────────

/// Terminate `child` and every descendant process it spawned. On Unix `child` leads its
/// own process group (`process_group(0)`), so signalling `-pid` reaches Python children
/// spawned by `uv` too.
pub fn kill_process_tree(child: &mut Child) {
    #[cfg(unix)]
    {
        extern "C" {
            fn kill(pid: i32, sig: i32) -> i32;
        }
        const SIGKILL: i32 = 9;
        let pid = child.id();
        if pid > 0 && pid <= i32::MAX as u32 {
            // SAFETY: `child` leads its own process group (`process_group(0)`), and `pid`
            // is strictly positive, so `-(pid as i32) < 0` targets only that process group.
            unsafe {
                kill(-(pid as i32), SIGKILL);
            }
        }
    }
    #[cfg(windows)]
    {
        let mut cmd = Command::new("taskkill");
        hide_console_window(&mut cmd);
        let _ = cmd
            .args(["/PID", &child.id().to_string(), "/T", "/F"])
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .status();
    }
    let _ = child.kill();
    let _ = child.wait();
}

static ACTIVE_CANCELS: Mutex<Vec<Weak<AtomicBool>>> = Mutex::new(Vec::new());
static ACTIVE_COUNT: AtomicUsize = AtomicUsize::new(0);

struct ActiveRunGuard;
impl ActiveRunGuard {
    fn enter(cancel: &Arc<AtomicBool>) -> Self {
        ACTIVE_COUNT.fetch_add(1, Relaxed);
        if let Ok(mut list) = ACTIVE_CANCELS.lock() {
            list.retain(|w| w.strong_count() > 0);
            list.push(Arc::downgrade(cancel));
        }
        Self
    }
}
impl Drop for ActiveRunGuard {
    fn drop(&mut self) {
        ACTIVE_COUNT.fetch_sub(1, Relaxed);
    }
}

/// Signal every running Python script / Python model job to cancel on application exit
/// and wait briefly so child process trees are killed before the GUI exits.
pub fn shutdown_active_scripts() {
    if let Ok(mut list) = ACTIVE_CANCELS.lock() {
        for w in list.iter() {
            if let Some(flag) = w.upgrade() {
                flag.store(true, Relaxed);
            }
        }
        list.retain(|w| w.strong_count() > 0);
    }
    let deadline = Instant::now() + Duration::from_millis(800);
    while ACTIVE_COUNT.load(Relaxed) > 0 && Instant::now() < deadline {
        std::thread::sleep(Duration::from_millis(20));
    }
}

// ── Progress & error types ────────────────────────────────────────────────────────────────

pub struct ScriptProgress {
    frac:           AtomicU32,
    cancel:         Arc<AtomicBool>,
    script_started: AtomicBool,
    status:         Mutex<String>,
    logs:           Mutex<VecDeque<String>>,
    log_bytes:      Mutex<usize>,
}

impl Default for ScriptProgress {
    fn default() -> Self {
        Self::new()
    }
}

impl ScriptProgress {
    pub fn new() -> Self {
        Self::with_cancel(Arc::new(AtomicBool::new(false)))
    }

    pub fn with_cancel(cancel: Arc<AtomicBool>) -> Self {
        Self {
            frac:           AtomicU32::new(0.0f32.to_bits()),
            cancel,
            script_started: AtomicBool::new(false),
            status:         Mutex::new(String::new()),
            logs:           Mutex::new(VecDeque::new()),
            log_bytes:      Mutex::new(0),
        }
    }

    pub fn is_preparing(&self) -> bool {
        !self.script_started.load(Relaxed)
    }

    pub fn mark_running(&self) {
        self.script_started.store(true, Relaxed);
    }

    pub fn fraction(&self) -> f32 {
        f32::from_bits(self.frac.load(Relaxed))
    }

    pub fn status(&self) -> String {
        self.status.lock().map(|s| s.clone()).unwrap_or_default()
    }

    pub fn set(&self, frac: f32, msg: impl Into<String>) {
        self.frac.store(frac.clamp(0.0, 1.0).to_bits(), Relaxed);
        if let Ok(mut s) = self.status.lock() {
            *s = msg.into();
        }
    }

    pub fn push_log(&self, line: &str) {
        let Ok(mut q) = self.logs.lock() else { return };
        let Ok(mut bytes) = self.log_bytes.lock() else { return };
        let entry = line.to_string();
        *bytes += entry.len();
        q.push_back(entry);
        while q.len() > MAX_LOG_LINES || *bytes > MAX_LOG_BYTES {
            let Some(old) = q.pop_front() else { break };
            *bytes = bytes.saturating_sub(old.len());
        }
    }

    pub fn logs_snapshot(&self) -> Vec<String> {
        self.logs
            .lock()
            .map(|q| q.iter().cloned().collect())
            .unwrap_or_default()
    }

    pub fn cancel(&self) {
        self.cancel.store(true, Relaxed);
    }

    pub fn cancelled(&self) -> bool {
        self.cancel.load(Relaxed)
    }

    pub fn cancel_flag(&self) -> Arc<AtomicBool> {
        Arc::clone(&self.cancel)
    }
}

#[derive(Clone, Debug)]
pub struct ScriptRunOpts {
    pub script_path: PathBuf,
    pub env:         PythonEnv,
    pub working_dir: Option<PathBuf>,
    pub mode:        ScriptMode,
    pub timeout:     Option<Duration>,
    pub params:      serde_json::Value,
}

pub struct ScriptOutput {
    pub response:    ScriptResponse,
    pub annotations: Vec<Annotation>,
    pub derived:     Option<ExportData>,
    pub pred_values: Option<(Vec<usize>, Vec<f32>)>,
    pub logs:        Vec<String>,
    pub elapsed:     Duration,
}

impl std::fmt::Debug for ScriptOutput {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ScriptOutput")
            .field("ok", &self.response.ok)
            .field("annotations", &self.annotations.len())
            .field("has_derived", &self.derived.is_some())
            .field("elapsed", &self.elapsed)
            .finish()
    }
}

#[derive(Clone, Debug)]
pub enum ScriptError {
    Cancelled,
    Launch(String),
    Failed {
        code:    Option<i32>,
        message: String,
        logs:    Vec<String>,
    },
    Protocol(String),
}

impl std::fmt::Display for ScriptError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Cancelled => write!(f, "Cancelled."),
            Self::Launch(msg) => write!(f, "Could not start Python: {msg}"),
            Self::Failed { code: Some(c), message, .. } => {
                write!(f, "Script failed (exit {c}): {message}")
            }
            Self::Failed { code: None, message, .. } => write!(f, "Script failed: {message}"),
            Self::Protocol(msg) => write!(f, "Invalid script response: {msg}"),
        }
    }
}

impl std::error::Error for ScriptError {}

struct DirGuard(Option<PathBuf>);
impl Drop for DirGuard {
    fn drop(&mut self) {
        if let Some(p) = self.0.take() {
            let _ = std::fs::remove_dir_all(p);
        }
    }
}

enum PipeMsg {
    Stdout(String),
    Stderr(String),
}

/// Optional recording-level context forwarded in [`ScriptRequest`].
#[derive(Clone, Debug, Default)]
pub struct RequestMeta<'a> {
    pub source_file:  Option<&'a str>,
    pub source_path:  Option<&'a str>,
    pub bad_channels: Vec<String>,
    pub reference:    String,
}

fn inject_sdk(sdk_dir: &Path, cmd: &mut Command) -> Result<(), ScriptError> {
    std::fs::write(sdk_dir.join("phasic.py"), PHASIC_PY)
        .map_err(|e| ScriptError::Launch(format!("cannot write bundled phasic.py: {e}")))?;
    let mut paths = vec![sdk_dir.to_path_buf()];
    if let Some(existing) = std::env::var_os("PYTHONPATH") {
        paths.extend(std::env::split_paths(&existing));
    }
    if let Ok(joined) = std::env::join_paths(paths) {
        cmd.env("PYTHONPATH", joined);
    }
    Ok(())
}

fn build_python_command(
    script_path: &Path,
    env:         &PythonEnv,
    working_dir: Option<&Path>,
    sdk_dir:     &Path,
    serve:       bool,
) -> Result<Command, ScriptError> {
    let mut cmd = match env {
        PythonEnv::UvRun => {
            let Some(uv) = find_uv() else {
                return Err(ScriptError::Launch(
                    "uv not found — click \"Install uv\" in the Script toolbar or choose an existing Python executable.".into(),
                ));
            };
            let mut c = Command::new(uv);
            c.args(["run", "--no-config", "--script"])
                .arg(script_path)
                .env("UV_NO_PROGRESS", "1")
                .env("NO_COLOR", "1");
            if let Some(tools) = crate::paths::tools_dir() {
                if std::env::var_os("UV_CACHE_DIR").is_none() {
                    c.env("UV_CACHE_DIR", tools.join("uv-cache"));
                }
                if std::env::var_os("UV_PYTHON_INSTALL_DIR").is_none() {
                    c.env("UV_PYTHON_INSTALL_DIR", tools.join("python"));
                }
            }
            if std::env::var_os("UV_PYTHON_DOWNLOADS").is_none() {
                c.env("UV_PYTHON_DOWNLOADS", "automatic");
            }
            if serve {
                c.arg("--serve");
            }
            c
        }
        PythonEnv::Executable(py) => {
            let mut c = Command::new(py);
            c.arg("-u").arg(script_path);
            if serve {
                c.arg("--serve");
            }
            c
        }
    };

    if let Some(dir) = working_dir {
        cmd.current_dir(dir);
    }
    inject_sdk(sdk_dir, &mut cmd)?;
    cmd.env("PYTHONUTF8", "1")
        .env("PYTHONIOENCODING", "utf-8")
        .env("PHASIC_PROTOCOL", PROTOCOL_VERSION)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());
    if serve {
        cmd.env("PHASIC_SERVE", "1");
    }

    hide_console_window(&mut cmd);

    #[cfg(unix)]
    {
        use std::os::unix::process::CommandExt;
        cmd.process_group(0);
    }
    Ok(cmd)
}

fn finalize_response(
    out_dir:     &Path,
    response:    ScriptResponse,
    exit_code:   Option<i32>,
    logs:        Vec<String>,
    elapsed:     Duration,
) -> Result<ScriptOutput, ScriptError> {
    if response.protocol != PROTOCOL_VERSION {
        return Err(ScriptError::Protocol(format!(
            "unsupported protocol {:?} (expected {PROTOCOL_VERSION:?})",
            response.protocol
        )));
    }
    if !response.ok {
        return Err(ScriptError::Failed {
            code: exit_code,
            message: response
                .error
                .clone()
                .unwrap_or_else(|| "script reported ok=false".into()),
            logs,
        });
    }

    let out_anns: Vec<Annotation> = response
        .annotations
        .iter()
        .filter(|a| a.onset_s.is_finite() && a.duration_s.is_finite())
        .map(|a| Annotation {
            onset_s:    a.onset_s,
            duration_s: a.duration_s.max(0.0),
            text:       a.text.clone(),
        })
        .collect();

    let derived = if let Some(d) = &response.derived {
        if !d.sfreq_hz.is_finite() || d.sfreq_hz <= 0.0 {
            return Err(ScriptError::Protocol(format!(
                "derived.sfreq_hz must be finite and > 0 (got {})",
                d.sfreq_hz
            )));
        }
        let [n_ch, n_s] = d.shape;
        let expected = n_ch
            .checked_mul(n_s)
            .ok_or_else(|| ScriptError::Protocol("derived.shape overflows".into()))?;
        let flat = read_f32_mmap(out_dir, &d.file, expected).map_err(ScriptError::Protocol)?;
        let mut chs = Vec::with_capacity(n_ch);
        for c in 0..n_ch {
            let desc = d.channels.get(c);
            let name = desc
                .map(|x| x.name.clone())
                .filter(|s| !s.trim().is_empty())
                .unwrap_or_else(|| format!("Ch{}", c + 1));
            let unit = desc.map(|x| x.unit.clone()).unwrap_or_default();
            let kind_hint = desc.map(|x| x.kind.as_str()).unwrap_or("");
            let kind = ChannelKind::infer("", kind_hint, &name);
            let samples = flat[c * n_s..(c + 1) * n_s].to_vec();
            chs.push(ExportChannel {
                name,
                unit,
                kind,
                samples,
                bdf: None,
            });
        }
        Some(ExportData {
            channels:           chs,
            sfreq:              d.sfreq_hz,
            samples_per_record: 0,
            record_duration_s:  0.0,
            start:              None,
            n_samples:          n_s,
        })
    } else {
        None
    };

    let pred_values = if let Some(p) = &response.predictions {
        if let Some(rel) = &p.values_file {
            if p.shape.is_empty() {
                return Err(ScriptError::Protocol(
                    "predictions.values_file requires non-empty predictions.shape".into(),
                ));
            }
            let expected = p
                .shape
                .iter()
                .try_fold(1usize, |acc, &d| acc.checked_mul(d))
                .ok_or_else(|| ScriptError::Protocol("predictions.shape overflows".into()))?;
            let vals = read_f32_mmap(out_dir, rel, expected).map_err(ScriptError::Protocol)?;
            Some((p.shape.clone(), vals))
        } else {
            None
        }
    } else {
        None
    };

    Ok(ScriptOutput {
        response,
        annotations: out_anns,
        derived,
        pred_values,
        logs,
        elapsed,
    })
}

fn strip_ansi_csi(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    let mut chars = s.chars().peekable();
    while let Some(c) = chars.next() {
        if c == '\x1b' && chars.peek() == Some(&'[') {
            chars.next();
            for nc in chars.by_ref() {
                if ('@'..='~').contains(&nc) {
                    break;
                }
            }
            continue;
        }
        out.push(c);
    }
    out
}

fn parse_uv_stderr_status(line: &str) -> Option<(f32, String)> {
    let cleaned = strip_ansi_csi(line);
    let trimmed = cleaned.trim();
    if trimmed.is_empty() {
        return None;
    }
    let trunc: String = if trimmed.chars().count() > 96 {
        format!("{}…", trimmed.chars().take(95).collect::<String>())
    } else {
        trimmed.to_string()
    };
    if trimmed.starts_with("Reading inline script metadata") {
        Some((0.08, "Reading script dependencies…".into()))
    } else if trimmed.starts_with("Using CPython") || trimmed.starts_with("Creating virtual environment") {
        Some((0.10, trunc))
    } else if trimmed.starts_with("Downloading ") {
        Some((0.12, trunc))
    } else if trimmed.starts_with("Resolved ") {
        Some((0.13, format!("{trunc} — downloading packages…")))
    } else if trimmed.starts_with("Built ") {
        Some((0.15, trunc))
    } else if trimmed.starts_with("Prepared ") {
        Some((0.17, format!("{trunc} — installing…")))
    } else if trimmed.starts_with("Audited ") || trimmed.starts_with("Uninstalled ") {
        Some((0.18, trunc))
    } else if trimmed.starts_with("Installed ") {
        Some((0.20, format!("{trunc} — starting script…")))
    } else {
        None
    }
}

/// Execute a Python script out-of-process against `signal_rows`, streaming progress/logs
/// and cleaning up the temporary mmap workspace on exit, crash, or cancel.
#[allow(clippy::too_many_arguments)]
pub fn run_script_blocking(
    signal_rows:   &[Option<&[f32]>],
    n_samples:     usize,
    sfreq_hz:      f32,
    time_offset_s: f64,
    meta:          RequestMeta<'_>,
    channels:      Vec<ChannelDesc>,
    annotations:   Vec<AnnotationItem>,
    model_meta:    Option<ModelRequestMeta>,
    opts:          &ScriptRunOpts,
    progress:      &ScriptProgress,
    tick:          &dyn Fn(),
) -> Result<ScriptOutput, ScriptError> {
    let started = Instant::now();
    let _active_guard = ActiveRunGuard::enter(&progress.cancel_flag());

    if progress.cancelled() {
        return Err(ScriptError::Cancelled);
    }

    let seq = RUN_SEQ.fetch_add(1, Relaxed);
    let work_dir = std::env::temp_dir().join(format!("phasic-script-{}-{seq}", std::process::id()));
    let out_dir = work_dir.join("out");
    std::fs::create_dir_all(&out_dir)
        .map_err(|e| ScriptError::Launch(format!("cannot create temp dir: {e}")))?;
    let _work_guard = DirGuard(Some(work_dir.clone()));

    progress.set(0.02, "Preparing signal mmap");
    tick();
    let signal_path = work_dir.join("signal.f32");
    write_f32_mmap(&signal_path, signal_rows, n_samples)
        .map_err(|e| ScriptError::Launch(format!("cannot write signal mmap: {e}")))?;

    let req = ScriptRequest {
        protocol: PROTOCOL_VERSION.to_string(),
        mode: opts.mode,
        signal_path: signal_path.to_string_lossy().into_owned(),
        dtype: "f32_le".to_string(),
        shape: [signal_rows.len(), n_samples],
        sfreq_hz,
        time_offset_s,
        source_file: meta.source_file.map(ToString::to_string),
        source_path: meta.source_path.map(ToString::to_string),
        bad_channels: meta.bad_channels,
        reference: meta.reference,
        out_dir: out_dir.to_string_lossy().into_owned(),
        channels,
        annotations,
        params: opts.params.clone(),
        model: model_meta,
    };
    let req_json = serde_json::to_string(&req)
        .map_err(|e| ScriptError::Launch(format!("cannot serialize request: {e}")))?;
    let req_path = work_dir.join("request.json");
    std::fs::write(&req_path, &req_json)
        .map_err(|e| ScriptError::Launch(format!("cannot write request.json: {e}")))?;

    let mut cmd = build_python_command(
        &opts.script_path,
        &opts.env,
        opts.working_dir.as_deref(),
        &work_dir,
        false,
    )?;
    cmd.env("PHASIC_REQUEST", &req_path)
        .env("PHASIC_OUT_DIR", &out_dir);

    let init_msg = if matches!(opts.env, PythonEnv::UvRun) {
        "Preparing Python environment (uv)…"
    } else {
        "Starting Python"
    };
    progress.set(0.05, init_msg);
    tick();
    let mut child = cmd
        .spawn()
        .map_err(|e| ScriptError::Launch(format!("failed to spawn {}: {e}", opts.env.label())))?;

    if let Some(mut stdin) = child.stdin.take() {
        let _ = stdin.write_all(req_json.as_bytes());
        let _ = stdin.write_all(b"\n");
    }

    let (tx, rx) = std::sync::mpsc::channel::<PipeMsg>();
    let tx_out = tx.clone();
    let stdout = child.stdout.take();
    let out_reader = std::thread::spawn(move || {
        if let Some(s) = stdout {
            for line in BufReader::new(s).lines().map_while(Result::ok) {
                if tx_out.send(PipeMsg::Stdout(line)).is_err() {
                    break;
                }
            }
        }
    });
    let stderr = child.stderr.take();
    let err_reader = std::thread::spawn(move || {
        if let Some(s) = stderr {
            for line in BufReader::new(s).lines().map_while(Result::ok) {
                if tx.send(PipeMsg::Stderr(line)).is_err() {
                    break;
                }
            }
        }
    });

    let is_uv = matches!(opts.env, PythonEnv::UvRun);
    let mut stdout_resp: Option<ScriptResponse> = None;
    let handle_msg = |msg: PipeMsg, stdout_resp: &mut Option<ScriptResponse>| {
        match msg {
            PipeMsg::Stdout(line) => match parse_stdout_line(&line) {
                StdoutEvent::Progress { frac, msg } => {
                    progress.mark_running();
                    progress.set(0.05 + 0.90 * frac, msg);
                    tick();
                }
                StdoutEvent::Log(msg) => {
                    progress.mark_running();
                    progress.push_log(&msg);
                    tick();
                }
                StdoutEvent::Response(r) => {
                    progress.mark_running();
                    *stdout_resp = Some(*r);
                }
                StdoutEvent::Raw(raw) => {
                    if !raw.is_empty() {
                        progress.push_log(&raw);
                        tick();
                    }
                }
            },
            PipeMsg::Stderr(line) => {
                if !line.is_empty() {
                    progress.push_log(&format!("[stderr] {line}"));
                    if is_uv && progress.is_preparing() {
                        if let Some((frac, status_msg)) = parse_uv_stderr_status(&line) {
                            progress.set(frac.max(progress.fraction()), status_msg);
                        }
                    }
                    tick();
                }
            }
        }
    };

    let status = loop {
        if progress.cancelled() {
            kill_process_tree(&mut child);
            drop(out_reader);
            drop(err_reader);
            return Err(ScriptError::Cancelled);
        }
        if let Some(limit) = opts.timeout {
            if started.elapsed() > limit {
                kill_process_tree(&mut child);
                drop(out_reader);
                drop(err_reader);
                return Err(ScriptError::Failed {
                    code: None,
                    message: format!("timed out after {:.0} s", limit.as_secs_f64()),
                    logs: progress.logs_snapshot(),
                });
            }
        }
        while let Ok(m) = rx.try_recv() {
            handle_msg(m, &mut stdout_resp);
        }
        match child.try_wait() {
            Ok(Some(st)) => break st,
            Ok(None) => std::thread::sleep(Duration::from_millis(40)),
            Err(e) => {
                kill_process_tree(&mut child);
                drop(out_reader);
                drop(err_reader);
                return Err(ScriptError::Failed {
                    code: None,
                    message: e.to_string(),
                    logs: progress.logs_snapshot(),
                });
            }
        }
    };

    let _ = out_reader.join();
    let _ = err_reader.join();
    while let Ok(m) = rx.try_recv() {
        handle_msg(m, &mut stdout_resp);
    }

    if progress.cancelled() {
        return Err(ScriptError::Cancelled);
    }

    let logs = progress.logs_snapshot();
    if !status.success() {
        let tail: Vec<&str> = logs
            .iter()
            .rev()
            .filter(|l| !l.trim().is_empty())
            .take(4)
            .map(String::as_str)
            .collect();
        let message = if tail.is_empty() {
            "script exited with an error".to_string()
        } else {
            tail.into_iter().rev().collect::<Vec<_>>().join(" | ")
        };
        return Err(ScriptError::Failed {
            code: status.code(),
            message,
            logs,
        });
    }

    let resp_path = out_dir.join("response.json");
    let response = if resp_path.is_file() {
        let text = std::fs::read_to_string(&resp_path)
            .map_err(|e| ScriptError::Protocol(format!("cannot read out/response.json: {e}")))?;
        serde_json::from_str::<ScriptResponse>(&text)
            .map_err(|e| ScriptError::Protocol(format!("invalid out/response.json: {e}")))?
    } else if let Some(r) = stdout_resp {
        r
    } else {
        return Err(ScriptError::Protocol(
            "script exited 0 without writing out/response.json or emitting a phasic-script/v1 JSON line".into(),
        ));
    };

    let out = finalize_response(&out_dir, response, status.code(), logs, started.elapsed())?;
    progress.set(1.0, "Done");
    tick();
    Ok(out)
}

/// Warm persistent Python worker (`--serve` / `phasic.serve(handler)`) that keeps Python
/// and loaded PyTorch weights resident across multiple recordings in a batch cohort.
pub struct PythonModelWorker {
    child:        Child,
    stdin:        Option<ChildStdin>,
    rx:           Receiver<PipeMsg>,
    _session_dir: DirGuard,
    alive:        bool,
}

impl PythonModelWorker {
    pub fn spawn(
        script_path: &Path,
        env:         &PythonEnv,
        working_dir: Option<&Path>,
    ) -> Result<Self, ScriptError> {
        let seq = RUN_SEQ.fetch_add(1, Relaxed);
        let session_dir = std::env::temp_dir().join(format!("phasic-worker-{}-{seq}", std::process::id()));
        std::fs::create_dir_all(&session_dir)
            .map_err(|e| ScriptError::Launch(format!("cannot create worker dir: {e}")))?;
        let guard = DirGuard(Some(session_dir.clone()));

        let mut cmd = build_python_command(script_path, env, working_dir, &session_dir, true)?;
        let mut child = cmd
            .spawn()
            .map_err(|e| ScriptError::Launch(format!("failed to spawn warm worker ({}): {e}", env.label())))?;
        let stdin = child.stdin.take();
        let (tx, rx) = std::sync::mpsc::channel::<PipeMsg>();
        let tx_out = tx.clone();
        let stdout = child.stdout.take();
        std::thread::spawn(move || {
            if let Some(s) = stdout {
                for line in BufReader::new(s).lines().map_while(Result::ok) {
                    if tx_out.send(PipeMsg::Stdout(line)).is_err() {
                        break;
                    }
                }
            }
        });
        let stderr = child.stderr.take();
        std::thread::spawn(move || {
            if let Some(s) = stderr {
                for line in BufReader::new(s).lines().map_while(Result::ok) {
                    if tx.send(PipeMsg::Stderr(line)).is_err() {
                        break;
                    }
                }
            }
        });

        Ok(Self {
            child,
            stdin,
            rx,
            _session_dir: guard,
            alive: true,
        })
    }

    pub fn is_alive(&self) -> bool {
        self.alive
    }

    #[allow(clippy::too_many_arguments)]
    pub fn run_one(
        &mut self,
        signal_rows:   &[Option<&[f32]>],
        n_samples:     usize,
        sfreq_hz:      f32,
        time_offset_s: f64,
        meta:          RequestMeta<'_>,
        channels:      Vec<ChannelDesc>,
        annotations:   Vec<AnnotationItem>,
        model_meta:    Option<ModelRequestMeta>,
        mode:          ScriptMode,
        params:        serde_json::Value,
        timeout:       Option<Duration>,
        progress:      &ScriptProgress,
        tick:          &dyn Fn(),
    ) -> Result<ScriptOutput, ScriptError> {
        let started = Instant::now();
        let _active_guard = ActiveRunGuard::enter(&progress.cancel_flag());
        if progress.cancelled() {
            return Err(ScriptError::Cancelled);
        }
        if !self.alive {
            return Err(ScriptError::Launch("warm Python worker is no longer running".into()));
        }

        let seq = RUN_SEQ.fetch_add(1, Relaxed);
        let work_dir = std::env::temp_dir().join(format!("phasic-req-{}-{seq}", std::process::id()));
        let out_dir = work_dir.join("out");
        std::fs::create_dir_all(&out_dir)
            .map_err(|e| ScriptError::Launch(format!("cannot create request dir: {e}")))?;
        let _work_guard = DirGuard(Some(work_dir.clone()));

        let signal_path = work_dir.join("signal.f32");
        write_f32_mmap(&signal_path, signal_rows, n_samples)
            .map_err(|e| ScriptError::Launch(format!("cannot write signal mmap: {e}")))?;

        let req = ScriptRequest {
            protocol: PROTOCOL_VERSION.to_string(),
            mode,
            signal_path: signal_path.to_string_lossy().into_owned(),
            dtype: "f32_le".to_string(),
            shape: [signal_rows.len(), n_samples],
            sfreq_hz,
            time_offset_s,
            source_file: meta.source_file.map(ToString::to_string),
            source_path: meta.source_path.map(ToString::to_string),
            bad_channels: meta.bad_channels,
            reference: meta.reference,
            out_dir: out_dir.to_string_lossy().into_owned(),
            channels,
            annotations,
            params,
            model: model_meta,
        };
        let req_json = serde_json::to_string(&req)
            .map_err(|e| ScriptError::Launch(format!("cannot serialize request: {e}")))?;

        let Some(stdin) = self.stdin.as_mut() else {
            self.alive = false;
            return Err(ScriptError::Launch("warm worker stdin closed".into()));
        };
        if let Err(e) = stdin.write_all(req_json.as_bytes()).and_then(|()| stdin.write_all(b"\n")).and_then(|()| stdin.flush()) {
            self.alive = false;
            return Err(ScriptError::Launch(format!("failed to send request to warm worker: {e}")));
        }

        let response = loop {
            if progress.cancelled() {
                self.alive = false;
                self.stdin = None;
                kill_process_tree(&mut self.child);
                return Err(ScriptError::Cancelled);
            }
            if let Some(limit) = timeout {
                if started.elapsed() > limit {
                    self.alive = false;
                    self.stdin = None;
                    kill_process_tree(&mut self.child);
                    return Err(ScriptError::Failed {
                        code: None,
                        message: format!("warm worker timed out after {:.0} s", limit.as_secs_f64()),
                        logs: progress.logs_snapshot(),
                    });
                }
            }
            match self.rx.recv_timeout(Duration::from_millis(40)) {
                Ok(PipeMsg::Stdout(line)) => match parse_stdout_line(&line) {
                    StdoutEvent::Progress { frac, msg } => {
                        progress.set(0.05 + 0.90 * frac, msg);
                        tick();
                    }
                    StdoutEvent::Log(msg) => {
                        progress.push_log(&msg);
                        tick();
                    }
                    StdoutEvent::Response(r) => break *r,
                    StdoutEvent::Raw(raw) => {
                        if !raw.is_empty() {
                            progress.push_log(&raw);
                            tick();
                        }
                    }
                },
                Ok(PipeMsg::Stderr(line)) => {
                    if !line.is_empty() {
                        progress.push_log(&format!("[stderr] {line}"));
                        tick();
                    }
                }
                Err(std::sync::mpsc::RecvTimeoutError::Timeout) => {
                    if let Ok(Some(st)) = self.child.try_wait() {
                        self.alive = false;
                        let logs = progress.logs_snapshot();
                        let tail = logs.last().cloned().unwrap_or_else(|| "warm worker exited unexpectedly".into());
                        return Err(ScriptError::Failed {
                            code: st.code(),
                            message: tail,
                            logs,
                        });
                    }
                }
                Err(std::sync::mpsc::RecvTimeoutError::Disconnected) => {
                    self.alive = false;
                    let logs = progress.logs_snapshot();
                    let code = self.child.try_wait().ok().flatten().and_then(|s| s.code());
                    return Err(ScriptError::Failed {
                        code,
                        message: logs.last().cloned().unwrap_or_else(|| "warm worker disconnected".into()),
                        logs,
                    });
                }
            }
        };

        let logs = progress.logs_snapshot();
        let out = finalize_response(&out_dir, response, Some(0), logs, started.elapsed())?;
        progress.set(1.0, "Done");
        tick();
        Ok(out)
    }
}

impl Drop for PythonModelWorker {
    fn drop(&mut self) {
        self.stdin = None;
        let deadline = Instant::now() + Duration::from_millis(80);
        while Instant::now() < deadline {
            if matches!(self.child.try_wait(), Ok(Some(_))) {
                return;
            }
            std::thread::sleep(Duration::from_millis(10));
        }
        kill_process_tree(&mut self.child);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn python_env() -> PythonEnv {
        PythonEnv::Executable(PathBuf::from(if cfg!(windows) { "python" } else { "python3" }))
    }

    #[test]
    fn runs_script_end_to_end_returning_annotations_predictions_derived_and_metrics() {
        let dir = std::env::temp_dir().join(format!("phasic-script-e2e-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let script = dir.join("ok_script.py");
        std::fs::write(
            &script,
            r#"import array, json, mmap, os, sys
req = json.load(sys.stdin)
print("stray library warning on stdout", flush=True)
print("stderr diagnostic line", file=sys.stderr, flush=True)
print(json.dumps({"type": "progress", "frac": 0.5, "msg": "halfway"}), flush=True)

n_ch, n_samp = req["shape"]
with open(req["signal_path"], "rb") as f:
    mm = mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ)
    view = memoryview(mm).cast("f")
    doubled = array.array("f", (view[i] * 2.0 for i in range(n_ch * n_samp)))
    view.release()
    mm.close()

if sys.byteorder != "little":
    doubled.byteswap()
with open(os.path.join(req["out_dir"], "derived.f32"), "wb") as f:
    doubled.tofile(f)

scores = array.array("f", [0.1, 0.9, 0.8, 0.2])
if sys.byteorder != "little":
    scores.byteswap()
with open(os.path.join(req["out_dir"], "scores.f32"), "wb") as f:
    scores.tofile(f)

resp = {
    "protocol": "phasic-script/v1",
    "ok": True,
    "summary": "All good",
    "annotations": [{"onset_s": 1.25, "duration_s": 0.5, "text": "spike"}],
    "predictions": {
        "name": "Demo",
        "labels": ["A", "B"],
        "kind": "Probs",
        "values_file": "scores.f32",
        "shape": [2, 2],
    },
    "derived": {
        "title": "Doubled",
        "sfreq_hz": req["sfreq_hz"],
        "file": "derived.f32",
        "shape": [n_ch, n_samp],
        "channels": [{"name": "Fp1_2x", "kind": "Eeg", "unit": "uV"}],
    },
    "metrics": [{"name": "Count", "value": "1", "channel": "Fp1"}],
}
with open(os.path.join(req["out_dir"], "response.json"), "w", encoding="utf-8") as f:
    json.dump(resp, f)
"#,
        )
        .unwrap();

        let ch0 = [1.0f32, -2.0, 3.0, 4.0];
        let progress = ScriptProgress::new();
        let opts = ScriptRunOpts {
            script_path: script,
            env: python_env(),
            working_dir: Some(dir.clone()),
            mode: ScriptMode::Script,
            timeout: Some(Duration::from_secs(15)),
            params: serde_json::json!({}),
        };
        let out = run_script_blocking(
            &[Some(&ch0[..])],
            4,
            100.0,
            0.0,
            RequestMeta { source_file: Some("test.edf"), ..Default::default() },
            vec![ChannelDesc {
                name: "Fp1".into(),
                kind: "Eeg".into(),
                unit: "uV".into(),
                valid: true,
                pos: None,
            }],
            vec![],
            None,
            &opts,
            &progress,
            &|| {},
        )
        .expect("script should succeed");

        assert_eq!(out.annotations.len(), 1);
        assert_eq!(out.annotations[0].text, "spike");
        let derived = out.derived.expect("derived channels");
        assert_eq!(derived.channels.len(), 1);
        assert_eq!(derived.channels[0].samples, vec![2.0, -4.0, 6.0, 8.0]);
        let (shape, vals) = out.pred_values.expect("pred values");
        assert_eq!(shape, vec![2, 2]);
        assert!((vals[1] - 0.9).abs() < 1e-6);
        assert!(out.logs.iter().any(|l| l.contains("stderr diagnostic line")));
        assert!(out.logs.iter().any(|l| l.contains("stray library warning")));
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn crashing_script_returns_failed_error_with_stderr_and_cleans_up() {
        let dir = std::env::temp_dir().join(format!("phasic-script-crash-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let script = dir.join("crash.py");
        std::fs::write(
            &script,
            "import sys\nprint('fatal boom', file=sys.stderr)\nsys.exit(2)\n",
        )
        .unwrap();

        let progress = ScriptProgress::new();
        let opts = ScriptRunOpts {
            script_path: script,
            env: python_env(),
            working_dir: None,
            mode: ScriptMode::Script,
            timeout: Some(Duration::from_secs(10)),
            params: serde_json::json!({}),
        };
        let err = run_script_blocking(
            &[],
            0,
            100.0,
            0.0,
            RequestMeta::default(),
            vec![],
            vec![],
            None,
            &opts,
            &progress,
            &|| {},
        )
        .unwrap_err();
        match err {
            ScriptError::Failed { code, message, .. } => {
                assert_eq!(code, Some(2));
                assert!(message.contains("fatal boom"), "got: {message}");
            }
            other => panic!("expected Failed, got {other:?}"),
        }
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn cancelling_running_script_kills_process_tree_promptly_and_cleans_up() {
        let dir = std::env::temp_dir().join(format!("phasic-script-cancel-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let script = dir.join("sleep.py");
        std::fs::write(&script, "import time\ntime.sleep(30)\n").unwrap();

        let progress = Arc::new(ScriptProgress::new());
        let p_cancel = Arc::clone(&progress);
        std::thread::spawn(move || {
            std::thread::sleep(Duration::from_millis(200));
            p_cancel.cancel();
        });

        let opts = ScriptRunOpts {
            script_path: script,
            env: python_env(),
            working_dir: None,
            mode: ScriptMode::Script,
            timeout: Some(Duration::from_secs(20)),
            params: serde_json::json!({}),
        };
        let t0 = Instant::now();
        let err = run_script_blocking(
            &[],
            0,
            100.0,
            0.0,
            RequestMeta::default(),
            vec![],
            vec![],
            None,
            &opts,
            &progress,
            &|| {},
        )
        .unwrap_err();
        assert!(matches!(err, ScriptError::Cancelled), "got {err:?}");
        assert!(t0.elapsed() < Duration::from_secs(5), "cancel took too long: {:?}", t0.elapsed());
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn phasic_sdk_helper_end_to_end_loader_and_actions() {
        let dir = std::env::temp_dir().join(format!("phasic-sdk-e2e-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let script = dir.join("sdk_loader.py");
        std::fs::write(
            &script,
            r#"import phasic
with phasic.open() as rec:
    assert rec.shape == (0, 0)
    rec.set_derived([[1.0, 2.0, 3.0], [-1.0, -2.0, -3.0]], 100.0, channels=["Fp1", "O1"], title="Loaded")
    rec.add_annotation(0.5, 0.25, "burst")
    rec.set_annotation_mode("replace")
    rec.set_predictions(["Rest", "Active"], values=[[0.2, 0.8], [0.9, 0.1]], kind="Probs", start_s=0.0, window_s=1.0, hop_s=1.0)
    rec.add_metric("Loaded", "2 ch")
    rec.flag_bad_channels(["O1"])
    rec.seek(0.5)
    rec.run_model("chbmit")
    rec.set_summary("SDK OK")
"#,
        )
        .unwrap();

        let progress = ScriptProgress::new();
        let opts = ScriptRunOpts {
            script_path: script,
            env: python_env(),
            working_dir: Some(dir.clone()),
            mode: ScriptMode::Script,
            timeout: Some(Duration::from_secs(15)),
            params: serde_json::json!({}),
        };
        let out = run_script_blocking(
            &[], 0, 0.0, 0.0, RequestMeta::default(), vec![], vec![], None, &opts, &progress, &|| {},
        )
        .expect("SDK loader should succeed");
        assert_eq!(out.response.summary.as_deref(), Some("SDK OK"));
        assert_eq!(out.response.annotation_mode, "replace");
        assert_eq!(out.response.flag_bad_channels, vec!["O1"]);
        assert_eq!(out.response.seek_s, Some(0.5));
        assert_eq!(out.response.run_model.as_deref(), Some("chbmit"));
        assert_eq!(out.derived.as_ref().unwrap().channels.len(), 2);
        assert_eq!(out.pred_values.as_ref().unwrap().0, vec![2, 2]);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn all_stdlib_templates_execute_cleanly_in_python3() {
        let dir = std::env::temp_dir().join(format!("phasic-tpls-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();

        let sig0: Vec<f32> = (0..500).map(|i| if (200..250).contains(&i) { 50.0 } else { 1.0 }).collect();
        let sig1: Vec<f32> = (0..500).map(|i| (i as f32 * 0.1).sin()).collect();
        let chs = vec![
            ChannelDesc { name: "Fp1".into(), kind: "Eeg".into(), unit: "uV".into(), valid: true, pos: None },
            ChannelDesc { name: "O1".into(), kind: "Eeg".into(), unit: "uV".into(), valid: true, pos: None },
        ];

        for idx in [0usize, 1, 2, 4] {
            let tpl = &super::super::templates::TEMPLATES[idx];
            let path = dir.join(tpl.filename);
            std::fs::write(&path, tpl.code).unwrap();
            let specs = super::super::params::parse_script_params(tpl.code);
            let params = super::super::params::params_to_json(
                &specs,
                &super::super::params::default_param_values(&specs),
            );
            let opts = ScriptRunOpts {
                script_path: path,
                env: python_env(),
                working_dir: Some(dir.clone()),
                mode: ScriptMode::Script,
                timeout: Some(Duration::from_secs(15)),
                params,
            };
            let progress = ScriptProgress::new();
            let out = if idx == 4 {
                run_script_blocking(&[], 0, 0.0, 0.0, RequestMeta::default(), vec![], vec![], None, &opts, &progress, &|| {})
            } else {
                run_script_blocking(
                    &[Some(&sig0[..]), Some(&sig1[..])],
                    500, 100.0, 0.0, RequestMeta::default(), chs.clone(), vec![], None, &opts, &progress, &|| {},
                )
            };
            assert!(out.is_ok(), "template {} failed: {:?}", tpl.filename, out.err());
        }
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn persistent_worker_reuses_single_python_pid_across_requests() {
        let dir = std::env::temp_dir().join(format!("phasic-warm-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let script = dir.join("warm.py");
        std::fs::write(
            &script,
            r#"import os, phasic
COUNTER = 0
def handle(rec):
    global COUNTER
    COUNTER += 1
    rec.add_metric("pid", os.getpid())
    rec.add_metric("call", COUNTER)
    rec.set_summary(f"call {COUNTER}")
phasic.serve(handle)
"#,
        )
        .unwrap();

        let mut worker = PythonModelWorker::spawn(&script, &python_env(), Some(&dir)).expect("spawn warm");
        let p1 = ScriptProgress::new();
        let o1 = worker.run_one(
            &[], 0, 100.0, 0.0, RequestMeta::default(), vec![], vec![], None,
            ScriptMode::Model, serde_json::json!({}), Some(Duration::from_secs(10)), &p1, &|| {},
        ).expect("call 1");
        let p2 = ScriptProgress::new();
        let o2 = worker.run_one(
            &[], 0, 100.0, 0.0, RequestMeta::default(), vec![], vec![], None,
            ScriptMode::Model, serde_json::json!({}), Some(Duration::from_secs(10)), &p2, &|| {},
        ).expect("call 2");

        assert_eq!(o1.response.metrics[0].value, o2.response.metrics[0].value, "PID must stay identical");
        assert_eq!(o1.response.metrics[1].value, "1");
        assert_eq!(o2.response.metrics[1].value, "2");
        drop(worker);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn parse_uv_stderr_status_tracks_uv_phases() {
        assert_eq!(
            parse_uv_stderr_status("Reading inline script metadata from `mne_preprocess.py`"),
            Some((0.08, "Reading script dependencies…".into()))
        );
        assert_eq!(
            parse_uv_stderr_status("\x1b[2mDownloading cpython-3.12.8-linux-x86_64\x1b[0m"),
            Some((0.12, "Downloading cpython-3.12.8-linux-x86_64".into()))
        );
        let (f_res, m_res) = parse_uv_stderr_status("Resolved 28 packages in 1.4s").unwrap();
        assert!((f_res - 0.13).abs() < 1e-6 && m_res.contains("downloading packages"));
        let (f_prep, m_prep) = parse_uv_stderr_status("Prepared 28 packages in 9.2s").unwrap();
        assert!((f_prep - 0.17).abs() < 1e-6 && m_prep.contains("installing"));
        let (f_inst, m_inst) = parse_uv_stderr_status("Installed 28 packages in 1.1s").unwrap();
        assert!((f_inst - 0.20).abs() < 1e-6 && m_inst.contains("starting script"));
        assert!(parse_uv_stderr_status("Traceback (most recent call last):").is_none());
        assert!(parse_uv_stderr_status("   ").is_none());
    }
}
