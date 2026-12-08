//! Out-of-process Python runner with process-group cancellation, live stdout/stderr
//! streaming, temp mmap lifecycle management, and global shutdown hooks.

use std::collections::VecDeque;
use std::io::{BufRead, BufReader, Write};
use std::path::PathBuf;
use std::process::{Child, Command, Stdio};
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, AtomicUsize, Ordering::Relaxed};
use std::sync::{Arc, Mutex, Weak};
use std::time::{Duration, Instant};

use crate::io::{Annotation, ExportChannel, ExportData};
use crate::signal::ChannelKind;

use super::env::{find_uv, PythonEnv};
use super::protocol::{
    parse_stdout_line, read_f32_mmap, write_f32_mmap, AnnotationItem, ChannelDesc,
    ModelRequestMeta, ScriptMode, ScriptRequest, ScriptResponse, StdoutEvent, PROTOCOL_VERSION,
};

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
        let _ = Command::new("taskkill")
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
    frac:      AtomicU32,
    cancel:    Arc<AtomicBool>,
    status:    Mutex<String>,
    logs:      Mutex<VecDeque<String>>,
    log_bytes: Mutex<usize>,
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
            frac:      AtomicU32::new(0.0f32.to_bits()),
            cancel,
            status:    Mutex::new(String::new()),
            logs:      Mutex::new(VecDeque::new()),
            log_bytes: Mutex::new(0),
        }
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

/// Execute a Python script out-of-process against `signal_rows`, streaming progress/logs
/// and cleaning up the temporary mmap workspace on exit, crash, or cancel.
#[allow(clippy::too_many_arguments)]
pub fn run_script_blocking(
    signal_rows:   &[Option<&[f32]>],
    n_samples:     usize,
    sfreq_hz:      f32,
    time_offset_s: f64,
    source_file:   Option<&str>,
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
        source_file: source_file.map(ToString::to_string),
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

    let mut cmd = match &opts.env {
        PythonEnv::UvRun => {
            let Some(uv) = find_uv() else {
                return Err(ScriptError::Launch(
                    "uv not found. Install uv (https://docs.astral.sh/uv/) or choose an existing Python executable.".into(),
                ));
            };
            let mut c = Command::new(uv);
            c.args(["run", "--no-config", "--script"])
                .arg(&opts.script_path)
                .env("UV_NO_PROGRESS", "1");
            c
        }
        PythonEnv::Executable(py) => {
            let mut c = Command::new(py);
            c.arg("-u").arg(&opts.script_path);
            c
        }
    };

    if let Some(dir) = &opts.working_dir {
        cmd.current_dir(dir);
    }
    cmd.env("PYTHONUTF8", "1")
        .env("PYTHONIOENCODING", "utf-8")
        .env("PHASIC_PROTOCOL", PROTOCOL_VERSION)
        .env("PHASIC_REQUEST", &req_path)
        .env("PHASIC_OUT_DIR", &out_dir)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());

    #[cfg(unix)]
    {
        use std::os::unix::process::CommandExt;
        cmd.process_group(0);
    }

    progress.set(0.05, "Starting Python");
    tick();
    let mut child = cmd
        .spawn()
        .map_err(|e| ScriptError::Launch(format!("failed to spawn {}: {e}", opts.env.label())))?;

    // Deliver request JSON on stdin and close immediately so `json.load(sys.stdin)` returns.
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

    let mut stdout_resp: Option<ScriptResponse> = None;
    let handle_msg = |msg: PipeMsg, stdout_resp: &mut Option<ScriptResponse>| {
        match msg {
            PipeMsg::Stdout(line) => match parse_stdout_line(&line) {
                StdoutEvent::Progress { frac, msg } => {
                    progress.set(0.05 + 0.90 * frac, msg);
                    tick();
                }
                StdoutEvent::Log(msg) => {
                    progress.push_log(&msg);
                    tick();
                }
                StdoutEvent::Response(r) => {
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

    // Prefer `out/response.json` so stray library prints on stdout never interfere.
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

    if response.protocol != PROTOCOL_VERSION {
        return Err(ScriptError::Protocol(format!(
            "unsupported protocol {:?} (expected {PROTOCOL_VERSION:?})",
            response.protocol
        )));
    }
    if !response.ok {
        return Err(ScriptError::Failed {
            code: status.code(),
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
        let flat = read_f32_mmap(&out_dir, &d.file, expected).map_err(ScriptError::Protocol)?;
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
            let vals = read_f32_mmap(&out_dir, rel, expected).map_err(ScriptError::Protocol)?;
            Some((p.shape.clone(), vals))
        } else {
            None
        }
    } else {
        None
    };

    progress.set(1.0, "Done");
    tick();
    Ok(ScriptOutput {
        response,
        annotations: out_anns,
        derived,
        pred_values,
        logs,
        elapsed: started.elapsed(),
    })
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
            Some("test.edf"),
            vec![ChannelDesc {
                name: "Fp1".into(),
                kind: "Eeg".into(),
                unit: "uV".into(),
                valid: true,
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
            None,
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
            None,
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
}
