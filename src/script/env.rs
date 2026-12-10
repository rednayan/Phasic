//! Python environment discovery, probing, and persistence (`uv run` or user venv/conda/system Python).

use std::io::Read;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::time::{Duration, Instant};

#[derive(Clone, Debug, PartialEq, Eq, Default, serde::Serialize, serde::Deserialize)]
pub enum PythonEnv {
    /// Launch via `uv run --no-config --script <script>` (supports PEP 723 inline deps).
    #[default]
    UvRun,
    /// Launch via an explicit Python executable (existing venv, conda env, or system Python).
    Executable(PathBuf),
}

impl PythonEnv {
    pub fn label(&self) -> String {
        match self {
            Self::UvRun => "uv run (PEP 723)".to_string(),
            Self::Executable(p) => p.display().to_string(),
        }
    }

    pub fn short_label(&self) -> String {
        match self {
            Self::UvRun => "uv run".to_string(),
            Self::Executable(p) => {
                // Show parent env name + binary if under bin/ or Scripts/ (e.g. ".venv/python").
                let name = p.file_name().and_then(|s| s.to_str()).unwrap_or("python");
                let env_dir = p
                    .parent()
                    .and_then(|parent| {
                        let pn = parent.file_name()?.to_str()?;
                        if pn.eq_ignore_ascii_case("bin") || pn.eq_ignore_ascii_case("scripts") {
                            parent.parent()?.file_name()?.to_str()
                        } else {
                            Some(pn)
                        }
                    });
                match env_dir {
                    Some(d) if !d.is_empty() => format!("{d}/{name}"),
                    _ => name.to_string(),
                }
            }
        }
    }
}

#[derive(Clone, Debug, Default, serde::Serialize, serde::Deserialize)]
pub struct PythonEnvConfig {
    #[serde(default)]
    pub active: PythonEnv,
    #[serde(default)]
    pub saved_executables: Vec<PathBuf>,
}

pub fn load_env_config() -> PythonEnvConfig {
    let Some(path) = crate::paths::python_env_config_path() else {
        return default_env_config();
    };
    if let Ok(text) = std::fs::read_to_string(&path) {
        if let Ok(cfg) = serde_json::from_str::<PythonEnvConfig>(&text) {
            return cfg;
        }
    }
    default_env_config()
}

fn default_env_config() -> PythonEnvConfig {
    if find_uv().is_some() {
        return PythonEnvConfig::default();
    }
    for exe in if cfg!(windows) { ["python.exe", "python3.exe"] } else { ["python3", "python"] } {
        let p = PathBuf::from(exe);
        if probe_command(&p, &["--version"], Duration::from_secs(2)).is_ok() {
            return PythonEnvConfig {
                active: PythonEnv::Executable(p),
                saved_executables: Vec::new(),
            };
        }
    }
    PythonEnvConfig::default()
}

pub fn save_env_config(cfg: &PythonEnvConfig) -> std::io::Result<()> {
    let Some(path) = crate::paths::python_env_config_path() else {
        return Ok(());
    };
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent)?;
    }
    let text = serde_json::to_string_pretty(cfg)
        .map_err(|e| std::io::Error::new(std::io::ErrorKind::InvalidData, e))?
        + "\n";
    let mut part = path.as_os_str().to_os_string();
    part.push(format!(".part-{}", std::process::id()));
    let part = PathBuf::from(part);
    std::fs::write(&part, text)?;
    #[cfg(windows)]
    let _ = std::fs::remove_file(&path);
    std::fs::rename(&part, &path)?;
    Ok(())
}

/// Find a usable `uv` binary: first Phasic's cached installer copy, then `uv` on `PATH`.
pub fn find_uv() -> Option<PathBuf> {
    let exe = if cfg!(windows) { "uv.exe" } else { "uv" };
    if let Some(tools) = crate::paths::tools_dir() {
        let cached = tools.join("uv").join(exe);
        if cached.is_file() && probe_command(&cached, &["--version"], Duration::from_secs(3)).is_ok() {
            return Some(cached);
        }
    }
    let on_path = PathBuf::from(exe);
    probe_command(&on_path, &["--version"], Duration::from_secs(3))
        .ok()
        .map(|_| on_path)
}

/// Auto-discover available Python runners (`uv`, active venv/conda, system Python, saved paths).
pub fn detect_python_envs(saved: &[PathBuf]) -> Vec<(String, PythonEnv)> {
    let mut out: Vec<(String, PythonEnv)> = Vec::new();
    let mut seen: Vec<PythonEnv> = Vec::new();
    let mut push = |label: String, env: PythonEnv| {
        if !seen.contains(&env) {
            seen.push(env.clone());
            out.push((label, env));
        }
    };

    if find_uv().is_some() {
        push("uv run (PEP 723)".into(), PythonEnv::UvRun);
    } else {
        push("uv run (PEP 723 · not found on PATH)".into(), PythonEnv::UvRun);
    }

    for var in ["VIRTUAL_ENV", "CONDA_PREFIX"] {
        if let Some(root) = std::env::var_os(var).map(PathBuf::from) {
            let candidates = [
                root.join("bin").join("python"),
                root.join("Scripts").join("python.exe"),
                root.join("python.exe"),
            ];
            for c in candidates {
                if c.is_file() {
                    let lbl = format!("{var} ({})", c.display());
                    push(lbl, PythonEnv::Executable(c));
                    break;
                }
            }
        }
    }

    for p in saved {
        if p.is_file() || probe_command(p, &["--version"], Duration::from_secs(2)).is_ok() {
            push(p.display().to_string(), PythonEnv::Executable(p.clone()));
        }
    }

    for exe in if cfg!(windows) { ["python.exe", "python3.exe"] } else { ["python3", "python"] } {
        let p = PathBuf::from(exe);
        if probe_command(&p, &["--version"], Duration::from_secs(2)).is_ok() {
            push(format!("System {exe}"), PythonEnv::Executable(p));
        }
    }

    out
}

/// Run `--version` on `env` with a 5-second timeout and return the version banner.
pub fn probe_env(env: &PythonEnv) -> Result<String, String> {
    match env {
        PythonEnv::UvRun => {
            let Some(uv) = find_uv() else {
                return Err("uv not found (install from https://docs.astral.sh/uv/ or select a Python executable)".into());
            };
            probe_command(&uv, &["--version"], Duration::from_secs(5))
        }
        PythonEnv::Executable(p) => probe_command(p, &["--version"], Duration::from_secs(5)),
    }
}

/// Prevent Windows GUI builds (`windows_subsystem = "windows"`) from flashing a
/// console window when spawning background console-subsystem tools (`uv.exe`,
/// `python.exe`, `taskkill.exe`, `cmd.exe`).  `CREATE_NO_WINDOW` (`0x0800_0000`)
/// creates an invisible console that grandchildren (e.g. `python.exe` spawned by
/// `uv.exe`) inherit silently.
pub(crate) fn hide_console_window(cmd: &mut Command) {
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        const CREATE_NO_WINDOW: u32 = 0x0800_0000;
        cmd.creation_flags(CREATE_NO_WINDOW);
    }
    #[cfg(not(windows))]
    let _ = cmd;
}

fn probe_command(program: &Path, args: &[&str], timeout: Duration) -> Result<String, String> {
    let mut cmd = Command::new(program);
    hide_console_window(&mut cmd);
    cmd.args(args)
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());
    let mut child = cmd
        .spawn()
        .map_err(|e| format!("could not run {}: {e}", program.display()))?;
    let deadline = Instant::now() + timeout;
    loop {
        match child.try_wait() {
            Ok(Some(st)) => {
                let mut text = String::new();
                if let Some(mut s) = child.stdout.take() {
                    let _ = s.read_to_string(&mut text);
                }
                if text.trim().is_empty() {
                    if let Some(mut s) = child.stderr.take() {
                        let _ = s.read_to_string(&mut text);
                    }
                }
                let line = text.lines().next().unwrap_or("").trim().to_string();
                if st.success() {
                    return Ok(if line.is_empty() { "OK".into() } else { line });
                }
                return Err(format!("exited with {st}: {line}"));
            }
            Ok(None) if Instant::now() < deadline => {
                std::thread::sleep(Duration::from_millis(25));
            }
            Ok(None) => {
                let _ = child.kill();
                let _ = child.wait();
                return Err("timed out probing Python environment".into());
            }
            Err(e) => {
                let _ = child.kill();
                let _ = child.wait();
                return Err(e.to_string());
            }
        }
    }
}
