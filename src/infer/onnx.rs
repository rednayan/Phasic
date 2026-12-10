//! ONNX model inference (behind the `onnx` cargo feature).
//!
//! A thin wrapper over the `ort` (ONNX Runtime) session: load a model, run an
//! [`crate::infer::Tensor`] through it, read the output back.  This is the runtime the
//! model-inference plan's tensorizer feeds — the `infer/` primitives build the tensor,
//! this executes the model.  All ONNX-Runtime linkage lives here so the rest of `infer/`
//! stays pure and dependency-free.

use anyhow::{bail, Context, Result};
use std::path::PathBuf;
use super::{Tensor, TensorData};

/// The ONNX Runtime shared-library filename on this platform.
fn runtime_lib_name() -> &'static str {
    #[cfg(target_os = "windows")] { "onnxruntime.dll" }
    #[cfg(target_os = "macos")]   { "libonnxruntime.dylib" }
    #[cfg(not(any(target_os = "windows", target_os = "macos")))] { "libonnxruntime.so" }
}

/// Every path [`locate_runtime`] considers, in order — **relative to the app itself**, so a
/// shipped build is self-contained (no system install, no env var, no `pip`): an explicit
/// `ORT_DYLIB_PATH` override; then next to the executable and the bundle layouts a packaged
/// app uses (`<exe>/`, `<exe>/runtime/`, `<exe>/../lib/`); then the vendored `runtime/` dir
/// under the app root so `cargo run/test` works with no setup.
///
/// That last one is resolved at run time by [`crate::paths::app_root`], not baked in at
/// build time: a compile-time path stops existing the moment the project is moved.
///
/// Kept separate from the search itself so [`ensure_runtime`] can *name* these in its error.
/// "Not found" is only actionable if the reader can see where the app actually looked.
fn runtime_candidates() -> Vec<PathBuf> {
    let name = runtime_lib_name();
    let mut out: Vec<PathBuf> = Vec::new();
    // The override names the library file itself; every root below is a directory.
    if let Some(p) = std::env::var_os("ORT_DYLIB_PATH") { out.push(PathBuf::from(p)); }
    let mut roots: Vec<PathBuf> = Vec::new();
    if let Ok(exe) = std::env::current_exe() {
        if let Some(dir) = exe.parent() {
            roots.push(dir.to_path_buf());          // beside the binary
            roots.push(dir.join("runtime"));        // <exe>/runtime/
            roots.push(dir.join("lib"));            // <exe>/lib/
            if let Some(up) = dir.parent() {
                roots.push(up.to_path_buf());       // <exe>/../
                roots.push(up.join("lib"));         // <exe>/../lib (unix bundles)
                roots.push(up.join("lib").join("phasic")); // <exe>/../lib/phasic (.deb AI bundle)
                roots.push(up.join("Frameworks"));  // macOS Contents/Frameworks
            }
        }
    }
    roots.push(crate::paths::runtime_dir());        // vendored copy under the app root
    out.extend(roots.into_iter().map(|r| r.join(name)));
    out
}

/// The first candidate that is an existing file on disk, if any.
fn locate_runtime() -> Option<PathBuf> {
    runtime_candidates().into_iter().find(|p| p.is_file())
}

/// Point `ort` at the app-bundled runtime the first time a model is loaded, and fail loudly
/// when there is none.  On Linux (`load-dynamic`), initializes `ort` via `ort::init_from`
/// without mutating process environment variables, and retries if the runtime is installed
/// later in the same session.  On Windows/macOS, `ort` links statically so this is a no-op.
#[cfg(target_os = "linux")]
fn ensure_runtime() -> Result<()> {
    static RESOLVED: std::sync::Mutex<Option<PathBuf>> = std::sync::Mutex::new(None);
    let mut guard = RESOLVED.lock().unwrap_or_else(|e| e.into_inner());
    if guard.is_some() {
        return Ok(());
    }
    if let Some(raw) = std::env::var_os("ORT_DYLIB_PATH") {
        let p = PathBuf::from(&raw);
        if !p.is_file() {
            bail!(
                "ORT_DYLIB_PATH is set to \"{}\", which is not an existing file.",
                p.display()
            );
        }
        ort::init_from(&p)
            .with_context(|| format!("loading ONNX Runtime from {}", p.display()))?
            .commit();
        *guard = Some(p);
        return Ok(());
    }
    if let Some(p) = locate_runtime() {
        ort::init_from(&p)
            .with_context(|| format!("loading ONNX Runtime from {}", p.display()))?
            .commit();
        *guard = Some(p);
        return Ok(());
    }
    let tried: String = runtime_candidates().iter().map(|p| format!("\n  {}", p.display())).collect();
    bail!("ONNX Runtime ({}) not found, so no model can be loaded.  Looked in:{}\n\
           Install it once with `./runtime/fetch.sh`, or point ORT_DYLIB_PATH at a copy.",
          runtime_lib_name(), tried);
}

#[cfg(not(target_os = "linux"))]
fn ensure_runtime() -> Result<()> {
    Ok(())
}

/// Whether an ONNX Runtime is installed, for tests that need a real session.
///
/// They skip themselves rather than fail: the library is gitignored and fetched by
/// `runtime/fetch.sh`, so a fresh clone has none, and an absent *dependency* is a setup gap
/// rather than a broken build.  The name is printed so a skip is never silent — a test that
/// quietly passes without running is worse than one that fails.
#[cfg(test)]
pub(crate) fn skip_without_runtime(test: &str) -> bool {
    if locate_runtime().is_some() { return false; }
    eprintln!("SKIP {test}: no ONNX Runtime — run ./runtime/fetch.sh to exercise it");
    true
}

/// User-selectable execution target for ONNX Runtime sessions.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub enum DevicePref {
    /// Try the platform's GPU/NPU execution provider first (CoreML on macOS, DirectML
    /// on Windows, CUDA on Linux) and fall back silently to CPU if unavailable.
    #[default]
    Auto,
    /// Force CPU execution even when a GPU execution provider is available.
    Cpu,
    /// Prefer GPU/NPU; fall back cleanly to CPU with an actionable warning note if
    /// GPU provider initialization fails.
    Gpu,
}

impl DevicePref {
    pub const fn label(self) -> &'static str {
        match self {
            Self::Auto => "Auto",
            Self::Cpu  => "CPU",
            Self::Gpu  => "GPU",
        }
    }

    pub const fn all() -> [Self; 3] {
        [Self::Auto, Self::Cpu, Self::Gpu]
    }
}

/// Runtime configuration applied when creating ONNX Runtime sessions.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct SessionConfig {
    #[serde(default)]
    pub device:        DevicePref,
    /// Intra-op CPU thread count (`None` = half the machine's logical cores, min 1).
    #[serde(default)]
    pub intra_threads: Option<usize>,
}

impl SessionConfig {
    /// Resolve `intra_threads` to a valid count in `1..=default_max_threads()`.
    pub fn resolved_threads(self) -> usize {
        let max_cores = default_max_threads();
        self.intra_threads
            .filter(|&n| n > 0)
            .map(|n| n.min(max_cores))
            .unwrap_or_else(default_intra_threads)
    }
}

/// Which execution provider actually registered on an [`OnnxModel`] session.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ActiveEp {
    Cpu,
    Cuda,
    CoreMl,
    DirectMl,
}

impl ActiveEp {
    pub const fn label(self) -> &'static str {
        match self {
            Self::Cpu      => "CPU",
            Self::Cuda     => "CUDA",
            Self::CoreMl   => "CoreML",
            Self::DirectMl => "DirectML",
        }
    }

    pub const fn ort_name(self) -> &'static str {
        match self {
            Self::Cpu      => "CPUExecutionProvider",
            Self::Cuda     => "CUDAExecutionProvider",
            Self::CoreMl   => "CoreMLExecutionProvider",
            Self::DirectMl => "DmlExecutionProvider",
        }
    }

    pub const fn is_gpu(self) -> bool {
        !matches!(self, Self::Cpu)
    }
}

/// Human-readable name of the native GPU execution provider on this OS.
pub const fn platform_gpu_label() -> &'static str {
    #[cfg(target_os = "macos")]   { "CoreML" }
    #[cfg(target_os = "windows")] { "DirectML" }
    #[cfg(target_os = "linux")]   { "CUDA" }
    #[cfg(not(any(target_os = "macos", target_os = "windows", target_os = "linux")))] { "GPU" }
}

/// Maximum sensible CPU intra-op thread count (logical core count, min 1).
pub fn default_max_threads() -> usize {
    std::thread::available_parallelism().map_or(1, |n| n.get().max(1))
}

/// Default intra-op CPU thread count: half the machine, leaving headroom for the UI.
pub fn default_intra_threads() -> usize {
    (default_max_threads() / 2).max(1)
}

fn session_config_path() -> Option<PathBuf> {
    crate::paths::user_dir().map(|d| d.join("infer-runtime.json"))
}

/// Load persisted inference runtime settings (`<user_dir>/infer-runtime.json`), falling
/// back to defaults if absent or unreadable.
pub fn load_session_config() -> SessionConfig {
    session_config_path()
        .map(|p| load_session_config_from(&p))
        .unwrap_or_default()
}

pub fn load_session_config_from(path: &std::path::Path) -> SessionConfig {
    std::fs::read_to_string(path)
        .ok()
        .and_then(|s| serde_json::from_str::<SessionConfig>(&s).ok())
        .unwrap_or_default()
}

/// Persist inference runtime settings to `<user_dir>/infer-runtime.json`.
pub fn save_session_config(cfg: &SessionConfig) -> std::io::Result<()> {
    let Some(path) = session_config_path() else {
        return Ok(());
    };
    save_session_config_to(&path, cfg)
}

pub fn save_session_config_to(path: &std::path::Path, cfg: &SessionConfig) -> std::io::Result<()> {
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent)?;
    }
    let text = serde_json::to_string_pretty(cfg)
        .map_err(|e| std::io::Error::new(std::io::ErrorKind::InvalidData, e))?;
    std::fs::write(path, text + "\n")
}

/// A loaded ONNX model ready to run.
pub struct OnnxModel {
    session:         ort::session::Session,
    active_ep:       ActiveEp,
    fallback_reason: Option<String>,
    intra_threads:   usize,
}

fn base_builder(threads: usize) -> Result<ort::session::builder::SessionBuilder> {
    ort::session::Session::builder()
        .context("creating ONNX session builder")?
        .with_intra_threads(threads)
        // The builder's error carries the builder itself back, so it is not an
        // `anyhow`-compatible error; flatten it to its message.
        .map_err(|e| anyhow::anyhow!("configuring ONNX session threading: {e}"))
}

#[cfg(any(target_os = "macos", target_os = "windows", target_os = "linux"))]
fn try_register_ep<E: ort::ep::ExecutionProvider>(
    ep:           E,
    kind:         ActiveEp,
    missing_hint: &str,
    threads:      usize,
) -> Result<(ort::session::builder::SessionBuilder, ActiveEp, Option<String>)> {
    match ep.is_available() {
        Ok(false) => Ok((base_builder(threads)?, ActiveEp::Cpu, Some(missing_hint.to_string()))),
        Err(e) => Ok((
            base_builder(threads)?,
            ActiveEp::Cpu,
            Some(format!("{} probe failed ({e}); fell back to CPU.", kind.label())),
        )),
        Ok(true) => {
            let mut builder = base_builder(threads)?;
            match ep.register(&mut builder) {
                Ok(()) => Ok((builder, kind, None)),
                Err(e) => Ok((
                    base_builder(threads)?,
                    ActiveEp::Cpu,
                    Some(format!("{} registration failed ({e}); fell back to CPU.", kind.label())),
                )),
            }
        }
    }
}

/// Build an ONNX Runtime session builder for `cfg`, attempting the platform's GPU EP
/// when requested and falling back cleanly to CPU if unavailable.
fn build_session_builder(
    cfg: SessionConfig,
) -> Result<(ort::session::builder::SessionBuilder, ActiveEp, Option<String>, usize)> {
    let threads = cfg.resolved_threads();
    if cfg.device == DevicePref::Cpu {
        return Ok((base_builder(threads)?, ActiveEp::Cpu, None, threads));
    }

    #[cfg(target_os = "macos")]
    let (builder, active_ep, fallback) = try_register_ep(
        ort::ep::CoreML::default(),
        ActiveEp::CoreMl,
        "CoreML execution provider is not available in this ONNX Runtime build; using CPU.",
        threads,
    )?;

    #[cfg(target_os = "windows")]
    let (builder, active_ep, fallback) = try_register_ep(
        ort::ep::DirectML::default(),
        ActiveEp::DirectMl,
        "DirectML execution provider is not available in this ONNX Runtime build; using CPU.",
        threads,
    )?;

    #[cfg(target_os = "linux")]
    let (builder, active_ep, fallback) = try_register_ep(
        ort::ep::CUDA::default(),
        ActiveEp::Cuda,
        "CUDA execution provider not present in loaded ONNX Runtime (run ./runtime/fetch.sh --cuda or set ORT_DYLIB_PATH); using CPU.",
        threads,
    )?;

    #[cfg(not(any(target_os = "macos", target_os = "windows", target_os = "linux")))]
    let (builder, active_ep, fallback) = (
        base_builder(threads)?,
        ActiveEp::Cpu,
        Some("No GPU execution provider is supported on this platform; using CPU.".to_string()),
    );

    Ok((builder, active_ep, fallback, threads))
}

/// One value bound to a named graph input.
///
/// A graph's inputs are not all the same type, and ONNX Runtime rejects a mismatch rather
/// than converting: a mask exported from a PyTorch `key_padding_mask` is `bool` on one
/// graph and `float32` on another.  Keeping the element type here — rather than adding a
/// `Bool` variant to [`Tensor`] — confines that to the runtime boundary, where it belongs;
/// [`super::TensorData`] stays the two numeric types the windowing code actually reasons
/// about.
pub enum Binding<'a> {
    /// A prepared signal tensor, borrowed from the [`super::ModelInput`].
    Tensor(&'a Tensor),
    /// Values computed by the runner — a previous stage's output, or a mask.
    F32 { shape: &'a [usize], data: &'a [f32] },
    /// A boolean mask.
    Bool { shape: &'a [usize], data: &'a [bool] },
    /// Integer token / vocabulary / modality IDs (`int64`).
    I64 { shape: &'a [usize], data: &'a [i64] },
}

impl OnnxModel {
    /// Load a model from raw ONNX bytes using default [`SessionConfig`] (`Auto` device).
    pub fn from_bytes(bytes: &[u8]) -> Result<Self> {
        Self::from_bytes_with(bytes, SessionConfig::default())
    }

    /// Load a model from raw ONNX bytes with explicit device & threading configuration,
    /// automatically falling back to CPU if GPU session initialization fails.
    pub fn from_bytes_with(bytes: &[u8], cfg: SessionConfig) -> Result<Self> {
        ensure_runtime()?;
        let (mut builder, active_ep, fallback_reason, intra_threads) = build_session_builder(cfg)?;
        match builder.commit_from_memory(bytes) {
            Ok(session) => Ok(Self { session, active_ep, fallback_reason, intra_threads }),
            Err(gpu_err) if active_ep.is_gpu() => {
                let reason = format!(
                    "{} session init failed ({gpu_err}); fell back to CPU.",
                    active_ep.label()
                );
                let session = base_builder(intra_threads)?
                    .commit_from_memory(bytes)
                    .context("loading ONNX model from memory (CPU fallback)")?;
                Ok(Self {
                    session,
                    active_ep: ActiveEp::Cpu,
                    fallback_reason: Some(reason),
                    intra_threads,
                })
            }
            Err(e) => Err(e).context("loading ONNX model from memory"),
        }
    }

    /// Load a model from an `.onnx` file on disk using default [`SessionConfig`] (`Auto`).
    pub fn from_path(path: &std::path::Path) -> Result<Self> {
        Self::from_path_with(path, SessionConfig::default())
    }

    /// Load a model from an `.onnx` file on disk with explicit device & threading
    /// configuration, automatically falling back to CPU if GPU session initialization fails.
    pub fn from_path_with(path: &std::path::Path, cfg: SessionConfig) -> Result<Self> {
        ensure_runtime()?;
        let (mut builder, active_ep, fallback_reason, intra_threads) = build_session_builder(cfg)?;
        match builder.commit_from_file(path) {
            Ok(session) => Ok(Self { session, active_ep, fallback_reason, intra_threads }),
            Err(gpu_err) if active_ep.is_gpu() => {
                let reason = format!(
                    "{} session init failed ({gpu_err}); fell back to CPU.",
                    active_ep.label()
                );
                let session = base_builder(intra_threads)?
                    .commit_from_file(path)
                    .with_context(|| format!("loading ONNX model {} (CPU fallback)", path.display()))?;
                Ok(Self {
                    session,
                    active_ep: ActiveEp::Cpu,
                    fallback_reason: Some(reason),
                    intra_threads,
                })
            }
            Err(e) => Err(e).with_context(|| format!("loading ONNX model {}", path.display())),
        }
    }

    /// Which execution provider actually registered for this session.
    pub fn active_ep(&self) -> ActiveEp {
        self.active_ep
    }

    /// Non-empty when a GPU provider was unavailable or failed init and the session fell
    /// back to CPU.
    pub fn fallback_reason(&self) -> Option<&str> {
        self.fallback_reason.as_deref()
    }

    /// Intra-op CPU thread count configured on this session.
    pub fn intra_threads(&self) -> usize {
        self.intra_threads
    }

    /// The model's input tensor names, in order.
    pub fn input_names(&self) -> Vec<String> {
        self.session.inputs().iter().map(|i| i.name().to_string()).collect()
    }
    /// The model's output tensor names, in order.
    pub fn output_names(&self) -> Vec<String> {
        self.session.outputs().iter().map(|o| o.name().to_string()).collect()
    }

    /// Run a single **f32** input (`tensor.shape` is passed to the model verbatim) and
    /// return the first output as `(shape, data)`.  Errors if the tensor is not F32 (cast
    /// it first) or the model produced no output.
    pub fn run_f32(&mut self, input_name: &str, tensor: &Tensor) -> Result<(Vec<usize>, Vec<f32>)> {
        self.run_bound(&[(input_name, Binding::Tensor(tensor))], None)
    }

    /// Run **any number of named, typed inputs** at once and read back one output.
    ///
    /// The multimodal case: an encoder takes one tensor per modality group plus a mask, so
    /// the input list is built at runtime rather than being known at compile time.  `ort`'s
    /// named `inputs!` arm expands to an ordinary `Vec<(Cow<str>, SessionInputValue)>` and
    /// `Session::run` accepts that `Vec` directly, so a dynamic list needs no macro.
    ///
    /// `output` names which graph output to read; `None` takes the first, which is right
    /// for a single-output graph.
    pub fn run_bound(
        &mut self,
        inputs: &[(&str, Binding<'_>)],
        output: Option<&str>,
    ) -> Result<(Vec<usize>, Vec<f32>)> {
        if inputs.is_empty() {
            bail!("no inputs given to run");
        }
        let dims = |shape: &[usize]| -> Result<Vec<i64>> {
            shape.iter()
                .map(|&d| i64::try_from(d).with_context(|| format!("dimension {d} overflows i64")))
                .collect()
        };
        let mut values: Vec<(std::borrow::Cow<'_, str>, ort::session::SessionInputValue<'_>)> =
            Vec::with_capacity(inputs.len());
        for (name, binding) in inputs {
            let want_f16 = self.session.inputs().iter()
                .find(|i| i.name() == *name)
                .and_then(|i| i.dtype().tensor_type())
                == Some(ort::value::TensorElementType::Float16);

            let value: ort::session::SessionInputValue<'_> = match binding {
                Binding::Tensor(t) => match &t.data {
                    TensorData::F16(bits) => {
                        if !want_f16 {
                            bail!("input \"{name}\" is F16, but the ONNX graph expects non-Float16 data");
                        }
                        let data: Vec<half::f16> = bits.iter().map(|&b| half::f16::from_bits(b)).collect();
                        ort::value::Tensor::from_array((dims(&t.shape)?, data))
                            .with_context(|| format!("building f16 input tensor \"{name}\""))?.into()
                    }
                    TensorData::F32(v) if want_f16 => {
                        let data: Vec<half::f16> = v.iter()
                            .map(|&x| half::f16::from_bits(super::f16_bits(x)))
                            .collect();
                        ort::value::Tensor::from_array((dims(&t.shape)?, data))
                            .with_context(|| format!("building f16 input tensor \"{name}\""))?.into()
                    }
                    TensorData::F32(v) => {
                        ort::value::TensorRef::from_array_view((dims(&t.shape)?, v.as_slice()))
                            .with_context(|| format!("building input tensor \"{name}\""))?.into()
                    }
                },
                Binding::F32 { shape, data } if want_f16 => {
                    let f16_data: Vec<half::f16> = data.iter()
                        .map(|&x| half::f16::from_bits(super::f16_bits(x)))
                        .collect();
                    ort::value::Tensor::from_array((dims(shape)?, f16_data))
                        .with_context(|| format!("building f16 input tensor \"{name}\""))?.into()
                }
                Binding::F32 { shape, data } =>
                    ort::value::TensorRef::from_array_view((dims(shape)?, *data))
                        .with_context(|| format!("building input tensor \"{name}\""))?.into(),
                Binding::Bool { shape, data } =>
                    ort::value::TensorRef::from_array_view((dims(shape)?, *data))
                        .with_context(|| format!("building bool input \"{name}\""))?.into(),
                Binding::I64 { shape, data } =>
                    ort::value::TensorRef::from_array_view((dims(shape)?, *data))
                        .with_context(|| format!("building int64 input \"{name}\""))?.into(),
            };
            values.push(((*name).into(), value));
        }

        // Resolve and validate the output name *before* running: `run` borrows the session
        // mutably for as long as `outputs` lives, and checking early avoids running an
        // expensive graph only to fail looking up a misspelled output name.
        let name = match output {
            Some(n) => {
                if !self.session.outputs().iter().any(|o| o.name() == n) {
                    let avail: Vec<&str> = self.session.outputs().iter().map(|o| o.name()).collect();
                    bail!("model has no output named \"{n}\" (available: {})", avail.join(", "));
                }
                n.to_string()
            }
            None => self.session.outputs().first()
                .context("model declares no outputs")?.name().to_string(),
        };

        let outputs = self.session.run(values).context("running ONNX inference")?;

        let picked = outputs.get(&name)
            .with_context(|| format!("model has no output named \"{name}\""))?;
        if picked.dtype().tensor_type() == Some(ort::value::TensorElementType::Float16) {
            let (oshape, odata) = picked.try_extract_tensor::<half::f16>()
                .context("extracting f16 output")?;
            let out_shape: Vec<usize> = oshape.iter()
                .map(|&d| usize::try_from(d).with_context(|| format!("negative output dimension {d}")))
                .collect::<Result<_>>()?;
            let vals: Vec<f32> = odata.iter().map(|h| super::f16_to_f32(h.to_bits())).collect();
            return Ok((out_shape, vals));
        }
        let (oshape, odata) = picked.try_extract_tensor::<f32>().context("extracting f32 output")?;
        let out_shape: Vec<usize> = oshape.iter()
            .map(|&d| usize::try_from(d).with_context(|| format!("negative output dimension {d}")))
            .collect::<Result<_>>()?;
        Ok((out_shape, odata.to_vec()))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::infer::graphs::identity_bytes;
    use crate::infer::{Tensor, TensorData};

    /// The "not found" error prints this list, so it must never be empty: an error naming
    /// nowhere to look is barely better than the hang it replaced.
    #[test]
    fn the_runtime_search_always_names_somewhere_to_look() {
        let c = runtime_candidates();
        assert!(!c.is_empty(), "a failure must be able to say where it looked");
        assert!(c.contains(&crate::paths::runtime_dir().join(runtime_lib_name())),
                "the vendored runtime/ dir is always a candidate: {c:?}");
    }

    /// The runtime spike: hand-built ONNX loads, reports its I/O, and an Identity model
    /// returns its input tensor unchanged — proving the `ort` runtime + tensor binding.
    #[test]
    fn identity_model_round_trips_a_tensor() {
        if skip_without_runtime("identity_model_round_trips_a_tensor") { return; }
        let bytes = identity_bytes(&[1, 4]);
        let mut model = OnnxModel::from_bytes(&bytes).expect("load hand-built ONNX");
        assert_eq!(model.input_names(), vec!["x".to_string()]);
        assert_eq!(model.output_names(), vec!["y".to_string()]);

        let t = Tensor { shape: vec![1, 4], data: TensorData::F32(vec![1.0, 2.0, 3.0, 4.0]) };
        let (shape, out) = model.run_f32("x", &t).expect("run identity");
        assert_eq!(shape, vec![1, 4]);
        assert_eq!(out, vec![1.0, 2.0, 3.0, 4.0]);
    }

    #[test]
    fn identity_f16_round_trips_and_matches_f32() {
        if skip_without_runtime("identity_f16_round_trips_and_matches_f32") { return; }
        let bytes = crate::infer::graphs::identity_f16_bytes(&[1, 4]);
        let mut model = OnnxModel::from_bytes(&bytes).expect("load F16 ONNX");
        let vals = [1.5f32, -2.25, 0.125, 42.0];
        let bits: Vec<u16> = vals.iter().map(|&v| crate::infer::f16_bits(v)).collect();
        let t = Tensor { shape: vec![1, 4], data: TensorData::F16(bits) };
        let (shape, out) = model.run_bound(&[("x", Binding::Tensor(&t))], None).expect("run F16 identity");
        assert_eq!(shape, vec![1, 4]);
        for (got, want) in out.iter().zip(vals.iter()) {
            assert!((got - want).abs() <= 1e-2, "got {got} != want {want}");
        }
    }

    #[test]
    fn auto_cpu_and_gpu_fallback_load_and_run_cleanly() {
        if skip_without_runtime("auto_cpu_and_gpu_fallback_load_and_run_cleanly") { return; }
        let bytes = identity_bytes(&[1, 4]);
        let t = Tensor { shape: vec![1, 4], data: TensorData::F32(vec![1.0, -2.0, 3.0, 4.0]) };

        let mut m_cpu = OnnxModel::from_bytes_with(
            &bytes,
            SessionConfig { device: DevicePref::Cpu, intra_threads: Some(2) },
        ).expect("load CPU session");
        assert_eq!(m_cpu.active_ep(), ActiveEp::Cpu);
        assert!(m_cpu.fallback_reason().is_none());
        assert_eq!(m_cpu.intra_threads(), 2.min(default_max_threads()));
        let (_, out_cpu) = m_cpu.run_f32("x", &t).expect("run CPU");
        assert_eq!(out_cpu, vec![1.0, -2.0, 3.0, 4.0]);

        for pref in [DevicePref::Auto, DevicePref::Gpu] {
            let mut m = OnnxModel::from_bytes_with(
                &bytes,
                SessionConfig { device: pref, intra_threads: None },
            ).expect("load Auto/GPU session (must fall back cleanly if GPU EP absent)");
            if !m.active_ep().is_gpu() {
                assert_eq!(m.active_ep(), ActiveEp::Cpu);
                assert!(m.fallback_reason().is_some(), "expected fallback reason when falling back to CPU");
            }
            let (_, out) = m.run_f32("x", &t).expect("run Auto/GPU");
            assert_eq!(out, vec![1.0, -2.0, 3.0, 4.0]);
        }
    }

    #[test]
    fn session_config_threads_clamp_and_round_trip() {
        let max_t = default_max_threads();
        assert_eq!(SessionConfig { device: DevicePref::Auto, intra_threads: None }.resolved_threads(), default_intra_threads());
        assert_eq!(SessionConfig { device: DevicePref::Auto, intra_threads: Some(0) }.resolved_threads(), default_intra_threads());
        assert_eq!(SessionConfig { device: DevicePref::Auto, intra_threads: Some(9999) }.resolved_threads(), max_t);
        assert_eq!(SessionConfig { device: DevicePref::Cpu, intra_threads: Some(1) }.resolved_threads(), 1);

        let path = std::env::temp_dir().join(format!("phasic-rt-cfg-{}.json", std::process::id()));
        let _ = std::fs::remove_file(&path);
        let cfg = SessionConfig { device: DevicePref::Gpu, intra_threads: Some(2) };
        save_session_config_to(&path, &cfg).expect("save runtime cfg");
        let loaded = load_session_config_from(&path);
        assert_eq!(loaded, cfg);
        let _ = std::fs::remove_file(&path);
    }
}
