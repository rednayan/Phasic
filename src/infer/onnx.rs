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

/// A loaded ONNX model ready to run.
pub struct OnnxModel {
    session: ort::session::Session,
}

/// How many threads a session may use for one operator.
///
/// Half the machine, leaving at least one core for the UI.  Inference runs on a worker
/// thread, so the render loop is never *blocked* by it — but a runtime that saturates
/// every core still starves the compositor and makes the app feel stuck while a model
/// runs, which is the impression this exists to avoid.
///
/// (An earlier version pinned this to 1, on the theory that ONNX Runtime deadlocks when it
/// builds a thread pool off the main thread.  It does not: the runtime tests here create
/// and run sessions on cargo-test's own worker threads.)
fn intra_threads() -> usize {
    std::thread::available_parallelism().map_or(1, |n| (n.get() / 2).max(1))
}

/// A session builder configured the way this app needs.
fn session_builder() -> Result<ort::session::builder::SessionBuilder> {
    ort::session::Session::builder()
        .context("creating ONNX session builder")?
        .with_intra_threads(intra_threads())
        // The builder's error carries the builder itself back, so it is not an
        // `anyhow`-compatible error; flatten it to its message.
        .map_err(|e| anyhow::anyhow!("configuring ONNX session threading: {e}"))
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
}

impl OnnxModel {
    /// Load a model from raw ONNX bytes (an in-memory `.onnx`).
    pub fn from_bytes(bytes: &[u8]) -> Result<Self> {
        ensure_runtime()?;
        let session = session_builder()?
            .commit_from_memory(bytes)
            .context("loading ONNX model from memory")?;
        Ok(Self { session })
    }

    /// Load a model from an `.onnx` file on disk.
    pub fn from_path(path: &std::path::Path) -> Result<Self> {
        ensure_runtime()?;
        let session = session_builder()?
            .commit_from_file(path)
            .with_context(|| format!("loading ONNX model {}", path.display()))?;
        Ok(Self { session })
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
            let value: ort::session::SessionInputValue<'_> = match binding {
                Binding::Tensor(t) => {
                    let slice: &[f32] = match &t.data {
                        TensorData::F32(v) => v.as_slice(),
                        TensorData::F16(_) =>
                            bail!("input \"{name}\" is F16; this runner needs F32 (cast it first)"),
                    };
                    ort::value::TensorRef::from_array_view((dims(&t.shape)?, slice))
                        .with_context(|| format!("building input tensor \"{name}\""))?.into()
                }
                Binding::F32 { shape, data } =>
                    ort::value::TensorRef::from_array_view((dims(shape)?, *data))
                        .with_context(|| format!("building input tensor \"{name}\""))?.into(),
                Binding::Bool { shape, data } =>
                    ort::value::TensorRef::from_array_view((dims(shape)?, *data))
                        .with_context(|| format!("building bool input \"{name}\""))?.into(),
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
}
