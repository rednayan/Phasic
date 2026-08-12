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

/// Locate the ONNX Runtime the app should load — **relative to the app itself**, so a
/// shipped build is self-contained (no system install, no env var, no `pip`).  Search
/// order: an explicit `ORT_DYLIB_PATH` override; then next to the executable and the
/// bundle layouts a packaged app uses (`<exe>/`, `<exe>/runtime/`, `<exe>/../lib/`); then
/// the vendored `runtime/` dir under the app root so `cargo run/test` works with no setup.
///
/// The last of those is resolved at run time by [`crate::paths::app_root`], not baked in at
/// build time: a compile-time path stops existing the moment the project is moved.
fn locate_runtime() -> Option<PathBuf> {
    if let Some(p) = std::env::var_os("ORT_DYLIB_PATH") {
        let p = PathBuf::from(p);
        if p.exists() { return Some(p); }
    }
    let name = runtime_lib_name();
    let mut roots: Vec<PathBuf> = Vec::new();
    if let Ok(exe) = std::env::current_exe() {
        if let Some(dir) = exe.parent() {
            roots.push(dir.to_path_buf());          // beside the binary
            roots.push(dir.join("runtime"));        // <exe>/runtime/
            roots.push(dir.join("lib"));            // <exe>/lib/
            if let Some(up) = dir.parent() { roots.push(up.join("lib")); } // …/../lib (unix bundles)
        }
    }
    roots.push(crate::paths::runtime_dir());        // vendored copy under the app root
    roots.into_iter().map(|r| r.join(name)).find(|p| p.exists())
}

/// Point `ort` at the app-bundled runtime the first time a model is loaded.  `ort`'s
/// `load-dynamic` reads `ORT_DYLIB_PATH` lazily, so setting it here (once, before the
/// first session) is enough; an already-set value is left untouched.
fn ensure_runtime() {
    static ONCE: std::sync::Once = std::sync::Once::new();
    ONCE.call_once(|| {
        if std::env::var_os("ORT_DYLIB_PATH").is_none() {
            if let Some(p) = locate_runtime() {
                std::env::set_var("ORT_DYLIB_PATH", p);
            }
        }
    });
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
        ensure_runtime();
        let session = session_builder()?
            .commit_from_memory(bytes)
            .context("loading ONNX model from memory")?;
        Ok(Self { session })
    }

    /// Load a model from an `.onnx` file on disk.
    pub fn from_path(path: &std::path::Path) -> Result<Self> {
        ensure_runtime();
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
        let dims = |shape: &[usize]| -> Vec<i64> { shape.iter().map(|&d| d as i64).collect() };
        let mut values: Vec<(std::borrow::Cow<'_, str>, ort::session::SessionInputValue<'_>)> =
            Vec::with_capacity(inputs.len());
        for (name, binding) in inputs {
            let value: ort::session::SessionInputValue<'_> = match binding {
                Binding::Tensor(t) => {
                    let data: Vec<f32> = match &t.data {
                        TensorData::F32(v) => v.clone(),
                        TensorData::F16(_) =>
                            bail!("input \"{name}\" is F16; this runner needs F32 (cast it first)"),
                    };
                    ort::value::Tensor::from_array((dims(&t.shape), data))
                        .with_context(|| format!("building input tensor \"{name}\""))?.into()
                }
                Binding::F32 { shape, data } =>
                    ort::value::Tensor::from_array((dims(shape), data.to_vec()))
                        .with_context(|| format!("building input tensor \"{name}\""))?.into(),
                Binding::Bool { shape, data } =>
                    ort::value::Tensor::from_array((dims(shape), data.to_vec()))
                        .with_context(|| format!("building bool input \"{name}\""))?.into(),
            };
            values.push(((*name).into(), value));
        }

        // Resolve the output name *before* running: `run` borrows the session mutably for
        // as long as `outputs` lives, so the graph's metadata is unreachable after it.
        // Naming it also keeps both branches on one `&Value` type (`SessionOutputs::iter`
        // yields a `ValueRef`, `get` yields a `&Value`).
        let name = match output {
            Some(n) => n.to_string(),
            None => self.session.outputs().first()
                .context("model declares no outputs")?.name().to_string(),
        };

        let outputs = self.session.run(values).context("running ONNX inference")?;

        let picked = outputs.get(&name)
            .with_context(|| format!("model has no output named \"{name}\""))?;
        let (oshape, odata) = picked.try_extract_tensor::<f32>().context("extracting f32 output")?;
        Ok((oshape.iter().map(|&d| d as usize).collect(), odata.to_vec()))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::infer::graphs::identity_bytes;
    use crate::infer::{Tensor, TensorData};

    /// The runtime spike: hand-built ONNX loads, reports its I/O, and an Identity model
    /// returns its input tensor unchanged — proving the `ort` runtime + tensor binding.
    #[test]
    fn identity_model_round_trips_a_tensor() {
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
