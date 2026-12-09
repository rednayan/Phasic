//! Running a compiled [`ModelInput`] through a **pipeline** of ONNX graphs (behind the
//! `onnx` cargo feature) and decoding the result into [`Predictions`].
//!
//! This is the last mile of the offline path — everything else is pure:
//!
//! ```text
//!   Document ──bake──► ExportData ──channel_refs──► Recording
//!            ──tensorize(manifest)──► ModelInput
//!            ──Pipeline::run──► (this module) ──► Predictions
//! ```
//!
//! # Why a pipeline rather than a call
//!
//! A model is not always one graph.  A multimodal foundation model is typically an encoder
//! run per modality over short windows, followed by a head that reads the *whole*
//! recording's embeddings at once.  Those two halves have incompatible batching, which is
//! the entire reason [`StageKind`] exists:
//!
//! - [`StageKind::Windows`] and [`StageKind::PerGroup`] are **batched freely** — windows
//!   are independent, so splitting them changes nothing but peak memory.
//! - [`StageKind::Sequence`] is run **exactly once**.  It is a sequence model over time;
//!   feeding it in batches would silently truncate the context it exists to use, and the
//!   result would look entirely reasonable.
//!
//! The concatenated tensor stays the single source of truth throughout: a group's rows are
//! sliced out of it per batch, so windowing can never drift between modalities.

use std::collections::HashMap;
use std::ops::{ControlFlow, Range};
use std::path::{Path, PathBuf};

use anyhow::{bail, Context, Result};

use super::embedding::{EmbeddingWindow, Embeddings};
use super::manifest::{
    BindDtype, BipolarCoordRule, GraphRef, InputBinding, InputRole, ModelManifest, OutputKind,
    StageKind,
};
use super::onnx::{ActiveEp, Binding, OnnxModel, SessionConfig};
use super::predict::{decode_with_geometry, Predictions};
use super::{ModelInput, PreparedSignal, Tensor, TensorData};
use crate::signal::ChannelKind;

/// Abstraction over a whole materialized [`ModelInput`] and a streaming [`PreparedSignal`]
/// so `Pipeline::run` and `Pipeline::run_streaming` share one execution path.
trait BatchSource {
    fn n(&self) -> usize;
    fn n_rows(&self) -> usize;
    fn groups(&self) -> &[(String, Range<usize>)];
    fn channel_mask(&self) -> &[bool];
    fn row_source(&self) -> &[Option<String>];
    fn row_pos(&self) -> &[Option<[f32; 3]>];
    fn row_anode_pos(&self) -> &[Option<[f32; 3]>];
    fn row_kind(&self) -> &[ChannelKind];
    fn event_labels(&self) -> &[Option<String>];
    fn valid_len(&self) -> &[usize];
    fn starts(&self) -> &[usize];
    fn window_len(&self) -> usize;
    fn sfreq(&self) -> f32;
    fn slice_rows(&self, rows: &Range<usize>, start: usize, take: usize) -> Tensor;
}

impl BatchSource for ModelInput {
    fn n(&self) -> usize { self.n }
    fn n_rows(&self) -> usize { self.tensor.shape.get(1).copied().unwrap_or(0) }
    fn groups(&self) -> &[(String, Range<usize>)] { &self.groups }
    fn channel_mask(&self) -> &[bool] { &self.channel_mask }
    fn row_source(&self) -> &[Option<String>] { &self.row_source }
    fn row_pos(&self) -> &[Option<[f32; 3]>] { &self.row_pos }
    fn row_anode_pos(&self) -> &[Option<[f32; 3]>] { &self.row_anode_pos }
    fn row_kind(&self) -> &[ChannelKind] { &self.row_kind }
    fn event_labels(&self) -> &[Option<String>] { &self.event_labels }
    fn valid_len(&self) -> &[usize] { &self.valid_len }
    fn starts(&self) -> &[usize] { &self.starts }
    fn window_len(&self) -> usize { self.window_len }
    fn sfreq(&self) -> f32 { self.sfreq }
    fn slice_rows(&self, rows: &Range<usize>, start: usize, take: usize) -> Tensor {
        slice_rows(self, rows, start, take)
    }
}

impl BatchSource for PreparedSignal {
    fn n(&self) -> usize { self.n }
    fn n_rows(&self) -> usize { self.n_rows() }
    fn groups(&self) -> &[(String, Range<usize>)] { &self.groups }
    fn channel_mask(&self) -> &[bool] { &self.channel_mask }
    fn row_source(&self) -> &[Option<String>] { &self.row_source }
    fn row_pos(&self) -> &[Option<[f32; 3]>] { &self.row_pos }
    fn row_anode_pos(&self) -> &[Option<[f32; 3]>] { &self.row_anode_pos }
    fn row_kind(&self) -> &[ChannelKind] { &self.row_kind }
    fn event_labels(&self) -> &[Option<String>] { &self.event_labels }
    fn valid_len(&self) -> &[usize] { &self.valid_len }
    fn starts(&self) -> &[usize] { &self.starts }
    fn window_len(&self) -> usize { self.window_len }
    fn sfreq(&self) -> f32 { self.sfreq }
    fn slice_rows(&self, rows: &Range<usize>, start: usize, take: usize) -> Tensor {
        self.slice_batch(rows, start, take)
    }
}

/// Resolve a manifest-declared relative graph path inside `dir`, rejecting path traversal
/// (`..`, absolute paths, Windows separators, NULs) and symlinks escaping `dir`.
pub fn resolve_graph_path(dir: &Path, file: &str) -> Result<PathBuf> {
    if !super::tensorize::is_safe_relative_path(file) {
        bail!("unsafe graph path \"{file}\" (must be a relative path inside the model directory)");
    }
    let joined = dir.join(file);
    if let (Ok(canon_dir), Ok(canon_file)) = (dir.canonicalize(), joined.canonicalize()) {
        if !canon_file.starts_with(&canon_dir) {
            bail!("graph path \"{file}\" resolves outside the model directory");
        }
        return Ok(canon_file);
    }
    Ok(joined)
}

/// How many windows to feed a batched stage per call.
///
/// A full night at a 5-minute window is only ~96 windows, but a short-window model over the
/// same recording is tens of thousands — batching keeps peak memory bounded and lets a
/// progress callback report something useful.  Purely an execution detail: the result is
/// identical to running every window at once.
pub const DEFAULT_BATCH: usize = 8;

/// What one stage handed to the next.
enum Flow {
    /// Nothing yet — the next stage reads the [`ModelInput`].
    Signal,
    /// One row per prediction: flat values plus the shape trailing the row axis.
    Rows { tail: Vec<usize>, values: Vec<f32> },
    /// Per-group token sequences, in manifest order: `[seq_len, dim]` each.
    Groups { names: Vec<String>, dim: usize, seq_len: usize, tokens_per_window: usize, values: Vec<Vec<f32>> },
}

/// A graph plus the bindings it was loaded with.
struct Loaded {
    model: OnnxModel,
    graph: GraphRef,
}

enum LoadedStage {
    Windows(Loaded),
    /// The multi-channel graph, and the separate export used for one-channel groups.
    PerGroup { many: Loaded, single: Option<Loaded> },
    Sequence(Loaded),
}

/// A loaded pipeline, ready to score a recording.
pub struct Pipeline {
    manifest: ModelManifest,
    stages:   Vec<LoadedStage>,
}

impl Pipeline {
    /// Load every graph the manifest names, resolving paths **relative to `dir`** — the
    /// directory holding the manifest, so a pipeline's files travel together.
    pub fn load(manifest: &ModelManifest, dir: &Path) -> Result<Self> {
        Self::load_with_config(manifest, dir, SessionConfig::default())
    }

    /// Load every graph the manifest names using explicit ONNX Runtime device & threading
    /// configuration.
    pub fn load_with_config(manifest: &ModelManifest, dir: &Path, cfg: SessionConfig) -> Result<Self> {
        Self::load_with(manifest, |file| {
            let path = resolve_graph_path(dir, file)?;
            OnnxModel::from_path_with(&path, cfg)
        })
    }

    /// Load with a caller-supplied opener.  Exists for the cases a path alone cannot
    /// serve: a v1 manifest, which names no file (the caller supplies the `.onnx` it was
    /// asked to pick), and the tests, whose graphs are assembled in memory.
    pub fn load_with(
        manifest: &ModelManifest,
        mut open: impl FnMut(&str) -> Result<OnnxModel>,
    ) -> Result<Self> {
        if manifest.is_python() {
            bail!("manifest uses the local Python backend, not ONNX");
        }
        let mut load = |g: &GraphRef| -> Result<Loaded> {
            let model = open(&g.file)
                .with_context(|| if g.file.is_empty() { "loading the model".to_string() }
                              else { format!("loading graph \"{}\"", g.file) })?;
            let mut graph = g.clone();
            // An empty binding name is v1's spelling of "the graph's first input", which
            // is what a single-input graph almost always wants.  Resolve it once, here, so
            // the run path only ever deals in real names.
            if let [only] = &mut graph.inputs[..] {
                if only.name.is_empty() {
                    only.name = model.input_names().into_iter().next()
                        .context("the model declares no inputs")?;
                }
            }
            if !graph.output.is_empty() {
                let avail = model.output_names();
                if !avail.iter().any(|o| o == &graph.output) {
                    bail!(
                        "graph \"{}\" has no output named \"{}\" (available: {})",
                        graph.file, graph.output, avail.join(", ")
                    );
                }
            }
            Ok(Loaded { model, graph })
        };

        let stages = manifest.stages().iter().map(|s| Ok(match &s.kind {
            StageKind::Windows { graph }  => LoadedStage::Windows(load(graph)?),
            StageKind::Sequence { graph } => LoadedStage::Sequence(load(graph)?),
            StageKind::PerGroup { graph, single_channel } => LoadedStage::PerGroup {
                many:   load(graph)?,
                single: single_channel.as_ref().map(&mut load).transpose()?,
            },
        })).collect::<Result<Vec<_>>>()?;

        Ok(Self { manifest: manifest.clone(), stages })
    }

    fn models(&self) -> impl Iterator<Item = &OnnxModel> {
        self.stages.iter().flat_map(|s| match s {
            LoadedStage::Windows(l) | LoadedStage::Sequence(l) => [Some(&l.model), None],
            LoadedStage::PerGroup { many, single } => [
                Some(&many.model),
                single.as_ref().map(|s| &s.model),
            ],
        })
        .flatten()
    }

    /// The primary active execution provider across loaded stages (GPU EP if any stage runs
    /// on GPU, otherwise `ActiveEp::Cpu`).
    pub fn active_ep(&self) -> ActiveEp {
        self.models()
            .find_map(|m| m.active_ep().is_gpu().then_some(m.active_ep()))
            .unwrap_or(ActiveEp::Cpu)
    }

    /// Human-readable active execution provider summary for UI and provenance logs.
    pub fn execution_provider_label(&self) -> String {
        let ep = self.active_ep();
        if ep.is_gpu() && self.models().any(|m| !m.active_ep().is_gpu()) {
            format!("{} (mixed CPU)", ep.label())
        } else {
            ep.label().to_string()
        }
    }

    /// First GPU fallback reason recorded by any loaded stage, if any.
    pub fn fallback_reason(&self) -> Option<&str> {
        self.models().find_map(|m| m.fallback_reason())
    }

    /// Score `input` through every stage and decode the last one's output.
    ///
    /// `progress` is called with `(units_done, units_total)` as work completes, so a caller
    /// can drive a progress bar without this module knowing what a UI is.  Returning
    /// [`ControlFlow::Break`] from it **stops the run**, and `run` returns `Ok(None)`.
    ///
    /// Cancellation is a request, not an interrupt: it is observed only where progress is
    /// reported, which is between batches and between stages.  A single unbatched call —
    /// the sequence head running over a whole recording — cannot be cut short, so a cancel
    /// during one takes effect when it returns.  Cancelling is *not* an error, hence
    /// `Ok(None)` rather than an `Err`: nothing went wrong, the caller changed its mind.
    pub fn run(
        &mut self,
        input:    &ModelInput,
        batch:    usize,
        progress: &mut dyn FnMut(usize, usize) -> ControlFlow<()>,
    ) -> Result<Option<Predictions>> {
        self.run_source(input, batch, progress)
    }

    /// Stream window batches directly from a [`PreparedSignal`] without materializing the
    /// full `[N_total, C, ...]` tensor.  Produces bit-for-bit identical predictions to
    /// [`Self::run`].
    pub fn run_streaming(
        &mut self,
        prep:     &PreparedSignal,
        batch:    usize,
        progress: &mut dyn FnMut(usize, usize) -> ControlFlow<()>,
    ) -> Result<Option<Predictions>> {
        self.run_source(prep, batch, progress)
    }

    /// Extract continuous window embeddings from a materialized [`ModelInput`] for
    /// `OutputKind::Embedding` foundation models.
    pub fn run_embeddings(
        &mut self,
        input:    &ModelInput,
        batch:    usize,
        progress: &mut dyn FnMut(usize, usize) -> ControlFlow<()>,
    ) -> Result<Option<Embeddings>> {
        self.run_embeddings_source(input, batch, progress)
    }

    /// Stream window batches directly from a [`PreparedSignal`] and extract embeddings.
    pub fn run_embeddings_streaming(
        &mut self,
        prep:     &PreparedSignal,
        batch:    usize,
        progress: &mut dyn FnMut(usize, usize) -> ControlFlow<()>,
    ) -> Result<Option<Embeddings>> {
        self.run_embeddings_source(prep, batch, progress)
    }

    fn run_stages_raw(
        &mut self,
        input:    &dyn BatchSource,
        batch:    usize,
        progress: &mut dyn FnMut(usize, usize) -> ControlFlow<()>,
    ) -> Result<Option<Flow>> {
        let batch = batch.max(1);
        let total = self.total_units(input);
        let mut done = 0usize;
        let mut flow = Flow::Signal;

        let specs = self.manifest.stages();
        for (stage, spec) in self.stages.iter_mut().zip(&specs) {
            match run_stage(stage, input, flow, batch, &mut done, total, progress)
                .with_context(|| format!("stage \"{}\"", spec.id))?
            {
                Some(next) => flow = next,
                None       => return Ok(None),        // cancelled mid-stage
            }
        }
        Ok(Some(flow))
    }

    fn run_source(
        &mut self,
        input:    &dyn BatchSource,
        batch:    usize,
        progress: &mut dyn FnMut(usize, usize) -> ControlFlow<()>,
    ) -> Result<Option<Predictions>> {
        let Some(flow) = self.run_stages_raw(input, batch, progress)? else {
            return Ok(None);
        };

        let Flow::Rows { tail, values } = flow else {
            bail!("the pipeline's last stage produced embeddings, not predictions — \
                   a classification head is missing");
        };
        let rows = if tail.iter().product::<usize>() == 0 { 0 }
                   else { values.len() / tail.iter().product::<usize>() };
        let mut shape = vec![rows];
        shape.extend(tail);
        decode_with_geometry(
            input.n(), input.starts(), input.window_len(), input.sfreq(),
            &self.manifest.output, &shape, &values,
        )
            .map(Some)
            .map_err(|e| anyhow::anyhow!("{e}"))
            .context("decoding model output into predictions")
    }

    fn run_embeddings_source(
        &mut self,
        input:    &dyn BatchSource,
        batch:    usize,
        progress: &mut dyn FnMut(usize, usize) -> ControlFlow<()>,
    ) -> Result<Option<Embeddings>> {
        if self.manifest.output.kind != OutputKind::Embedding {
            bail!("manifest output kind is {:?}, not Embedding", self.manifest.output.kind);
        }
        let Some(flow) = self.run_stages_raw(input, batch, progress)? else {
            return Ok(None);
        };
        let sf = input.sfreq().max(1e-6) as f64;
        let win_dur = input.window_len() as f64 / sf;
        let starts = input.starts();
        let ev_labels = input.event_labels();

        match flow {
            Flow::Rows { tail, values } => {
                if tail.is_empty() {
                    bail!("embedding model returned scalar output (shape tail empty)");
                }
                let dim = *tail.last().unwrap();
                if dim == 0 {
                    bail!("embedding dimension is 0");
                }
                let tokens_per_win: usize = tail[..tail.len() - 1].iter().product::<usize>().max(1);
                let n_win = input.n();
                let expected = n_win * tokens_per_win * dim;
                if values.len() != expected {
                    bail!(
                        "embedding output len {} != expected {} (n={n_win}, tokens={tokens_per_win}, dim={dim})",
                        values.len(),
                        expected
                    );
                }
                let mut items = Vec::new();
                if let Some(span_s) = self.manifest.output.span_s.filter(|&s| s > 0.0 && tokens_per_win > 1) {
                    let mut idx = 0usize;
                    for (w, &st) in starts.iter().enumerate() {
                        let base_t = st as f64 / sf;
                        let lbl = ev_labels.get(w).and_then(|l| l.clone());
                        for t in 0..tokens_per_win {
                            let off = (w * tokens_per_win + t) * dim;
                            items.push(EmbeddingWindow {
                                window:      idx,
                                start_s:     base_t + t as f64 * span_s,
                                end_s:       base_t + (t + 1) as f64 * span_s,
                                event_label: lbl.clone(),
                                vector:      values[off..off + dim].to_vec(),
                            });
                            idx += 1;
                        }
                    }
                } else {
                    for (w, &st) in starts.iter().enumerate() {
                        let base_t = st as f64 / sf;
                        let mut pooled = vec![0.0f32; dim];
                        for t in 0..tokens_per_win {
                            let off = (w * tokens_per_win + t) * dim;
                            for (dst, &v) in pooled.iter_mut().zip(&values[off..off + dim]) {
                                *dst += v;
                            }
                        }
                        if tokens_per_win > 1 {
                            let inv = 1.0 / tokens_per_win as f32;
                            for v in &mut pooled {
                                *v *= inv;
                            }
                        }
                        items.push(EmbeddingWindow {
                            window:      w,
                            start_s:     base_t,
                            end_s:       base_t + win_dur,
                            event_label: ev_labels.get(w).and_then(|l| l.clone()),
                            vector:      pooled,
                        });
                    }
                }
                Ok(Some(Embeddings {
                    model_name: self.manifest.name.clone(),
                    dim,
                    items,
                }))
            }
            Flow::Groups { dim, seq_len, tokens_per_window, values, .. } => {
                if dim == 0 {
                    bail!("group embedding dimension is 0");
                }
                let tpw = tokens_per_window.max(1);
                let active_groups: Vec<&Vec<f32>> = values.iter().filter(|v| !v.is_empty()).collect();
                if active_groups.is_empty() {
                    bail!("no active modality groups produced embeddings");
                }
                let n_win = input.n().min(seq_len / tpw);
                let mut items = Vec::with_capacity(n_win);
                for (w, &st) in starts.iter().enumerate().take(n_win) {
                    let base_t = st as f64 / sf;
                    let mut acc = vec![0.0f32; dim];
                    let denom = (active_groups.len() * tpw) as f32;
                    for g in &active_groups {
                        for t in 0..tpw {
                            let off = (w * tpw + t) * dim;
                            if off + dim <= g.len() {
                                for (dst, &v) in acc.iter_mut().zip(&g[off..off + dim]) {
                                    *dst += v;
                                }
                            }
                        }
                    }
                    for v in &mut acc {
                        *v /= denom;
                    }
                    items.push(EmbeddingWindow {
                        window:      w,
                        start_s:     base_t,
                        end_s:       base_t + win_dur,
                        event_label: ev_labels.get(w).and_then(|l| l.clone()),
                        vector:      acc,
                    });
                }
                Ok(Some(Embeddings {
                    model_name: self.manifest.name.clone(),
                    dim,
                    items,
                }))
            }
            Flow::Signal => bail!("pipeline had no stages"),
        }
    }

    /// Work units the run will report, so the progress fraction is monotone rather than
    /// restarting at each stage.  A batched stage counts one unit per window (times the
    /// number of groups it visits); a one-shot stage counts the recording once.
    fn total_units(&self, input: &dyn BatchSource) -> usize {
        self.manifest.stages().iter().map(|s| match s.kind {
            StageKind::Windows { .. }  => input.n(),
            StageKind::PerGroup { .. } =>
                input.n() * input.groups().iter().filter(|(_, r)| !r.is_empty()).count().max(1),
            StageKind::Sequence { .. } => input.n(),
        }).sum()
    }
}

/// Run one stage over whatever the previous one produced.
#[allow(clippy::too_many_arguments)]
fn run_stage(
    stage:    &mut LoadedStage,
    input:    &dyn BatchSource,
    flow:     Flow,
    batch:    usize,
    done:     &mut usize,
    total:    usize,
    progress: &mut dyn FnMut(usize, usize) -> ControlFlow<()>,
) -> Result<Option<Flow>> {
    match stage {
        LoadedStage::Windows(l) => {
            if !matches!(flow, Flow::Signal) {
                bail!("a Windows stage must consume raw signal input, not a previous stage's output");
            }
            let batched = run_batched(input.n(), batch, done, total, progress, |start, take| {
                let bindings = bind_windows(&l.graph, input, start, take)?;
                let refs: Vec<(&str, Binding<'_>)> = bindings.iter()
                    .map(|(n, b)| (n.as_str(), borrow(b))).collect();
                l.model.run_bound(&refs, out_name(&l.graph))
            })?;
            let Some((tail, values)) = batched else { return Ok(None) };
            Ok(Some(Flow::Rows { tail, values }))
        }

        LoadedStage::PerGroup { many, single } => {
            if !matches!(flow, Flow::Signal) {
                bail!("a PerGroup stage must consume raw signal input, not a previous stage's output");
            }
            let mut names = Vec::with_capacity(input.groups().len());
            let mut values: Vec<Option<Vec<f32>>> = Vec::with_capacity(input.groups().len());
            let (mut dim, mut seq_len, mut tokens_per_window) = (0usize, 0usize, 0usize);

            for (name, rows) in input.groups() {
                names.push(name.clone());
                if rows.is_empty() {
                    // Optional dynamic group with 0 channels: skip encoder and zero-fill
                    // once `(seq_len, dim)` is known; `bind_sequence` masks it as padding.
                    values.push(None);
                    continue;
                }
                let l = match single.as_mut() {
                    Some(s) if rows.len() == 1 => s,
                    _ => &mut *many,
                };
                let batched =
                    run_batched(input.n(), batch, done, total, progress, |start, take| {
                        let bindings = bind_group(&l.graph, input, rows, start, take)?;
                        let refs: Vec<(&str, Binding<'_>)> = bindings.iter()
                            .map(|(n, b)| (n.as_str(), borrow(b))).collect();
                        l.model.run_bound(&refs, out_name(&l.graph))
                    })?;
                let Some((tail, vals)) = batched else { return Ok(None) };

                // `[windows, tokens, dim]` → one `[windows · tokens, dim]` sequence.
                let (t, d) = match tail.as_slice() {
                    [t, d] => (*t, *d),
                    other  => bail!("group \"{name}\": expected a [windows, tokens, dim] \
                                     output, got a row shape of {other:?}"),
                };
                if t == 0 || d == 0 {
                    bail!("group \"{name}\" produced an empty embedding shape [{t}, {d}]");
                }
                let len = input.n() * t;
                if seq_len != 0 && (len != seq_len || d != dim || t != tokens_per_window) {
                    bail!("group \"{name}\" produced {len}×{d} embeddings but an earlier \
                           group produced {seq_len}×{dim} — the groups must agree");
                }
                (dim, seq_len, tokens_per_window) = (d, len, t);
                values.push(Some(vals));
            }
            if seq_len == 0 || dim == 0 {
                bail!("PerGroup stage had no non-empty channel groups to encode");
            }
            let values: Vec<Vec<f32>> = values.into_iter()
                .map(|v| v.unwrap_or_else(|| vec![0.0_f32; seq_len * dim]))
                .collect();
            Ok(Some(Flow::Groups { names, dim, seq_len, tokens_per_window, values }))
        }

        LoadedStage::Sequence(l) => {
            let Flow::Groups { names, dim, seq_len, tokens_per_window, values } = flow else {
                bail!("a sequence stage needs per-group embeddings from the stage before it");
            };
            // `[1, groups, seq_len, dim]`, groups in manifest order — one call over the
            // whole recording, never batched.
            let g = names.len();
            let mut data = Vec::with_capacity(g * seq_len * dim);
            for v in &values {
                data.extend_from_slice(v);
            }
            let shape = vec![1, g, seq_len, dim];
            let mask_shape = vec![1, g, seq_len];
            let bindings = bind_sequence(&l.graph, shape, data, mask_shape, input, tokens_per_window)?;
            let refs: Vec<(&str, Binding<'_>)> = bindings.iter()
                .map(|(n, b)| (n.as_str(), borrow(b))).collect();
            let (oshape, values) = l.model.run_bound(&refs, out_name(&l.graph))
                .context("running the sequence head")?;

            if oshape.len() < 2 || oshape[0] != 1 {
                bail!("sequence stage returned unexpected shape {oshape:?} (expected [1, seq, ...])");
            }
            *done = (*done + input.n()).min(total);
            if progress(*done, total).is_break() {
                return Ok(None);
            }
            // Leading axis is the batch of 1; rows are the token axis.
            let tail: Vec<usize> = oshape.iter().skip(2).copied().collect();
            Ok(Some(Flow::Rows { tail, values }))
        }
    }
}

/// Drive `call` over batches of windows, concatenating the outputs and checking that every
/// batch agreed on the shape of one row.
fn run_batched(
    n_windows: usize,
    batch:     usize,
    done:      &mut usize,
    total:     usize,
    progress:  &mut dyn FnMut(usize, usize) -> ControlFlow<()>,
    mut call:  impl FnMut(usize, usize) -> Result<(Vec<usize>, Vec<f32>)>,
) -> Result<Option<(Vec<usize>, Vec<f32>)>> {
    let mut values: Vec<f32> = Vec::new();
    let mut tail: Option<Vec<usize>> = None;
    let mut at = 0usize;

    while at < n_windows {
        let take = batch.min(n_windows - at);
        let (oshape, vals) = call(at, take)
            .with_context(|| format!("running windows {at}..{}", at + take))?;

        if oshape.first().copied() != Some(take) {
            bail!("model returned output shape {oshape:?} for a batch of {take} window(s)");
        }
        // Drop the leading (window) axis: what remains describes one row.
        let this: Vec<usize> = oshape.iter().skip(1).copied().collect();
        match &tail {
            None => tail = Some(this),
            Some(prev) if prev != &this => {
                bail!("the model changed its output shape between batches: {prev:?} vs {this:?}");
            }
            Some(_) => {}
        }
        values.extend(vals);
        at += take;
        *done = (*done + take).min(total);
        if progress(*done, total).is_break() { return Ok(None); }
    }
    Ok(Some((tail.unwrap_or_default(), values)))
}

/// Bind a whole-tensor stage: each binding takes either the full concatenated block or one
/// named group's rows, per [`InputBinding::group`].
fn bind_windows(
    graph: &GraphRef,
    input: &dyn BatchSource,
    start: usize,
    take:  usize,
) -> Result<Vec<(String, OwnedBinding)>> {
    let by_name: HashMap<&str, &Range<usize>> =
        input.groups().iter().map(|(n, r)| (n.as_str(), r)).collect();

    graph.inputs.iter().map(|b| {
        let rows = match &b.group {
            None => 0..input.n_rows(),
            Some(g) => (*by_name.get(g.as_str())
                .with_context(|| format!("binding names group \"{g}\", which the contract \
                                          did not produce"))?).clone(),
        };
        Ok((b.name.clone(), owned_binding(b, input, &rows, start, take)))
    }).collect()
}

/// Bind a per-group stage to one specific group's rows.
fn bind_group(
    graph: &GraphRef,
    input: &dyn BatchSource,
    rows:  &Range<usize>,
    start: usize,
    take:  usize,
) -> Result<Vec<(String, OwnedBinding)>> {
    Ok(graph.inputs.iter()
        .map(|b| (b.name.clone(), owned_binding(b, input, rows, start, take)))
        .collect())
}

/// Bind the sequence head: the stacked embeddings, plus a real per-(group, token) mask
/// that marks both empty zero-padded groups and `pad_last` trailing tokens as padding.
fn bind_sequence(
    graph:             &GraphRef,
    shape:             Vec<usize>,
    data:              Vec<f32>,
    mask_shape:        Vec<usize>,
    input:             &dyn BatchSource,
    tokens_per_window: usize,
) -> Result<Vec<(String, OwnedBinding)>> {
    let g_count = mask_shape.get(1).copied().unwrap_or(0);
    let seq_len = mask_shape.get(2).copied().unwrap_or(0);
    let channel_mask = input.channel_mask();
    let valid_len = input.valid_len();
    let window_len = input.window_len();
    let group_real: Vec<bool> = (0..g_count).map(|gi| {
        input.groups().get(gi).is_some_and(|(_, rows)| {
            rows.clone().any(|r| channel_mask.get(r).copied().unwrap_or(false))
        })
    }).collect();
    let token_real: Vec<bool> = (0..seq_len).map(|tok| {
        if tokens_per_window == 0 || window_len == 0 {
            return true;
        }
        let w = tok / tokens_per_window;
        let k = tok % tokens_per_window;
        let valid = valid_len.get(w).copied().unwrap_or(window_len);
        valid > 0 && k * window_len < valid * tokens_per_window
    }).collect();

    let mut out = Vec::with_capacity(graph.inputs.len());
    let mut data = Some(data);
    for b in &graph.inputs {
        let bound = match &b.role {
            InputRole::Data => OwnedBinding::F32 {
                shape: shape.clone(),
                data:  data.take().context("a sequence stage binds exactly one data input")?,
            },
            InputRole::Mask { padding_is_true } => {
                let n = mask_shape.iter().product();
                mask_binding(b.dtype, mask_shape.clone(), n, |idx| {
                    let gi = if seq_len > 0 { idx / seq_len } else { 0 };
                    let ti = if seq_len > 0 { idx % seq_len } else { 0 };
                    let is_real = group_real.get(gi).copied().unwrap_or(false)
                        && token_real.get(ti).copied().unwrap_or(false);
                    is_real != *padding_is_true
                })
            }
            role => bail!("input role {role:?} is only supported on Windows / PerGroup stages, not Sequence stages"),
        };
        out.push((b.name.clone(), bound));
    }
    if data.is_some() {
        bail!("sequence stage declares no Data input binding");
    }
    Ok(out)
}

/// A binding that owns its data, so it can outlive the borrow list built for `run_bound`.
enum OwnedBinding {
    Tensor(Tensor),
    F32 { shape: Vec<usize>, data: Vec<f32> },
    Bool { shape: Vec<usize>, data: Vec<bool> },
    I64 { shape: Vec<usize>, data: Vec<i64> },
}

fn borrow(b: &OwnedBinding) -> Binding<'_> {
    match b {
        OwnedBinding::Tensor(t) => Binding::Tensor(t),
        OwnedBinding::F32 { shape, data } =>
            Binding::F32 { shape: shape.as_slice(), data: data.as_slice() },
        OwnedBinding::Bool { shape, data } =>
            Binding::Bool { shape: shape.as_slice(), data: data.as_slice() },
        OwnedBinding::I64 { shape, data } =>
            Binding::I64 { shape: shape.as_slice(), data: data.as_slice() },
    }
}

fn out_name(graph: &GraphRef) -> Option<&str> {
    Some(graph.output.as_str()).filter(|s| !s.is_empty())
}

fn normalize_vocab_key(s: &str) -> String {
    let up = s.trim().to_ascii_uppercase();
    let up = up.strip_prefix("EEG ").unwrap_or(&up);
    let up = up
        .strip_suffix("-REF")
        .or_else(|| up.strip_suffix("-AVG"))
        .or_else(|| up.strip_suffix("-LE"))
        .unwrap_or(up);
    up.chars().filter(|c| c.is_ascii_alphanumeric()).collect()
}

/// Build one binding's value for a batch of windows over `rows`.
fn owned_binding(
    b:     &InputBinding,
    input: &dyn BatchSource,
    rows:  &Range<usize>,
    start: usize,
    take:  usize,
) -> OwnedBinding {
    match &b.role {
        InputRole::Data => OwnedBinding::Tensor(input.slice_rows(rows, start, take)),
        // Per-row validity, repeated for every window in the batch.  Our mask is
        // `true = real`; a graph exported from a PyTorch `key_padding_mask` wants the
        // opposite, and `padding_is_true` is what keeps the two straight.
        InputRole::Mask { padding_is_true } => {
            let channel_mask = input.channel_mask();
            let real: Vec<bool> = rows.clone()
                .map(|r| channel_mask.get(r).copied().unwrap_or(false)).collect();
            let n = take * real.len();
            mask_binding(b.dtype, vec![take, real.len()], n,
                         |i| real[i % real.len()] != *padding_is_true)
        }
        InputRole::Coords { frame, bipolar, unbatched } => {
            let scale = frame.scale();
            let pos_src = match bipolar {
                BipolarCoordRule::Midpoint => input.row_pos(),
                BipolarCoordRule::Anode    => input.row_anode_pos(),
            };
            let c = rows.len();
            let mut one = Vec::with_capacity(c * 3);
            for r in rows.clone() {
                let [x, y, z] = pos_src.get(r).and_then(|p| *p).unwrap_or([0.0, 0.0, 0.0]);
                one.push(x * scale);
                one.push(y * scale);
                one.push(z * scale);
            }
            if *unbatched {
                OwnedBinding::F32 { shape: vec![c, 3], data: one }
            } else {
                let mut data = Vec::with_capacity(take * one.len());
                for _ in 0..take {
                    data.extend_from_slice(&one);
                }
                OwnedBinding::F32 { shape: vec![take, c, 3], data }
            }
        }
        InputRole::VocabIds { vocab, unknown_id, unbatched } => {
            let keys: Vec<String> = vocab.iter().map(|v| normalize_vocab_key(v)).collect();
            let src = input.row_source();
            let one: Vec<i64> = rows
                .clone()
                .map(|r| {
                    let Some(name) = src.get(r).and_then(|o| o.as_deref()) else {
                        return *unknown_id;
                    };
                    let nk = normalize_vocab_key(name);
                    keys.iter()
                        .position(|k| !k.is_empty() && k == &nk)
                        .map_or(*unknown_id, |idx| idx as i64)
                })
                .collect();
            int_ids_binding(b.dtype, &one, take, *unbatched)
        }
        InputRole::ChannelKind { map, default_id, unbatched } => {
            let kinds = input.row_kind();
            let one: Vec<i64> = rows
                .clone()
                .map(|r| {
                    let Some(k) = kinds.get(r) else { return *default_id };
                    let kname = format!("{k:?}");
                    map.iter()
                        .find(|(mk, _)| mk.eq_ignore_ascii_case(&kname))
                        .map_or(*default_id, |(_, &id)| id)
                })
                .collect();
            int_ids_binding(b.dtype, &one, take, *unbatched)
        }
    }
}

fn int_ids_binding(dtype: BindDtype, one: &[i64], take: usize, unbatched: bool) -> OwnedBinding {
    let c = one.len();
    let (shape, ids) = if unbatched {
        (vec![c], one.to_vec())
    } else {
        let mut data = Vec::with_capacity(take * c);
        for _ in 0..take {
            data.extend_from_slice(one);
        }
        (vec![take, c], data)
    };
    match dtype {
        BindDtype::F32 => OwnedBinding::F32 {
            shape,
            data: ids.into_iter().map(|v| v as f32).collect(),
        },
        BindDtype::Bool => OwnedBinding::Bool {
            shape,
            data: ids.into_iter().map(|v| v != 0).collect(),
        },
        BindDtype::I64 => OwnedBinding::I64 { shape, data: ids },
    }
}

/// A mask in whichever element type the graph declared.
fn mask_binding(
    dtype: BindDtype,
    shape: Vec<usize>,
    n:     usize,
    value: impl Fn(usize) -> bool,
) -> OwnedBinding {
    match dtype {
        BindDtype::Bool => OwnedBinding::Bool {
            shape, data: (0..n).map(value).collect() },
        BindDtype::F32 => OwnedBinding::F32 {
            shape, data: (0..n).map(|i| if value(i) { 1.0 } else { 0.0 }).collect() },
        BindDtype::I64 => OwnedBinding::I64 {
            shape, data: (0..n).map(|i| if value(i) { 1 } else { 0 }).collect() },
    }
}

/// Take `take` windows starting at `start`, narrowed to `rows` on the channel axis — the
/// batch slice a stage actually feeds.  Row-major `[N, C, inner…]`, so one window's row is
/// one contiguous run.
///
/// Slicing straight out of the concatenated tensor (rather than materialising a whole
/// group first) is what keeps peak memory proportional to the batch instead of the night.
fn slice_rows(input: &ModelInput, rows: &Range<usize>, start: usize, take: usize) -> Tensor {
    let shape = &input.tensor.shape;
    let c     = shape.get(1).copied().unwrap_or(0);
    let inner = shape[2..].iter().product::<usize>();
    let take  = take.min(input.n.saturating_sub(start));

    let mut out_shape = shape.clone();
    if out_shape.len() > 1 {
        out_shape[0] = take;
        out_shape[1] = rows.len();
    }

    fn gather_slice<T: Copy>(src: &[T], start: usize, take: usize, c: usize, inner: usize, rows: &Range<usize>) -> Vec<T> {
        let mut v = Vec::with_capacity(take * rows.len() * inner);
        for w in start..start + take {
            for r in rows.clone() {
                let base = (w * c + r) * inner;
                v.extend_from_slice(&src[base..base + inner]);
            }
        }
        v
    }
    let data = match &input.tensor.data {
        TensorData::F32(src) => TensorData::F32(gather_slice(src, start, take, c, inner, rows)),
        TensorData::F16(src) => TensorData::F16(gather_slice(src, start, take, c, inner, rows)),
    };
    Tensor { shape: out_shape, data }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::dsp::Normalize;
    use crate::infer::graphs::{mean_classifier_bytes, two_input_bytes};
    use crate::infer::onnx::skip_without_runtime;
    use crate::infer::manifest::{ChannelSelect, GroupSpec, InputSpec, OnMissing,
                                 OutputKind, OutputSpec, MANIFEST_VERSION};
    use crate::infer::tensorize::{Applied, ChannelRef, Recording};
    use crate::infer::{tensorize, Dtype, TensorData};
    use crate::signal::ChannelKind;

    /// Load a pipeline whose graphs come from memory rather than disk, keyed by the
    /// manifest's file names (empty = the single v1 graph).
    fn pipeline(m: &ModelManifest, graphs: &[(&str, Vec<u8>)]) -> Pipeline {
        Pipeline::load_with(m, |file| {
            let bytes = graphs.iter().find(|(n, _)| *n == file)
                .unwrap_or_else(|| panic!("no graph for \"{file}\""));
            OnnxModel::from_bytes(&bytes.1)
        }).expect("pipeline loads")
    }

    /// Slicing a batch out of the window axis keeps the trailing axes intact.
    #[test]
    fn slice_rows_takes_a_contiguous_batch() {
        let input = ModelInput {
            tensor: Tensor { shape: vec![4, 2, 3],
                             data: TensorData::F32((0..24).map(|i| i as f32).collect()) },
            n: 4, valid_len: vec![3; 4], channel_mask: vec![true; 2],
            row_source: vec![Some("a".into()), Some("b".into())],
            row_pos: vec![None; 2], row_anode_pos: vec![None; 2],
            row_kind: vec![ChannelKind::Eeg; 2], event_labels: Vec::new(),
            groups: vec![("g".into(), 0..2)], starts: vec![0, 3, 6, 9],
            window_len: 3, sfreq: 1.0, adaptations: Vec::new(),
        };
        let s = slice_rows(&input, &(0..2), 1, 2);
        assert_eq!(s.shape, vec![2, 2, 3]);
        assert_eq!(s.data.as_f32().unwrap(), &(6..18).map(|i| i as f32).collect::<Vec<_>>()[..]);

        // A batch running past the end is clamped, not panicking.
        let s = slice_rows(&input, &(0..2), 3, 8);
        assert_eq!(s.shape, vec![1, 2, 3]);
        assert_eq!(s.data.as_f32().unwrap(), &[18.0, 19.0, 20.0, 21.0, 22.0, 23.0]);

        // Narrowing to one row picks that row out of every window.
        let s = slice_rows(&input, &(1..2), 0, 2);
        assert_eq!(s.shape, vec![2, 1, 3]);
        assert_eq!(s.data.as_f32().unwrap(), &[3.0, 4.0, 5.0, 9.0, 10.0, 11.0]);
    }

    /// Channels whose per-window means make the winning class obvious: three "classes"
    /// (rows), each dominant in a different window.
    fn staged_channels() -> Vec<Vec<f32>> {
        let hot = [ [9.0f32, 9.0, 9.0, 9.0], [0.0, 0.0, 0.0, 0.0], [0.0, 0.0, 0.0, 0.0] ];
        let mut rows = vec![Vec::new(); 3];
        for w in 0..3 {
            for (r, row) in rows.iter_mut().enumerate() {
                row.extend_from_slice(&hot[(r + 3 - w) % 3]);
            }
        }
        rows
    }

    fn class_manifest(sfreq: f32, multi: bool) -> ModelManifest {
        let sel = |k| ChannelSelect::Kinds { kinds: vec![k] };
        let groups = if multi {
            vec![
                GroupSpec { name: "a".into(), count: Some(3), select: sel(ChannelKind::Eeg),
                            on_missing: OnMissing::Pad, input_name: "a".into(), optional: false },
                GroupSpec { name: "b".into(), count: Some(3), select: sel(ChannelKind::Ecg),
                            on_missing: OnMissing::Pad, input_name: "b".into(), optional: false },
            ]
        } else {
            vec![GroupSpec { name: "a".into(), count: Some(3), select: sel(ChannelKind::Eeg),
                             on_missing: OnMissing::Pad, input_name: String::new(), optional: false }]
        };
        ModelManifest {
            version: MANIFEST_VERSION,
            name:    "mean-classifier".into(),
            backend: Default::default(),
            input:   InputSpec { sfreq_hz: sfreq, window_s: 1.0, hop_s: 1.0, pad_last: false,
                                 patch: None, normalize: Normalize::Off, clamp: Some(16.0),
                                 dtype: Dtype::F32, input_name: String::new(),
                                 ..InputSpec::default() },
            groups,
            min_groups: None,
            stages:  Vec::new(),
            output:  OutputSpec { kind: OutputKind::Logits, dim: 3,
                                  labels: ["W", "N", "R"].iter().map(|s| s.to_string()).collect(),
                                  output_name: String::new(), span_s: None, presentation: None },
            license: None, source: None, verified: None,
        }
    }

    fn staged_input(m: &ModelManifest, multi: bool) -> (Vec<Vec<f32>>, ModelInput) {
        let a = staged_channels();
        let b: Vec<Vec<f32>> = vec![vec![1.0; 12], vec![0.0; 12], vec![0.0; 12]];
        let data: Vec<Vec<f32>> = if multi { a.iter().chain(&b).cloned().collect() } else { a };
        let names = ["a0", "a1", "a2", "b0", "b1", "b2"];
        let refs: Vec<ChannelRef<'_>> = data.iter().enumerate().map(|(i, s)| ChannelRef::new(
            names[i],
            if i < 3 { ChannelKind::Eeg } else { ChannelKind::Ecg },
            s,
        )).collect();
        let rec = Recording::new(&refs, 4.0, Applied::default());
        let input = tensorize(&rec, m).expect("recording meets the contract");
        (data.clone(), input)
    }

    /// **The v1 path, end to end**: channels → tensorize → run a real ONNX model → decode
    /// to labelled, wall-clock-anchored predictions.  A manifest naming no stages must keep
    /// working exactly as it did before pipelines existed.
    #[test]
    fn v1_manifest_scores_a_recording_end_to_end() {
        if skip_without_runtime("v1_manifest_scores_a_recording_end_to_end") { return; }
        let m = class_manifest(4.0, false);
        let (_d, input) = staged_input(&m, false);
        assert_eq!(input.tensor.shape, vec![3, 3, 4]);

        let mut p = pipeline(&m, &[("", mean_classifier_bytes(3, 4))]);
        let mut seen = Vec::new();
        let preds = p.run(&input, DEFAULT_BATCH,
                          &mut |d, t| { seen.push((d, t)); ControlFlow::Continue(()) })
            .expect("scores").expect("not cancelled");

        assert_eq!(preds.len(), 3);
        assert_eq!(preds.items.iter().map(|p| p.label(&preds.labels)).collect::<Vec<_>>(),
                   vec!["W", "N", "R"]);
        assert_eq!((preds.items[0].start_s, preds.items[0].end_s), (0.0, 1.0));
        assert_eq!((preds.items[2].start_s, preds.items[2].end_s), (2.0, 3.0));
        assert!(preds.items[0].score > 0.99, "score {}", preds.items[0].score);
        assert!((preds.items[0].probs.iter().sum::<f32>() - 1.0).abs() < 1e-5);
        assert_eq!(seen.last(), Some(&(3, 3)), "progress reports completion");
    }

    /// Asking to stop yields `Ok(None)`: no predictions, and **no error** — a user
    /// cancelling something they started is not a failure to report back to them.
    ///
    /// Batch size 1 so there are three cancellation points and the first one is provably
    /// the one that takes effect; a run that only checked after the last batch would still
    /// return `None` and look correct here.
    #[test]
    fn cancelling_stops_the_run_without_erroring() {
        if skip_without_runtime("cancelling_stops_the_run_without_erroring") { return; }
        let m = class_manifest(4.0, false);
        let (_d, input) = staged_input(&m, false);
        let mut p = pipeline(&m, &[("", mean_classifier_bytes(3, 4))]);

        let mut calls = 0;
        let out = p.run(&input, 1, &mut |_, _| { calls += 1; ControlFlow::Break(()) })
            .expect("cancelling is not an error");

        assert!(out.is_none(), "a cancelled run yields no predictions");
        assert_eq!(calls, 1, "stops at the first cancellation point, not after the last batch");
    }

    /// Continuing forever is the ordinary path, and must be indistinguishable from the
    /// old unconditional callback.
    #[test]
    fn never_cancelling_scores_everything() {
        if skip_without_runtime("never_cancelling_scores_everything") { return; }
        let m = class_manifest(4.0, false);
        let (_d, input) = staged_input(&m, false);
        let mut p = pipeline(&m, &[("", mean_classifier_bytes(3, 4))]);
        let preds = p.run(&input, 1, &mut |_, _| ControlFlow::Continue(()))
            .unwrap().expect("not cancelled");
        assert_eq!(preds.len(), 3);
    }

    /// Batching must not change the answer — the whole point of it being an execution
    /// detail.  Feeding one window at a time gives identical predictions.
    #[test]
    fn batching_does_not_change_the_result() {
        if skip_without_runtime("batching_does_not_change_the_result") { return; }
        let m = class_manifest(4.0, false);
        let (_d, input) = staged_input(&m, false);
        let run = |batch| {
            let mut p = pipeline(&m, &[("", mean_classifier_bytes(3, 4))]);
            p.run(&input, batch, &mut |_, _| ControlFlow::Continue(())).unwrap().unwrap()
        };
        let all = run(64);
        assert_eq!(all, run(1));
        assert_eq!(all, run(2), "the batch boundary is genuinely exercised");
    }

    /// **The claim behind the deleted padding workaround.**  A previous version padded
    /// every batch to a fixed width because a short final batch was believed to *hang*
    /// ONNX Runtime.  It does not: a graph with a symbolic batch axis accepts a different
    /// shape on each call and returns.  This test fails by timing out if that ever regresses.
    #[test]
    fn a_session_accepts_a_changing_batch_shape() {
        if skip_without_runtime("a_session_accepts_a_changing_batch_shape") { return; }
        let mut model = OnnxModel::from_bytes(&mean_classifier_bytes(3, 4)).unwrap();
        let mut last = Vec::new();
        for n in [4usize, 1, 7, 2, 1, 5] {
            let t = Tensor { shape: vec![n, 3, 4],
                             data: TensorData::F32(vec![1.0; n * 3 * 4]) };
            let (shape, vals) = model.run_f32("x", &t)
                .unwrap_or_else(|e| panic!("batch of {n} failed: {e:#}"));
            assert_eq!(shape, vec![n, 3], "batch of {n}");
            assert_eq!(vals.len(), n * 3);
            last = vals;
        }
        // And the values are still right after all that reshaping.
        assert!(last.iter().all(|v| (v - 1.0).abs() < 1e-6), "{last:?}");
    }

    /// A v1 multimodal graph takes one tensor per group in a **single** call — the runner
    /// binds each group's rows to its own named input.
    #[test]
    fn v1_multi_input_graph_gets_one_tensor_per_group() {
        if skip_without_runtime("v1_multi_input_graph_gets_one_tensor_per_group") { return; }
        let m = class_manifest(4.0, true);
        assert!(m.is_multi_input());
        let (_d, input) = staged_input(&m, true);
        assert_eq!(input.tensor.shape, vec![3, 6, 4]);
        assert_eq!(input.group_rows("b"), Some(3..6));

        let mut p = pipeline(&m, &[("", two_input_bytes(3, 4))]);
        let preds = p.run(&input, DEFAULT_BATCH, &mut |_, _| ControlFlow::Continue(()))
                     .unwrap().expect("not cancelled");
        assert_eq!(preds.items.iter().map(|p| p.label(&preds.labels)).collect::<Vec<_>>(),
                   vec!["W", "N", "R"]);
    }

    /// A manifest naming an output the graph does not have fails fast at load time
    /// with a clear message rather than silently reading a different tensor.
    #[test]
    fn unknown_output_name_errors() {
        if skip_without_runtime("unknown_output_name_errors") { return; }
        let mut m = class_manifest(4.0, false);
        m.output.output_name = "not_a_real_output".into();
        let bytes = mean_classifier_bytes(3, 4);
        let err = Pipeline::load_with(&m, |_| OnnxModel::from_bytes(&bytes)).err()
            .expect("unknown output name must fail fast at load");
        assert!(format!("{err:#}").contains("not_a_real_output"), "{err:#}");
    }

    #[test]
    fn resolve_graph_path_rejects_traversal_and_absolute_paths() {
        let dir = std::env::temp_dir();
        assert!(resolve_graph_path(&dir, "../escape.onnx").is_err());
        assert!(resolve_graph_path(&dir, "/etc/passwd").is_err());
        assert!(resolve_graph_path(&dir, "sub\\bad.onnx").is_err());
        assert!(resolve_graph_path(&dir, "").is_err());
        assert!(resolve_graph_path(&dir, "encoder.onnx").is_ok());
    }

    #[test]
    fn f16_pipeline_matches_f32_within_parity_tolerance() {
        if skip_without_runtime("f16_pipeline_matches_f32_within_parity_tolerance") { return; }
        let m_f32 = class_manifest(4.0, false);
        let mut m_f16 = m_f32.clone();
        m_f16.input.dtype = crate::infer::Dtype::F16;

        let (_d32, in_f32) = staged_input(&m_f32, false);
        let (_d16, in_f16) = staged_input(&m_f16, false);
        assert!(matches!(in_f16.tensor.data, TensorData::F16(_)));

        let mut p_f32 = pipeline(&m_f32, &[("", mean_classifier_bytes(3, 4))]);
        let mut p_f16 = pipeline(&m_f16, &[("", crate::infer::graphs::mean_classifier_f16_bytes(3, 4))]);

        let preds_f32 = p_f32.run(&in_f32, DEFAULT_BATCH, &mut |_, _| ControlFlow::Continue(()))
            .unwrap().expect("f32 run");
        let preds_f16 = p_f16.run(&in_f16, DEFAULT_BATCH, &mut |_, _| ControlFlow::Continue(()))
            .unwrap().expect("f16 run");

        assert_eq!(preds_f32.items.len(), preds_f16.items.len());
        let mut max_abs = 0.0f32;
        for (a, b) in preds_f32.items.iter().zip(preds_f16.items.iter()) {
            assert_eq!(a.class, b.class, "F16 predicted class must match F32");
            max_abs = max_abs.max((a.score - b.score).abs());
            for (pa, pb) in a.probs.iter().zip(b.probs.iter()) {
                max_abs = max_abs.max((pa - pb).abs());
            }
        }
        assert!(max_abs <= 1e-2, "F16 vs F32 max_abs {max_abs} exceeded 1e-2 parity gate");
    }

    #[test]
    fn f16_window_norm_normalizes_before_quantizing() {
        let mut m = class_manifest(4.0, false);
        m.input.dtype = crate::infer::Dtype::F16;
        m.input.prep.get_or_insert_with(Default::default).window_norm =
            Some(crate::infer::WindowNorm::ZScore { clamp: Some(10.0) });

        // Amplitudes well above binary16 max (65504) would overflow to Inf if cast before norm.
        let ch0 = vec![100_000.0f32, 100_002.0, 100_004.0, 100_006.0];
        let ch1 = vec![200_000.0f32, 200_001.0, 200_002.0, 200_003.0];
        let ch2 = vec![-100_000.0f32, -100_002.0, -100_004.0, -100_006.0];
        let refs = [
            ChannelRef::new("A", ChannelKind::Eeg, &ch0),
            ChannelRef::new("B", ChannelKind::Eeg, &ch1),
            ChannelRef::new("C", ChannelKind::Eeg, &ch2),
        ];
        let rec = Recording::new(&refs, 4.0, Applied::default());
        let input = tensorize(&rec, &m).expect("F16 + window_norm tensorize");
        let bits = input.tensor.data.as_f16_bits().expect("F16 output");
        assert!(!bits.is_empty());
        for &b in bits {
            let v = crate::infer::f16_to_f32(b);
            assert!(v.is_finite(), "expected finite normalized F16 value, got {v}");
        }
    }

    #[test]
    fn foundation_model_coords_vocab_and_kind_bindings_build_accurately() {
        let ch0 = vec![1.0f32; 8];
        let ch1 = vec![2.0f32; 8];
        let ch2 = vec![3.0f32; 8];
        let refs = [
            ChannelRef::new("EEG C3-REF", ChannelKind::Eeg, &ch0),
            ChannelRef::new("FP1-F7", ChannelKind::Eeg, &ch1),
            ChannelRef::new("EOG-L", ChannelKind::Eog, &ch2),
        ];
        let rec = Recording::new(&refs, 4.0, Applied::default());
        let mut m = class_manifest(4.0, false);
        m.groups[0].select = ChannelSelect::Kinds { kinds: vec![ChannelKind::Eeg, ChannelKind::Eog] };
        let input = tensorize(&rec, &m).expect("tensorize");

        // 1. Coords: Midpoint vs Anode for bipolar FP1-F7, scaled to Millimeters (85.0).
        let b_mid = InputBinding {
            name: "coords_mid".into(),
            role: InputRole::Coords {
                frame: crate::infer::CoordFrame::Millimeters,
                bipolar: BipolarCoordRule::Midpoint,
                unbatched: true,
            },
            dtype: BindDtype::F32,
            group: None,
        };
        let b_anode = InputBinding {
            name: "coords_anode".into(),
            role: InputRole::Coords {
                frame: crate::infer::CoordFrame::Millimeters,
                bipolar: BipolarCoordRule::Anode,
                unbatched: true,
            },
            dtype: BindDtype::F32,
            group: None,
        };
        let OwnedBinding::F32 { shape: sm, data: dm } = owned_binding(&b_mid, &input, &(0..3), 0, 2) else {
            panic!("expected F32 coords");
        };
        let OwnedBinding::F32 { shape: sa, data: da } = owned_binding(&b_anode, &input, &(0..3), 0, 2) else {
            panic!("expected F32 anode coords");
        };
        assert_eq!(sm, vec![3, 3]);
        assert_eq!(sa, vec![3, 3]);
        // Row 0 (C3) has non-zero 10-20 coord; row 1 (FP1-F7) midpoint != anode; row 2 (EOG-L) = [0,0,0].
        assert!(dm[0..3].iter().any(|&v| v.abs() > 1.0));
        assert_ne!(&dm[3..6], &da[3..6], "bipolar midpoint and anode coordinates must differ");
        assert_eq!(&dm[6..9], &[0.0, 0.0, 0.0]);

        // 2. VocabIds: normalized lookup (`EEG C3-REF` -> `C3` = 1; unknown -> 0).
        let b_vocab = InputBinding {
            name: "ch_ids".into(),
            role: InputRole::VocabIds {
                vocab: vec!["UNK".into(), "C3".into(), "FP1F7".into()],
                unknown_id: 0,
                unbatched: true,
            },
            dtype: BindDtype::I64,
            group: None,
        };
        let OwnedBinding::I64 { shape: sv, data: dv } = owned_binding(&b_vocab, &input, &(0..3), 0, 2) else {
            panic!("expected I64 vocab ids");
        };
        assert_eq!(sv, vec![3]);
        assert_eq!(dv, vec![1, 2, 0]);

        // 3. ChannelKind: Eeg -> 10, Eog -> 20.
        let mut km = std::collections::BTreeMap::new();
        km.insert("Eeg".into(), 10);
        km.insert("Eog".into(), 20);
        let b_kind = InputBinding {
            name: "kinds".into(),
            role: InputRole::ChannelKind { map: km, default_id: 99, unbatched: false },
            dtype: BindDtype::I64,
            group: None,
        };
        let OwnedBinding::I64 { shape: sk, data: dk } = owned_binding(&b_kind, &input, &(0..3), 0, 2) else {
            panic!("expected I64 kind ids");
        };
        assert_eq!(sk, vec![2, 3]);
        assert_eq!(dk, vec![10, 10, 20, 10, 10, 20]);
    }

    #[test]
    fn triggered_segmentation_extracts_baseline_corrected_epochs() {
        // 10 s at 10 Hz = 100 samples; channel has DC offset 100.0 + step +5.0 after onset.
        let mut s = vec![100.0f32; 100];
        for v in &mut s[50..60] {
            *v = 105.0; // event at t = 5.0s -> samples 50..60
        }
        let refs = [ChannelRef::new("C3", ChannelKind::Eeg, &s)];
        let rec = Recording::new(&refs, 10.0, Applied::default());
        let mut m = class_manifest(10.0, false);
        m.groups[0].count = Some(1);
        m.input.segmentation = crate::infer::Segmentation::Triggered {
            labels:     vec!["Target".into()],
            tmin_s:     -0.5,
            tmax_s:     0.5,
            baseline_s: Some((-0.5, 0.0)),
        };
        let compiled = m.compile(&rec).expect("compile");
        let mut prep = compiled.prepare(&rec);
        let anns = vec![
            crate::io::Annotation { onset_s: 0.1, duration_s: 0.0, text: "Target".into() }, // too early, skipped
            crate::io::Annotation { onset_s: 2.0, duration_s: 0.0, text: "Distractor".into() }, // label mismatch
            crate::io::Annotation { onset_s: 5.0, duration_s: 0.0, text: "Target".into() }, // fits [4.5, 5.5)
        ];
        let n_ep = prep.apply_triggered_events(&anns, &m.input.segmentation);
        assert_eq!(n_ep, 1);
        assert_eq!(prep.event_labels, vec![Some("Target".to_string())]);
        let batch = prep.slice_batch(&(0..1), 0, 1);
        let vals = batch.data.as_f32().unwrap();
        assert_eq!(vals.len(), 10);
        // Pre-onset baseline [0..5) was 100.0 -> subtracted to ~0.0; post-onset [5..10) -> ~5.0.
        for &v in &vals[0..5] {
            assert!(v.abs() < 1e-4, "expected ~0 baseline, got {v}");
        }
        for &v in &vals[5..10] {
            assert!((v - 5.0).abs() < 1e-4, "expected ~5.0 post-onset, got {v}");
        }
    }

    #[test]
    fn pipeline_run_embeddings_returns_window_vectors() {
        if skip_without_runtime("pipeline_run_embeddings_returns_window_vectors") { return; }
        let mut m = class_manifest(4.0, false);
        m.output.kind = OutputKind::Embedding;
        m.output.labels.clear();
        let (_d, input) = staged_input(&m, false);
        let mut p = pipeline(&m, &[("", mean_classifier_bytes(3, 4))]);
        let embs = p
            .run_embeddings(&input, DEFAULT_BATCH, &mut |_, _| ControlFlow::Continue(()))
            .expect("run_embeddings")
            .expect("not cancelled");
        assert_eq!(embs.dim, 3);
        assert_eq!(embs.items.len(), 3);
        assert!((embs.items[0].vector[0] - 9.0).abs() < 1e-4);
        assert!((embs.items[1].vector[1] - 9.0).abs() < 1e-4);
        assert!((embs.items[2].vector[2] - 9.0).abs() < 1e-4);
    }

    #[test]
    fn bind_sequence_marks_padded_groups_and_pad_last_tails() {
        let input = ModelInput {
            tensor:       Tensor { shape: vec![2, 2, 4], data: TensorData::F32(vec![0.0; 16]) },
            n:            2,
            valid_len:    vec![4, 2],                 // second window is half-padded
            channel_mask: vec![true, false],          // group 0 real, group 1 all-padded
            row_source:   vec![Some("C3".into()), None],
            row_pos:      vec![None, None],
            row_anode_pos: vec![None, None],
            row_kind:     vec![ChannelKind::Eeg, ChannelKind::Misc],
            event_labels: Vec::new(),
            groups:       vec![("g0".into(), 0..1), ("g1".into(), 1..2)],
            starts:       vec![0, 4],
            window_len:   4,
            sfreq:        1.0,
            adaptations:  Vec::new(),
        };
        let graph = GraphRef {
            file: "seq.onnx".into(),
            output: "logits".into(),
            inputs: vec![
                InputBinding { name: "x".into(), role: InputRole::Data, dtype: BindDtype::F32, group: None },
                InputBinding {
                    name: "mask".into(),
                    role: InputRole::Mask { padding_is_true: true },
                    dtype: BindDtype::F32,
                    group: None,
                },
            ],
        };
        // 2 windows × 2 tokens/window = 4 tokens; token 3 lies wholly in the padded tail of window 1.
        let bound = bind_sequence(&graph, vec![1, 2, 4, 2], vec![0.0; 16], vec![1, 2, 4], &input, 2)
            .expect("bind_sequence");
        let OwnedBinding::F32 { data: mask, .. } = &bound[1].1 else { panic!("expected f32 mask") };
        // Group 0 (real): tokens 0,1,2 real (0.0), token 3 padded (1.0).
        // Group 1 (all-padded): all 4 tokens padded (1.0).
        assert_eq!(mask, &[0.0, 0.0, 0.0, 1.0,  1.0, 1.0, 1.0, 1.0]);
    }

    #[test]
    fn v2_per_group_with_single_channel_and_sequence_scores_end_to_end() {
        if skip_without_runtime("v2_per_group_with_single_channel_and_sequence_scores_end_to_end") { return; }
        use crate::infer::graphs::{group_encoder_bytes, sequence_head_bytes};
        use crate::infer::manifest::StageSpec;

        // 2 groups: "multi" (2 channels → uses `graph` with bool mask), "solo" (1 channel → uses `single_channel`).
        let m = ModelManifest {
            version: MANIFEST_VERSION,
            name:    "v2-synth".into(),
            backend: Default::default(),
            input:   InputSpec {
                sfreq_hz: 3.0, window_s: 1.0, hop_s: 1.0, pad_last: false,
                patch: None, normalize: Normalize::Off, clamp: None,
                dtype: Dtype::F32, input_name: String::new(), ..InputSpec::default()
            },
            groups: vec![
                GroupSpec {
                    name: "multi".into(), count: None,
                    select: ChannelSelect::Kinds { kinds: vec![ChannelKind::Eeg] },
                    on_missing: OnMissing::Error, input_name: String::new(), optional: false,
                },
                GroupSpec {
                    name: "solo".into(), count: None,
                    select: ChannelSelect::Kinds { kinds: vec![ChannelKind::Ecg] },
                    on_missing: OnMissing::Error, input_name: String::new(), optional: false,
                },
            ],
            min_groups: None,
            stages: vec![
                StageSpec {
                    id: "encode".into(),
                    kind: StageKind::PerGroup {
                        graph: GraphRef {
                            file: "enc.onnx".into(),
                            output: "embedding".into(),
                            inputs: vec![
                                InputBinding { name: "x".into(), role: InputRole::Data, dtype: BindDtype::F32, group: None },
                                InputBinding { name: "mask".into(), role: InputRole::Mask { padding_is_true: true }, dtype: BindDtype::Bool, group: None },
                            ],
                        },
                        single_channel: Some(GraphRef {
                            file: "enc_1ch.onnx".into(),
                            output: "embedding".into(),
                            inputs: vec![
                                InputBinding { name: "x".into(), role: InputRole::Data, dtype: BindDtype::F32, group: None },
                            ],
                        }),
                    },
                },
                StageSpec {
                    id: "stage".into(),
                    kind: StageKind::Sequence {
                        graph: GraphRef {
                            file: "seq.onnx".into(),
                            output: "logits".into(),
                            inputs: vec![
                                InputBinding { name: "x".into(), role: InputRole::Data, dtype: BindDtype::F32, group: None },
                                InputBinding { name: "mask".into(), role: InputRole::Mask { padding_is_true: true }, dtype: BindDtype::F32, group: None },
                            ],
                        },
                    },
                },
            ],
            output: OutputSpec {
                kind: OutputKind::Logits, dim: 3,
                labels: vec!["W".into(), "N".into(), "R".into()],
                output_name: "logits".into(), span_s: Some(1.0), presentation: None,
            },
            license: None, source: None, verified: None,
        };

        // 2 windows × 3 samples/window: window 0 peaks at sample 0 ("W"), window 1 peaks at sample 2 ("R").
        let s0 = vec![10.0f32, 0.0, 0.0,  0.0, 0.0, 10.0];
        let s1 = vec![10.0f32, 0.0, 0.0,  0.0, 0.0, 10.0];
        let s2 = vec![10.0f32, 0.0, 0.0,  0.0, 0.0, 10.0];
        let refs = [
            ChannelRef::new("C3",  ChannelKind::Eeg, &s0),
            ChannelRef::new("C4",  ChannelKind::Eeg, &s1),
            ChannelRef::new("ECG", ChannelKind::Ecg, &s2),
        ];
        let input = tensorize(&Recording::new(&refs, 3.0, Applied::default()), &m).expect("tensorize");
        let mut p = pipeline(&m, &[
            ("enc.onnx",     group_encoder_bytes(3, true)),
            ("enc_1ch.onnx", group_encoder_bytes(3, false)),
            ("seq.onnx",     sequence_head_bytes(3)),
        ]);
        let preds = p.run(&input, 1, &mut |_, _| ControlFlow::Continue(()))
            .expect("v2 pipeline runs")
            .expect("not cancelled");
        assert_eq!(preds.len(), 2);
        assert_eq!(preds.items[0].label(&preds.labels), "W");
        assert_eq!(preds.items[1].label(&preds.labels), "R");
        assert_eq!((preds.items[0].start_s, preds.items[0].end_s), (0.0, 1.0));
        assert_eq!((preds.items[1].start_s, preds.items[1].end_s), (1.0, 2.0));
    }

    #[test]
    fn v2_per_group_skips_empty_optional_group_and_masks_in_sequence() {
        if skip_without_runtime("v2_per_group_skips_empty_optional_group_and_masks_in_sequence") { return; }
        use crate::infer::graphs::{group_encoder_bytes, sequence_head_bytes};
        use crate::infer::manifest::StageSpec;

        // Group 0 ("missing_opt") is optional and empty; group 1 ("solo") has 1 real channel.
        let m = ModelManifest {
            version: MANIFEST_VERSION,
            name:    "v2-opt-synth".into(),
            backend: Default::default(),
            input:   InputSpec {
                sfreq_hz: 3.0, window_s: 1.0, hop_s: 1.0, pad_last: false,
                patch: None, normalize: Normalize::Off, clamp: None,
                dtype: Dtype::F32, input_name: String::new(), ..InputSpec::default()
            },
            groups: vec![
                GroupSpec {
                    name: "missing_opt".into(), count: None,
                    select: ChannelSelect::Kinds { kinds: vec![ChannelKind::Resp] },
                    on_missing: OnMissing::Error, input_name: String::new(), optional: true,
                },
                GroupSpec {
                    name: "solo".into(), count: None,
                    select: ChannelSelect::Kinds { kinds: vec![ChannelKind::Eeg] },
                    on_missing: OnMissing::Error, input_name: String::new(), optional: false,
                },
            ],
            min_groups: Some(1),
            stages: vec![
                StageSpec {
                    id: "encode".into(),
                    kind: StageKind::PerGroup {
                        graph: GraphRef {
                            file: "enc.onnx".into(),
                            output: "embedding".into(),
                            inputs: vec![
                                InputBinding { name: "x".into(), role: InputRole::Data, dtype: BindDtype::F32, group: None },
                                InputBinding { name: "mask".into(), role: InputRole::Mask { padding_is_true: true }, dtype: BindDtype::Bool, group: None },
                            ],
                        },
                        single_channel: Some(GraphRef {
                            file: "enc_1ch.onnx".into(),
                            output: "embedding".into(),
                            inputs: vec![
                                InputBinding { name: "x".into(), role: InputRole::Data, dtype: BindDtype::F32, group: None },
                            ],
                        }),
                    },
                },
                StageSpec {
                    id: "stage".into(),
                    kind: StageKind::Sequence {
                        graph: GraphRef {
                            file: "seq.onnx".into(),
                            output: "logits".into(),
                            inputs: vec![
                                InputBinding { name: "x".into(), role: InputRole::Data, dtype: BindDtype::F32, group: None },
                                InputBinding { name: "mask".into(), role: InputRole::Mask { padding_is_true: true }, dtype: BindDtype::F32, group: None },
                            ],
                        },
                    },
                },
            ],
            output: OutputSpec {
                kind: OutputKind::Logits, dim: 3,
                labels: vec!["W".into(), "N".into(), "R".into()],
                output_name: "logits".into(), span_s: Some(1.0), presentation: None,
            },
            license: None, source: None, verified: None,
        };

        let s0 = vec![10.0f32, 0.0, 0.0,  0.0, 0.0, 10.0];
        let refs = [ChannelRef::new("C3", ChannelKind::Eeg, &s0)];
        let input = tensorize(&Recording::new(&refs, 3.0, Applied::default()), &m).expect("tensorize");
        assert_eq!(input.groups[0].1, 0..0);
        assert_eq!(input.groups[1].1, 0..1);

        let mut p = pipeline(&m, &[
            ("enc.onnx",     group_encoder_bytes(3, true)),
            ("enc_1ch.onnx", group_encoder_bytes(3, false)),
            ("seq.onnx",     sequence_head_bytes(3)),
        ]);
        let preds = p.run(&input, 1, &mut |_, _| ControlFlow::Continue(()))
            .expect("v2 pipeline with omitted optional group runs")
            .expect("not cancelled");
        assert_eq!(preds.len(), 2);
        assert_eq!(preds.items[0].label(&preds.labels), "W");
        assert_eq!(preds.items[1].label(&preds.labels), "R");
    }

    #[test]
    fn biot_auto_bipolar_matches_native_bipolar_logits() {
        let manifest_path = std::path::Path::new("models/chbmit/manifest.json");
        let graph_path    = std::path::Path::new("models/chbmit/classifier.onnx");
        if !manifest_path.is_file() || !graph_path.is_file() {
            eprintln!("skipping biot_auto_bipolar_matches_native_bipolar_logits: local BIOT model absent");
            return;
        }
        if skip_without_runtime("biot_auto_bipolar_matches_native_bipolar_logits") { return; }

        let m: ModelManifest = serde_json::from_str(&std::fs::read_to_string(manifest_path).unwrap()).unwrap();
        let mono_names = [
            "Fp1", "F7", "T7", "P7", "O1", "Fp2", "F8", "T8",
            "P8", "O2", "F3", "C3", "P3", "F4", "C4", "P4",
        ];
        let pairs = [
            ("FP1-F7", 0, 1), ("F7-T7", 1, 2), ("T7-P7", 2, 3), ("P7-O1", 3, 4),
            ("FP2-F8", 5, 6), ("F8-T8", 6, 7), ("T8-P8", 7, 8), ("P8-O2", 8, 9),
            ("FP1-F3", 0, 10), ("F3-C3", 10, 11), ("C3-P3", 11, 12), ("P3-O1", 12, 4),
            ("FP2-F4", 5, 13), ("F4-C4", 13, 14), ("C4-P4", 14, 15), ("P4-O2", 15, 9),
        ];
        let n = 2000usize; // 10 s at 200 Hz
        let mono_data: Vec<Vec<f32>> = (0..16).map(|ci| {
            let f = 2.0 + ci as f32 * 1.1;
            (0..n).map(|t| (2.0 * std::f32::consts::PI * f * t as f32 / 200.0).sin() * 25.0).collect()
        }).collect();
        let mono_refs: Vec<ChannelRef<'_>> = mono_names.iter().zip(&mono_data)
            .map(|(nm, d)| ChannelRef::new(nm, ChannelKind::Eeg, d))
            .collect();
        let mono_rec = Recording::new(&mono_refs, 200.0, Applied::default());
        let mono_plan = m.compile(&mono_rec).expect("BIOT compiles on monopolar 10-20");
        assert!(mono_plan.adaptations.contains(&crate::infer::Adaptation::BipolarDerived {
            group: "eeg16".into(), derived: 16, total: 16,
        }));
        let mono_in = mono_plan.run(&mono_rec);

        let bip_data: Vec<Vec<f32>> = pairs.iter()
            .map(|&(_, a, b)| mono_data[a].iter().zip(&mono_data[b]).map(|(va, vb)| va - vb).collect())
            .collect();
        let bip_refs: Vec<ChannelRef<'_>> = pairs.iter().zip(&bip_data)
            .map(|(&(nm, _, _), d)| ChannelRef::new(nm, ChannelKind::Eeg, d))
            .collect();
        let bip_rec = Recording::new(&bip_refs, 200.0, Applied::default());
        let bip_plan = m.compile(&bip_rec).expect("BIOT compiles on native bipolar");
        assert!(bip_plan.is_exact());
        let bip_in = bip_plan.run(&bip_rec);

        let mut pipe = Pipeline::load(&m, manifest_path.parent().unwrap()).expect("load BIOT");
        let p_mono = pipe.run(&mono_in, 1, &mut |_, _| ControlFlow::Continue(())).unwrap().unwrap();
        let p_bip  = pipe.run(&bip_in,  1, &mut |_, _| ControlFlow::Continue(())).unwrap().unwrap();
        assert_eq!(p_mono.items.len(), p_bip.items.len());
        let mut max_diff = 0.0_f32;
        for (a, b) in p_mono.items.iter().zip(&p_bip.items) {
            for (pa, pb) in a.probs.iter().zip(&b.probs) {
                max_diff = max_diff.max((pa - pb).abs());
            }
        }
        assert!(max_diff < 1e-5, "BIOT auto-bipolar vs native parity max_diff={max_diff}");
    }

    #[test]
    fn sleepfm_staging_mask_invariance_gate() {
        let staging_path = std::path::Path::new("models/sleepfm/staging.onnx");
        if !staging_path.is_file() {
            eprintln!("skipping sleepfm_staging_mask_invariance_gate: models/sleepfm/staging.onnx absent");
            return;
        }
        if skip_without_runtime("sleepfm_staging_mask_invariance_gate") { return; }

        let mut model = OnnxModel::from_path(staging_path).expect("load SleepFM staging.onnx");
        let (g, seq, dim) = (4usize, 4usize, 128usize);
        let base_x = |fill_g1: f32, fill_g23: f32| -> Vec<f32> {
            let mut x = vec![0.0_f32; g * seq * dim];
            // Group 0 (BAS): deterministic non-zero signal
            for ti in 0..seq {
                for di in 0..dim {
                    x[ti * dim + di] = ((ti * 31 + di * 7) % 19) as f32 * 0.05 - 0.4;
                }
            }
            for ti in 0..seq {
                for di in 0..dim {
                    x[(seq + ti) * dim + di] = fill_g1;
                    x[(2 * seq + ti) * dim + di] = fill_g23;
                    x[(3 * seq + ti) * dim + di] = fill_g23;
                }
            }
            x
        };
        let run_case = |model: &mut OnnxModel, x: &[f32], mask: &[f32]| -> Vec<f32> {
            let (_, out) = model.run_bound(
                &[
                    ("x",    Binding::F32 { shape: &[1, g, seq, dim], data: x }),
                    ("mask", Binding::F32 { shape: &[1, g, seq],      data: mask }),
                ],
                Some("logits"),
            ).expect("run staging.onnx");
            out
        };

        // Case 1: mask group 1 (RESP) = 1.0, vary its input 0.0 vs +50.0.
        let mut mask_g1 = vec![0.0_f32; g * seq];
        for ti in 0..seq { mask_g1[seq + ti] = 1.0; }
        let out_a = run_case(&mut model, &base_x(0.0,  0.1), &mask_g1);
        let out_b = run_case(&mut model, &base_x(50.0, 0.1), &mask_g1);
        let finite_1 = out_a.iter().chain(&out_b).all(|v| v.is_finite());
        let diff_1 = out_a.iter().zip(&out_b).map(|(a, b)| (a - b).abs()).fold(0.0_f32, f32::max);

        // Case 2: mask groups 1, 2, 3 (BAS-only) = 1.0, vary their input 0.0 vs +50.0.
        let mut mask_bas_only = vec![0.0_f32; g * seq];
        for gi in 1..g {
            for ti in 0..seq { mask_bas_only[gi * seq + ti] = 1.0; }
        }
        let out_c = run_case(&mut model, &base_x(0.0,  0.0),  &mask_bas_only);
        let out_d = run_case(&mut model, &base_x(50.0, 50.0), &mask_bas_only);
        let finite_2 = out_c.iter().chain(&out_d).all(|v| v.is_finite());
        let diff_2 = out_c.iter().zip(&out_d).map(|(a, b)| (a - b).abs()).fold(0.0_f32, f32::max);

        // Positive control: when group 1 (RESP) is UNMASKED (`0.0`), changing its input
        // from 0.0 to +50.0 must genuinely move the logits (proving `mask = 1.0` is active).
        let mask_none = vec![0.0_f32; g * seq];
        let out_u0 = run_case(&mut model, &base_x(0.0,  0.1), &mask_none);
        let out_u1 = run_case(&mut model, &base_x(50.0, 0.1), &mask_none);
        let diff_unmasked = out_u0.iter().zip(&out_u1).map(|(a, b)| (a - b).abs()).fold(0.0_f32, f32::max);

        eprintln!(
            "SleepFM staging.onnx mask gate: unmasked Δ={diff_unmasked:.3e}; \
             single-masked finite={finite_1} max|Δ|={diff_1:.3e}; \
             BAS-only finite={finite_2} max|Δ|={diff_2:.3e}"
        );
        assert!(finite_1 && finite_2, "staging.onnx produced non-finite logits under masking");
        assert!(diff_unmasked > 1e-2, "unmasked RESP had no effect (Δ={diff_unmasked:.3e})");
        assert!(diff_1 < 1e-4, "single-masked RESP was not invariant: max|Δ|={diff_1:.3e}");
        assert!(diff_2 < 1e-4, "BAS-only masking was not invariant: max|Δ|={diff_2:.3e}");
    }

    #[test]
    fn run_streaming_matches_full_run_across_batch_sizes() {
        if skip_without_runtime("run_streaming_matches_full_run_across_batch_sizes") { return; }
        let m = ModelManifest {
            version: MANIFEST_VERSION,
            name:    "stream-parity".into(),
            backend: Default::default(),
            input:   InputSpec {
                sfreq_hz:  10.0,
                window_s:  1.0,
                hop_s:     0.5,
                pad_last:  true,
                normalize: Normalize::Off,
                clamp:     None,
                dtype:     Dtype::F32,
                ..InputSpec::default()
            },
            groups: vec![GroupSpec {
                name:       "eeg".into(),
                count:      Some(2),
                select:     ChannelSelect::Kinds { kinds: vec![ChannelKind::Eeg] },
                on_missing: OnMissing::Pad,
                input_name: String::new(),
                optional:   false,
            }],
            min_groups: None,
            stages:     Vec::new(),
            output:     OutputSpec {
                kind:         OutputKind::Logits,
                dim:          2,
                labels:       vec!["neg".into(), "pos".into()],
                output_name:  String::new(),
                span_s:       None,
                presentation: None,
            },
            license: None, source: None, verified: None,
        };
        let graph = mean_classifier_bytes(2, 10);
        let sig: Vec<f32> = (0..45).map(|i| (i as f32 * 0.23).sin() * 5.0 - 0.3).collect();
        let refs = [ChannelRef::new("C3", ChannelKind::Eeg, &sig)];
        let rec = Recording::new(&refs, 10.0, Applied::default());
        let plan = m.compile(&rec).unwrap();
        let full_in = plan.run(&rec);
        let prep = plan.prepare(&rec);

        let mut p_full = pipeline(&m, &[("", graph.clone())]);
        let expected = p_full.run(&full_in, 3, &mut |_, _| ControlFlow::Continue(()))
            .unwrap().unwrap();

        for batch in [1, 2, 7] {
            let mut p_stream = pipeline(&m, &[("", graph.clone())]);
            let got = p_stream.run_streaming(&prep, batch, &mut |_, _| ControlFlow::Continue(()))
                .unwrap().unwrap();
            assert_eq!(got.items.len(), expected.items.len());
            for (g, e) in got.items.iter().zip(&expected.items) {
                assert_eq!(g.class, e.class);
                assert!((g.start_s - e.start_s).abs() < 1e-9);
                assert!((g.end_s - e.end_s).abs() < 1e-9);
                for (&a, &b) in g.probs.iter().zip(&e.probs) {
                    assert!((a - b).abs() < 1e-6, "batch={batch} mismatch {a} vs {b}");
                }
            }
        }
    }
}
