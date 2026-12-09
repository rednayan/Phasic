//! Embedding storage, disk caching, and pure-Rust few-shot probes for
//! `OutputKind::Embedding` foundation models (e.g. CBraMod, LaBraM, REVE, LUNA).

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::time::Duration;

use anyhow::{bail, Context, Result};
use sha2::{Digest, Sha256};

use crate::infer::predict::{Prediction, Predictions};
use crate::infer::tensorize::SignalProvenance;
use crate::io::Annotation;

pub const EMBEDDING_BUNDLE_VERSION: u32 = 1;

/// One window's embedding vector anchored to the recording timeline.
#[derive(Clone, Debug, PartialEq)]
pub struct EmbeddingWindow {
    pub window:      usize,
    pub start_s:     f64,
    pub end_s:       f64,
    pub event_label: Option<String>,
    pub vector:      Vec<f32>,
}

/// Complete set of window embeddings produced by an `OutputKind::Embedding` model.
#[derive(Clone, Debug)]
pub struct Embeddings {
    pub model_name: String,
    pub dim:        usize,
    pub items:      Vec<EmbeddingWindow>,
}

#[derive(serde::Serialize, serde::Deserialize)]
struct WindowMetaJson {
    window:      usize,
    start_s:     f64,
    end_s:       f64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    event_label: Option<String>,
}

#[derive(serde::Serialize, serde::Deserialize)]
struct BundleJson {
    schema_version: u32,
    model_name:     String,
    dim:            usize,
    count:          usize,
    values_file:    String,
    sha256:         String,
    windows:        Vec<WindowMetaJson>,
}

impl Embeddings {
    pub fn len(&self) -> usize {
        self.items.len()
    }

    pub fn is_empty(&self) -> bool {
        self.items.is_empty()
    }

    /// Save raw little-endian `f32` matrix (`<stem>.embeddings.f32`) and verified JSON sidecar
    /// (`<stem>.embeddings.json`).
    pub fn save_bundle(&self, stem: &Path) -> Result<(PathBuf, PathBuf)> {
        if let Some(parent) = stem.parent() {
            if !parent.as_os_str().is_empty() {
                std::fs::create_dir_all(parent)
                    .with_context(|| format!("creating {}", parent.display()))?;
            }
        }
        let f32_path = PathBuf::from(format!("{}.embeddings.f32", stem.display()));
        let json_path = PathBuf::from(format!("{}.embeddings.json", stem.display()));
        let values_file = f32_path
            .file_name()
            .and_then(|s| s.to_str())
            .context("invalid embedding file name")?
            .to_string();

        let mut bytes = Vec::with_capacity(self.items.len() * self.dim * 4);
        let mut hasher = Sha256::new();
        for w in &self.items {
            if w.vector.len() != self.dim {
                bail!(
                    "embedding window {} has len {}, expected {}",
                    w.window,
                    w.vector.len(),
                    self.dim
                );
            }
            for &v in &w.vector {
                let b = v.to_le_bytes();
                bytes.extend_from_slice(&b);
                hasher.update(b);
            }
        }
        let sha256 = format!("{:x}", hasher.finalize());
        std::fs::write(&f32_path, &bytes)
            .with_context(|| format!("writing {}", f32_path.display()))?;

        let meta = BundleJson {
            schema_version: EMBEDDING_BUNDLE_VERSION,
            model_name:     self.model_name.clone(),
            dim:            self.dim,
            count:          self.items.len(),
            values_file,
            sha256,
            windows: self
                .items
                .iter()
                .map(|w| WindowMetaJson {
                    window:      w.window,
                    start_s:     w.start_s,
                    end_s:       w.end_s,
                    event_label: w.event_label.clone(),
                })
                .collect(),
        };
        let text = serde_json::to_string_pretty(&meta)? + "\n";
        std::fs::write(&json_path, text)
            .with_context(|| format!("writing {}", json_path.display()))?;
        Ok((f32_path, json_path))
    }

    /// Load an embedding bundle from `<stem>.embeddings.json`, verifying `values_file` safety,
    /// SHA-256 digest, and `[count, dim]` byte length.
    pub fn load_bundle(json_path: &Path) -> Result<Self> {
        let text = std::fs::read_to_string(json_path)
            .with_context(|| format!("reading {}", json_path.display()))?;
        let meta: BundleJson = serde_json::from_str(&text)
            .with_context(|| format!("parsing {}", json_path.display()))?;
        if meta.schema_version != EMBEDDING_BUNDLE_VERSION {
            bail!("unsupported embedding bundle schema_version {}", meta.schema_version);
        }
        if meta.values_file.contains('/')
            || meta.values_file.contains('\\')
            || meta.values_file.contains("..")
            || meta.values_file.is_empty()
        {
            bail!("unsafe values_file path in embedding bundle: {:?}", meta.values_file);
        }
        if meta.windows.len() != meta.count {
            bail!("window metadata count {} != {}", meta.windows.len(), meta.count);
        }
        let dir = json_path.parent().unwrap_or(Path::new("."));
        let f32_path = dir.join(&meta.values_file);
        let raw = std::fs::read(&f32_path)
            .with_context(|| format!("reading {}", f32_path.display()))?;
        let expected_bytes = meta
            .count
            .checked_mul(meta.dim)
            .and_then(|n| n.checked_mul(4))
            .context("embedding byte size overflow")?;
        if raw.len() != expected_bytes {
            bail!("embedding file size {} != expected {}", raw.len(), expected_bytes);
        }
        let got_sha = format!("{:x}", Sha256::digest(&raw));
        if got_sha != meta.sha256.to_ascii_lowercase() {
            bail!(
                "embedding SHA-256 mismatch: expected {}, got {got_sha}",
                meta.sha256
            );
        }
        let mut items = Vec::with_capacity(meta.count);
        for (idx, w) in meta.windows.into_iter().enumerate() {
            let base = idx * meta.dim * 4;
            let mut vec = Vec::with_capacity(meta.dim);
            for d in 0..meta.dim {
                let off = base + d * 4;
                vec.push(f32::from_le_bytes([raw[off], raw[off + 1], raw[off + 2], raw[off + 3]]));
            }
            items.push(EmbeddingWindow {
                window:      w.window,
                start_s:     w.start_s,
                end_s:       w.end_s,
                event_label: w.event_label,
                vector:      vec,
            });
        }
        Ok(Self {
            model_name: meta.model_name,
            dim:        meta.dim,
            items,
        })
    }

    /// Return the top-`k` most cosine-similar windows to `query_idx` (excluding itself).
    pub fn nearest_windows(&self, query_idx: usize, k: usize) -> Vec<(usize, f32)> {
        let Some(q) = self.items.get(query_idx) else {
            return Vec::new();
        };
        let mut scored: Vec<(usize, f32)> = self
            .items
            .iter()
            .enumerate()
            .filter(|&(i, _)| i != query_idx)
            .map(|(i, w)| (i, cosine_similarity(&q.vector, &w.vector)))
            .collect();
        scored.sort_by(|a, b| b.1.total_cmp(&a.1));
        scored.truncate(k);
        scored
    }

    /// Build a compact `bands × cols` per-band z-scored visual summary (`[-1.0, 1.0]`) and
    /// per-window L2 norms for fast UI heatmap rendering.
    pub fn build_preview(&self, max_cols: usize, max_bands: usize) -> EmbeddingPreview {
        let norms: Vec<f32> = self
            .items
            .iter()
            .map(|w| {
                let sum_sq: f64 = w.vector.iter().map(|&v| (v as f64) * (v as f64)).sum();
                sum_sq.sqrt() as f32
            })
            .collect();
        let n = self.items.len();
        let dim = self.dim;
        if n == 0 || dim == 0 {
            return EmbeddingPreview { cols: 0, bands: 0, z_grid: Vec::new(), norms };
        }
        let cols = n.min(max_cols.max(1));
        let bands = dim.min(max_bands.max(1));
        let mut raw_grid = vec![0.0f64; bands * cols];
        for c in 0..cols {
            let w0 = c * n / cols;
            let w1 = ((c + 1) * n / cols).max(w0 + 1).min(n);
            for b in 0..bands {
                let d0 = b * dim / bands;
                let d1 = ((b + 1) * dim / bands).max(d0 + 1).min(dim);
                let mut acc = 0.0f64;
                let mut cnt = 0usize;
                for w in w0..w1 {
                    let vec = &self.items[w].vector;
                    let hi = d1.min(vec.len());
                    for &v in &vec[d0.min(hi)..hi] {
                        if v.is_finite() {
                            acc += v as f64;
                            cnt += 1;
                        }
                    }
                }
                raw_grid[b * cols + c] = if cnt > 0 { acc / cnt as f64 } else { 0.0 };
            }
        }
        let mut z_grid = vec![0.0f32; bands * cols];
        for b in 0..bands {
            let row = &raw_grid[b * cols..(b + 1) * cols];
            let mean = row.iter().sum::<f64>() / cols as f64;
            let var = row.iter().map(|&v| (v - mean) * (v - mean)).sum::<f64>() / cols as f64;
            let std = var.sqrt();
            if std > 1e-9 {
                for (c, &v) in row.iter().enumerate() {
                    z_grid[b * cols + c] = (((v - mean) / std) / 2.2).clamp(-1.0, 1.0) as f32;
                }
            }
        }
        EmbeddingPreview { cols, bands, z_grid, norms }
    }
}

/// Compact precomputed visual summary (`bands × cols` per-band z-scored activations in
/// `[-1.0, 1.0]` plus per-window L2 norms) for fast, allocation-free UI heatmap rendering.
#[derive(Clone, Debug, Default)]
pub struct EmbeddingPreview {
    pub cols:   usize,
    pub bands:  usize,
    /// Row-major `bands × cols` normalized values in `[-1.0, 1.0]`.
    pub z_grid: Vec<f32>,
    /// L2 norm of each original window vector (`len == raw.len()`).
    pub norms:  Vec<f32>,
}

/// Default per-user embedding cache directory (`<user_dir>/embeddings`).
pub fn default_cache_dir() -> Option<PathBuf> {
    crate::paths::user_dir().map(|d| d.join("embeddings"))
}

/// Deterministic sanitized filename stem for caching embeddings of one `(model, source, edit_sig)`.
pub fn cache_stem(model_name: &str, source_name: Option<&str>, edit_sig: u64) -> String {
    let clean = |s: &str| -> String {
        let out: String = s
            .chars()
            .map(|c| if c.is_ascii_alphanumeric() { c.to_ascii_lowercase() } else { '_' })
            .collect();
        let trimmed = out.trim_matches('_');
        if trimmed.is_empty() { "rec".into() } else { trimmed.chars().take(32).collect() }
    };
    let m = clean(model_name);
    let src = source_name.map(clean).unwrap_or_else(|| "recording".into());
    format!("{m}_{src}_{edit_sig:016x}")
}

/// Cosine similarity between two equal-length vectors (`0.0` if either norm is zero).
pub fn cosine_similarity(a: &[f32], b: &[f32]) -> f32 {
    let mut dot = 0.0f64;
    let mut na = 0.0f64;
    let mut nb = 0.0f64;
    for (&x, &y) in a.iter().zip(b.iter()) {
        let xd = x as f64;
        let yd = y as f64;
        dot += xd * yd;
        na += xd * xd;
        nb += yd * yd;
    }
    let denom = na.sqrt() * nb.sqrt();
    if denom > 1e-12 { (dot / denom) as f32 } else { 0.0 }
}

/// Finished embedding extraction result held by `Pane::Infer`.
#[derive(Clone, Debug)]
pub struct DocEmbeddings {
    pub model:              String,
    pub model_path:         PathBuf,
    pub edit_sig:           u64,
    pub raw:                Embeddings,
    pub preview:            EmbeddingPreview,
    pub adaptations:        Vec<String>,
    pub elapsed:            Duration,
    pub phase_secs:         Option<[Option<f32>; 4]>,
    pub provenance:         SignalProvenance,
    pub profile_name:       Option<String>,
    pub execution_provider: Option<String>,
    pub ep_fallback_note:   Option<String>,
    pub cached_path:        Option<PathBuf>,
}

/// Pure-Rust few-shot probe family trained on top of frozen foundation-model embeddings.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum ProbeKind {
    /// L2-normalized class prototypes (works even with 1 example per class).
    #[default]
    CosineCentroid,
    /// Dual L2-regularized linear ridge classifier (`O(N_labeled^3)`, instant on high-D embeddings).
    RidgeLinear,
}

impl ProbeKind {
    pub const fn label(self) -> &'static str {
        match self {
            Self::CosineCentroid => "Cosine prototype",
            Self::RidgeLinear    => "Ridge linear",
        }
    }
}

/// One supervision pair linking an embedding window to a class index.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct LabeledExample {
    pub window_idx: usize,
    pub class_idx:  usize,
}

/// Derive labeled training examples for `embs` from recording annotations (skipping `bad_` markers).
pub fn label_windows_from_annotations(
    embs:             &Embeddings,
    anns:             &[Annotation],
    min_overlap_frac: f64,
) -> (Vec<String>, Vec<LabeledExample>) {
    let mut raw_pairs: Vec<(usize, String)> = Vec::new();

    for (wi, w) in embs.items.iter().enumerate() {
        if let Some(lbl) = w.event_label.as_deref().map(str::trim).filter(|s| !s.is_empty()) {
            if !crate::infer::predict::is_bad_annotation(lbl) {
                raw_pairs.push((wi, lbl.to_string()));
            }
            continue;
        }
        let w_dur = (w.end_s - w.start_s).max(1e-9);
        let mut best: Option<(f64, String)> = None;
        for ann in anns {
            let txt = ann.text.trim();
            if txt.is_empty() || crate::infer::predict::is_bad_annotation(txt) {
                continue;
            }
            let overlap = if ann.duration_s <= 1e-9 {
                if ann.onset_s >= w.start_s && ann.onset_s < w.end_s {
                    w_dur
                } else {
                    0.0
                }
            } else {
                let lo = w.start_s.max(ann.onset_s);
                let hi = w.end_s.min(ann.onset_s + ann.duration_s);
                (hi - lo).max(0.0)
            };
            if overlap >= min_overlap_frac * w_dur && best.as_ref().is_none_or(|(b, _)| overlap > *b) {
                best = Some((overlap, txt.to_string()));
            }
        }
        if let Some((_, lbl)) = best {
            raw_pairs.push((wi, lbl));
        }
    }

    let mut label_map: BTreeMap<String, usize> = BTreeMap::new();
    for (_, lbl) in &raw_pairs {
        label_map.entry(lbl.clone()).or_insert(0);
    }
    let labels: Vec<String> = label_map.keys().cloned().collect();
    for (ci, lbl) in labels.iter().enumerate() {
        label_map.insert(lbl.clone(), ci);
    }
    let examples: Vec<LabeledExample> = raw_pairs
        .into_iter()
        .map(|(window_idx, lbl)| LabeledExample {
            window_idx,
            class_idx: label_map[&lbl],
        })
        .collect();
    (labels, examples)
}

#[derive(Clone, Debug)]
enum ProbeParams {
    Cosine { prototypes: Vec<Vec<f32>>, temperature: f32 },
    Linear { mean: Vec<f32>, weights: Vec<Vec<f32>>, bias: Vec<f32> },
}

/// A fitted few-shot probe that projects [`Embeddings`] onto a standard [`Predictions`] lane.
#[derive(Clone, Debug)]
pub struct TrainedProbe {
    pub kind:         ProbeKind,
    pub labels:       Vec<String>,
    pub n_labeled:    usize,
    pub class_counts: Vec<usize>,
    pub loo_accuracy: Option<f32>,
    params:           ProbeParams,
}

impl TrainedProbe {
    /// Fit a probe on `examples` and compute leave-one-out accuracy when every class has ≥ 2 samples
    /// and `examples.len() <= 200`.
    pub fn fit(
        embs:     &Embeddings,
        labels:   Vec<String>,
        examples: &[LabeledExample],
        kind:     ProbeKind,
    ) -> Result<Self> {
        let n_classes = labels.len();
        if n_classes < 2 {
            bail!("probe needs at least 2 distinct labeled classes (found {n_classes})");
        }
        if embs.dim == 0 || embs.items.is_empty() {
            bail!("cannot fit probe on empty embeddings");
        }
        let mut class_counts = vec![0usize; n_classes];
        for ex in examples {
            if ex.window_idx >= embs.items.len() {
                bail!("labeled window index {} out of range", ex.window_idx);
            }
            if ex.class_idx >= n_classes {
                bail!("class index {} out of range", ex.class_idx);
            }
            class_counts[ex.class_idx] += 1;
        }
        if class_counts.contains(&0) {
            bail!("every class must have at least 1 labeled example");
        }

        let params = fit_params(embs, n_classes, examples, kind)?;

        let loo_accuracy = if examples.len() <= 200 && class_counts.iter().all(|&c| c >= 2) {
            let mut correct = 0usize;
            for hold in 0..examples.len() {
                let subset: Vec<LabeledExample> = examples
                    .iter()
                    .enumerate()
                    .filter(|&(i, _)| i != hold)
                    .map(|(_, &e)| e)
                    .collect();
                if let Ok(sub_params) = fit_params(embs, n_classes, &subset, kind) {
                    let logits = score_vector(&sub_params, &embs.items[examples[hold].window_idx].vector);
                    let pred_cls = argmax(&logits);
                    if pred_cls == examples[hold].class_idx {
                        correct += 1;
                    }
                }
            }
            Some(correct as f32 / examples.len() as f32)
        } else {
            None
        };

        Ok(Self {
            kind,
            labels,
            n_labeled: examples.len(),
            class_counts,
            loo_accuracy,
            params,
        })
    }

    /// Project every window in `embs` into a standard [`Predictions`] track for plot rendering & export.
    pub fn predict(&self, embs: &Embeddings) -> Predictions {
        let items = embs
            .items
            .iter()
            .map(|w| {
                let logits = score_vector(&self.params, &w.vector);
                let probs = softmax(&logits);
                let class = argmax(&probs);
                let score = probs.get(class).copied().unwrap_or(0.0);
                Prediction {
                    window:  w.window,
                    start_s: w.start_s,
                    end_s:   w.end_s,
                    class,
                    score,
                    probs,
                }
            })
            .collect();
        Predictions {
            labels: self.labels.clone(),
            items,
        }
    }
}

fn fit_params(
    embs:      &Embeddings,
    n_classes: usize,
    examples:  &[LabeledExample],
    kind:      ProbeKind,
) -> Result<ProbeParams> {
    let dim = embs.dim;
    match kind {
        ProbeKind::CosineCentroid => {
            let mut sums = vec![vec![0.0f64; dim]; n_classes];
            let mut counts = vec![0usize; n_classes];
            for ex in examples {
                let v = &embs.items[ex.window_idx].vector;
                let norm = v.iter().map(|&x| (x as f64) * (x as f64)).sum::<f64>().sqrt();
                let inv = if norm > 1e-12 { 1.0 / norm } else { 0.0 };
                for (dst, &x) in sums[ex.class_idx].iter_mut().zip(v.iter()) {
                    *dst += (x as f64) * inv;
                }
                counts[ex.class_idx] += 1;
            }
            let prototypes: Vec<Vec<f32>> = sums
                .into_iter()
                .zip(counts)
                .map(|(s, c)| {
                    let inv_c = if c > 0 { 1.0 / c as f64 } else { 0.0 };
                    let mean: Vec<f64> = s.into_iter().map(|v| v * inv_c).collect();
                    let norm = mean.iter().map(|&x| x * x).sum::<f64>().sqrt();
                    let inv = if norm > 1e-12 { 1.0 / norm } else { 0.0 };
                    mean.into_iter().map(|v| (v * inv) as f32).collect()
                })
                .collect();
            Ok(ProbeParams::Cosine { prototypes, temperature: 10.0 })
        }
        ProbeKind::RidgeLinear => {
            let n = examples.len();
            let mut mean = vec![0.0f64; dim];
            for ex in examples {
                for (m, &v) in mean.iter_mut().zip(embs.items[ex.window_idx].vector.iter()) {
                    *m += v as f64;
                }
            }
            let inv_n = 1.0 / n as f64;
            for m in &mut mean {
                *m *= inv_n;
            }
            let centered: Vec<Vec<f64>> = examples
                .iter()
                .map(|ex| {
                    embs.items[ex.window_idx]
                        .vector
                        .iter()
                        .zip(mean.iter())
                        .map(|(&v, &m)| v as f64 - m)
                        .collect()
                })
                .collect();

            // Dual ridge: (X X^T + λ I) α = Y_centered (scaled λ to trace/n for scale invariance).
            let mut k_mat = vec![vec![0.0f64; n]; n];
            let mut trace = 0.0f64;
            for i in 0..n {
                for j in i..n {
                    let dot: f64 = centered[i].iter().zip(centered[j].iter()).map(|(a, b)| a * b).sum();
                    k_mat[i][j] = dot;
                    k_mat[j][i] = dot;
                    if i == j {
                        trace += dot;
                    }
                }
            }
            let lambda = (trace / n as f64).max(1e-3) * 0.1;
            for (i, row) in k_mat.iter_mut().enumerate() {
                row[i] += lambda;
            }

            let mut y_mean = vec![0.0f64; n_classes];
            for ex in examples {
                y_mean[ex.class_idx] += inv_n;
            }
            let mut rhs = vec![vec![0.0f64; n_classes]; n];
            for (i, ex) in examples.iter().enumerate() {
                for (c, ym) in y_mean.iter().enumerate() {
                    rhs[i][c] = (if ex.class_idx == c { 1.0 } else { 0.0 }) - *ym;
                }
            }

            let alpha = solve_linear_multi(k_mat, rhs)?;
            let mut weights = vec![vec![0.0f32; dim]; n_classes];
            for (c, w_row) in weights.iter_mut().enumerate() {
                for (d, wd) in w_row.iter_mut().enumerate() {
                    let mut acc = 0.0f64;
                    for i in 0..n {
                        acc += alpha[i][c] * centered[i][d];
                    }
                    *wd = acc as f32;
                }
            }
            let bias: Vec<f32> = y_mean.into_iter().map(|v| v as f32).collect();
            let mean_f32: Vec<f32> = mean.into_iter().map(|v| v as f32).collect();
            Ok(ProbeParams::Linear { mean: mean_f32, weights, bias })
        }
    }
}

/// Gaussian elimination with partial pivoting solving `A X = B` (`A` is `n × n`, `B` is `n × m`).
fn solve_linear_multi(mut a: Vec<Vec<f64>>, mut b: Vec<Vec<f64>>) -> Result<Vec<Vec<f64>>> {
    let n = a.len();
    let m = b.first().map_or(0, Vec::len);
    for col in 0..n {
        let mut piv = col;
        let mut best = a[col][col].abs();
        for (r, row) in a.iter().enumerate().skip(col + 1) {
            let v = row[col].abs();
            if v > best {
                best = v;
                piv = r;
            }
        }
        if best < 1e-12 {
            bail!("singular ridge matrix while fitting linear probe");
        }
        if piv != col {
            a.swap(col, piv);
            b.swap(col, piv);
        }
        let diag = a[col][col];
        for r in (col + 1)..n {
            let factor = a[r][col] / diag;
            if factor == 0.0 {
                continue;
            }
            let (piv_a, rest_a) = a.split_at_mut(r);
            let piv_row_a = &piv_a[col];
            for (dst, &src) in rest_a[0][col..n].iter_mut().zip(&piv_row_a[col..n]) {
                *dst -= factor * src;
            }
            let (piv_b, rest_b) = b.split_at_mut(r);
            let piv_row_b = &piv_b[col];
            for (dst, &src) in rest_b[0][..m].iter_mut().zip(&piv_row_b[..m]) {
                *dst -= factor * src;
            }
        }
    }
    let mut x = vec![vec![0.0f64; m]; n];
    for i in (0..n).rev() {
        let diag = a[i][i];
        for k in 0..m {
            let mut sum = b[i][k];
            for j in (i + 1)..n {
                sum -= a[i][j] * x[j][k];
            }
            x[i][k] = sum / diag;
        }
    }
    Ok(x)
}

fn score_vector(params: &ProbeParams, v: &[f32]) -> Vec<f32> {
    match params {
        ProbeParams::Cosine { prototypes, temperature } => prototypes
            .iter()
            .map(|p| cosine_similarity(v, p) * *temperature)
            .collect(),
        ProbeParams::Linear { mean, weights, bias } => weights
            .iter()
            .zip(bias.iter())
            .map(|(w, &b)| {
                let mut acc = b as f64;
                for ((&x, &mu), &wi) in v.iter().zip(mean.iter()).zip(w.iter()) {
                    acc += ((x - mu) as f64) * (wi as f64);
                }
                (acc * 4.0) as f32
            })
            .collect(),
    }
}

fn softmax(logits: &[f32]) -> Vec<f32> {
    if logits.is_empty() {
        return Vec::new();
    }
    let max = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let exps: Vec<f64> = logits.iter().map(|&v| ((v - max) as f64).exp()).collect();
    let sum: f64 = exps.iter().sum();
    if sum > 0.0 && sum.is_finite() {
        exps.into_iter().map(|e| (e / sum) as f32).collect()
    } else {
        vec![1.0 / logits.len() as f32; logits.len()]
    }
}

fn argmax(vals: &[f32]) -> usize {
    vals.iter()
        .enumerate()
        .max_by(|a, b| a.1.total_cmp(b.1))
        .map_or(0, |(i, _)| i)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn synthetic_embs() -> Embeddings {
        let mut items = Vec::new();
        for i in 0..6 {
            let vec = if i < 3 {
                vec![1.0 + i as f32 * 0.05, 0.05, -0.1, 0.0]
            } else {
                vec![-0.1, 0.05, 1.0 + (i - 3) as f32 * 0.05, 0.0]
            };
            items.push(EmbeddingWindow {
                window:      i,
                start_s:     i as f64 * 2.0,
                end_s:       (i + 1) as f64 * 2.0,
                event_label: None,
                vector:      vec,
            });
        }
        Embeddings { model_name: "TestEncoder".into(), dim: 4, items }
    }

    #[test]
    fn embedding_bundle_round_trip_and_sha256_tamper_rejection() {
        let embs = synthetic_embs();
        let dir = std::env::temp_dir().join(format!("phasic-emb-test-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let stem = dir.join("rec_01");
        let (f32_path, json_path) = embs.save_bundle(&stem).expect("save bundle");
        assert!(f32_path.is_file() && json_path.is_file());

        let loaded = Embeddings::load_bundle(&json_path).expect("load bundle");
        assert_eq!(loaded.model_name, embs.model_name);
        assert_eq!(loaded.dim, embs.dim);
        assert_eq!(loaded.items, embs.items);

        // Tamper a byte in the f32 payload -> SHA-256 must reject.
        let mut raw = std::fs::read(&f32_path).unwrap();
        raw[0] ^= 0xFF;
        std::fs::write(&f32_path, raw).unwrap();
        assert!(Embeddings::load_bundle(&json_path).is_err());

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn cosine_and_ridge_probes_separate_clusters_and_project_predictions() {
        let embs = synthetic_embs();
        let labels = vec!["Alpha".to_string(), "Beta".to_string()];

        // 1-shot cosine prototype works with just 1 example per class.
        let one_shot = vec![
            LabeledExample { window_idx: 0, class_idx: 0 },
            LabeledExample { window_idx: 3, class_idx: 1 },
        ];
        let p_cos = TrainedProbe::fit(&embs, labels.clone(), &one_shot, ProbeKind::CosineCentroid)
            .expect("1-shot cosine probe");
        assert!(p_cos.loo_accuracy.is_none());
        let preds_cos = p_cos.predict(&embs);
        assert_eq!(preds_cos.items.len(), 6);
        assert_eq!(
            preds_cos.items.iter().map(|p| p.class).collect::<Vec<_>>(),
            vec![0, 0, 0, 1, 1, 1]
        );

        // Multi-shot dual ridge achieves 100% LOO accuracy on clean clusters.
        let multi = vec![
            LabeledExample { window_idx: 0, class_idx: 0 },
            LabeledExample { window_idx: 1, class_idx: 0 },
            LabeledExample { window_idx: 2, class_idx: 0 },
            LabeledExample { window_idx: 3, class_idx: 1 },
            LabeledExample { window_idx: 4, class_idx: 1 },
            LabeledExample { window_idx: 5, class_idx: 1 },
        ];
        let p_ridge = TrainedProbe::fit(&embs, labels, &multi, ProbeKind::RidgeLinear)
            .expect("ridge probe");
        assert_eq!(p_ridge.loo_accuracy, Some(1.0));
        let preds_ridge = p_ridge.predict(&embs);
        assert_eq!(
            preds_ridge.items.iter().map(|p| p.class).collect::<Vec<_>>(),
            vec![0, 0, 0, 1, 1, 1]
        );
    }

    #[test]
    fn label_windows_from_annotations_skips_bad_and_uses_max_overlap() {
        let embs = synthetic_embs();
        let anns = vec![
            Annotation { onset_s: 0.0, duration_s: 2.0, text: "bad_motion".into() },
            Annotation { onset_s: 2.0, duration_s: 1.5, text: "Rest".into() },
            Annotation { onset_s: 3.5, duration_s: 0.5, text: "Task".into() },
            Annotation { onset_s: 6.5, duration_s: 0.0, text: "Task".into() }, // point marker in window 3
        ];
        let (labels, ex) = label_windows_from_annotations(&embs, &anns, 0.25);
        assert_eq!(labels, vec!["Rest".to_string(), "Task".to_string()]);
        assert_eq!(ex.len(), 2);
        assert_eq!(ex[0], LabeledExample { window_idx: 1, class_idx: 0 });
        assert_eq!(ex[1], LabeledExample { window_idx: 3, class_idx: 1 });
    }

    #[test]
    fn embedding_preview_bins_and_normalizes_cleanly() {
        let empty = Embeddings { model_name: "m".into(), dim: 0, items: Vec::new() };
        let ep = empty.build_preview(96, 16);
        assert_eq!(ep.cols, 0);
        assert_eq!(ep.bands, 0);
        assert!(ep.z_grid.is_empty());
        assert!(ep.norms.is_empty());

        let embs = synthetic_embs();
        let prev = embs.build_preview(4, 2);
        assert_eq!(prev.cols, 4);
        assert_eq!(prev.bands, 2);
        assert_eq!(prev.z_grid.len(), 8);
        assert_eq!(prev.norms.len(), embs.len());
        assert!(prev.norms.iter().all(|&n| n > 0.0 && n.is_finite()));
        assert!(prev.z_grid.iter().all(|&z| z.is_finite() && (-1.0..=1.0).contains(&z)));
    }
}
