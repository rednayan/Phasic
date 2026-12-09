//! Turning a model's raw output into **predictions over the recording's timeline**.
//!
//! A model emits a numeric block — `[N, classes]` logits, probabilities, or an embedding.
//! On its own that says nothing about *when*; the window geometry that produced it does.
//! This module joins the two: each row of the output is paired with the wall-clock span of
//! the window that produced it (from [`ModelInput::window_span_s`]) and, for a
//! classification head, decoded to a named class.
//!
//! The result is a [`Predictions`] track — the shape a hypnogram, an event lane, or an
//! exported annotation set all read from.  Pure: no runtime, no UI, so the decoding is
//! testable without an ONNX model anywhere in sight.

use super::manifest::{OutputKind, OutputSpec, Presentation};
use super::ModelInput;

/// One window's prediction: when it applies, and what the model said.
#[derive(Clone, PartialEq, Debug)]
pub struct Prediction {
    /// Window index in the [`ModelInput`] that produced this.
    pub window: usize,
    /// Wall-clock span in the recording, in seconds.
    pub start_s: f64,
    pub end_s:   f64,
    /// Winning class index — an index into [`Predictions::labels`].
    pub class:   usize,
    /// Confidence in `[0, 1]`: the winning class's probability after softmax (or as given,
    /// for a head that already emits probabilities).
    pub score:   f32,
    /// The full per-class probability row, same order as [`Predictions::labels`].
    pub probs:   Vec<f32>,
}

impl Prediction {
    /// This window's class name, or `"?"` when the manifest carried no label for it.
    pub fn label<'a>(&self, labels: &'a [String]) -> &'a str {
        labels.get(self.class).map_or("?", String::as_str)
    }
}

/// A decoded prediction track over one recording — the thing a hypnogram draws.
#[derive(Clone, PartialEq, Debug, Default)]
pub struct Predictions {
    /// Class names, index-aligned with [`Prediction::class`].  Copied from the manifest so
    /// the track is self-describing once the model is gone.
    pub labels: Vec<String>,
    pub items:  Vec<Prediction>,
}

impl Predictions {
    pub fn is_empty(&self) -> bool { self.items.is_empty() }
    pub fn len(&self) -> usize { self.items.len() }

    /// Merge consecutive windows that share a class into contiguous spans — what a
    /// hypnogram actually draws (one bar per bout of a stage, not one per epoch).  The
    /// merged span's `score` is the mean of its members', and `probs`/`window` come from
    /// the first.  Windows that overlap (`hop < window`) still merge; the span simply runs
    /// from the first start to the last end.
    pub fn merge_runs(&self) -> Vec<Prediction> {
        let mut out: Vec<Prediction> = Vec::new();
        let mut run = 0usize;   // how many members the current span has
        let mut sum = 0.0_f64;
        for p in &self.items {
            match out.last_mut() {
                Some(prev) if prev.class == p.class && p.start_s <= prev.end_s + 1e-6 => {
                    prev.end_s = prev.end_s.max(p.end_s);
                    run += 1;
                    sum += p.score as f64;
                    prev.score = (sum / run as f64) as f32;
                }
                _ => {
                    out.push(p.clone());
                    run = 1;
                    sum = p.score as f64;
                }
            }
        }
        out
    }

    /// Fraction of total predicted time spent in each class, index-aligned with
    /// [`Predictions::labels`].  Weighted by each prediction's wall-clock duration, so a
    /// model predicting on a finer grid than it reads (SleepFM: 1740 tokens of 5 s) still
    /// sums correctly.  An empty track — or one whose predictions carry no duration —
    /// yields all zeros of the label length.  Time in a class index past the labels (which
    /// a well-formed track never has) is counted in the total but no bucket, so the mix
    /// then sums to less than one rather than inventing a class.
    pub fn class_mix(&self) -> Vec<f32> {
        let mut acc   = vec![0.0f64; self.labels.len()];
        let mut total = 0.0f64;
        for p in &self.items {
            let d = (p.end_s - p.start_s).max(0.0);
            if let Some(slot) = acc.get_mut(p.class) { *slot += d; }
            total += d;
        }
        if total > 0.0 { for a in acc.iter_mut() { *a /= total; } }
        acc.into_iter().map(|x| x as f32).collect()
    }

    /// Mean winning-class confidence across every prediction, in `[0, 1]`.  Zero for an
    /// empty track.  Unweighted (per prediction, not per second) — the headline number a
    /// reader compares against "how sure was it, on average".
    pub fn mean_score(&self) -> f32 {
        if self.items.is_empty() { return 0.0; }
        let sum: f64 = self.items.iter().map(|p| p.score as f64).sum();
        (sum / self.items.len() as f64) as f32
    }

    /// The one class this track predicts *everywhere*, if there is only one.
    ///
    /// A track like this draws as a single edge-to-edge bar, which says nothing.  That is
    /// the expected shape for a **detector** — a binary head trained on rare positives is
    /// usually well-ranked but poorly calibrated, so its winning probability can order the
    /// recording correctly while never once crossing 0.5.  Degenerate here means "argmax
    /// is the wrong lens", not "the model found nothing"; see [`Self::runner_up`].
    pub fn only_class(&self) -> Option<usize> {
        let first = self.items.first()?.class;
        self.items.iter().all(|p| p.class == first).then_some(first)
    }

    /// The class with the highest mean probability *other* than `skip` — what a degenerate
    /// track should plot instead of its argmax.  `None` when there is no other class with a
    /// probability to rank (a single-column head, or an empty track).
    ///
    /// Mean probability rather than peak: one window at p=0.9 in a track that is otherwise
    /// zero is as likely to be an artefact as a finding, whereas the class a model keeps
    /// putting weight on is the one worth showing.
    pub fn runner_up(&self, skip: usize) -> Option<usize> {
        let n = self.items.first()?.probs.len();
        (0..n).filter(|&c| c != skip)
            .map(|c| {
                let mut sum = 0.0_f64;
                let mut cnt = 0usize;
                for p in &self.items {
                    if let Some(&v) = p.probs.get(c) {
                        if v.is_finite() {
                            sum += v as f64;
                            cnt += 1;
                        }
                    }
                }
                (c, if cnt > 0 { sum / cnt as f64 } else { 0.0 })
            })
            .max_by(|a, b| a.1.total_cmp(&b.1))
            .map(|(c, _)| c)
    }

    /// Per-window `(start_s, end_s, p)` for one class — the detector track, drawn as a
    /// curve.  Built from the **unmerged** items on purpose: merging is an argmax
    /// operation, and collapsing runs would erase exactly the variation this shows.
    pub fn class_curve(&self, class: usize) -> Vec<(f64, f64, f32)> {
        self.items.iter()
            .map(|p| (p.start_s, p.end_s, p.probs.get(class).copied().unwrap_or(0.0)))
            .collect()
    }
}

/// Numerically stable softmax over one row.  Subtracting the max first is what keeps
/// `exp` from overflowing on a confident model's logits (a logit of 100 is not unusual and
/// `e^100` is not representable).  An empty row yields an empty row.
pub fn softmax(row: &[f32]) -> Vec<f32> {
    if row.is_empty() { return Vec::new(); }
    if row.iter().any(|v| v.is_nan()) {
        return vec![1.0 / row.len() as f32; row.len()];
    }
    let max = row.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    if max == f32::INFINITY {
        let pos_inf = row.iter().filter(|&&v| v == f32::INFINITY).count();
        let w = 1.0 / pos_inf as f32;
        return row.iter().map(|&v| if v == f32::INFINITY { w } else { 0.0 }).collect();
    }
    if !max.is_finite() {
        // All -inf: fall back to uniform rather than emitting NaNs.
        return vec![1.0 / row.len() as f32; row.len()];
    }
    let e: Vec<f64> = row.iter().map(|&v| ((v - max) as f64).exp()).collect();
    let sum: f64 = e.iter().sum();
    if sum > 0.0 && sum.is_finite() {
        e.into_iter().map(|v| (v / sum) as f32).collect()
    } else {
        vec![1.0 / row.len() as f32; row.len()]
    }
}

/// Index of the largest non-NaN value, ties going to the lowest index.  `None` for an empty
/// or all-NaN row.
pub fn argmax(row: &[f32]) -> Option<usize> {
    row.iter().enumerate()
        .filter(|(_, v)| !v.is_nan())
        .fold(None, |best: Option<(usize, f32)>, (i, &v)| match best {
            Some((_, b)) if b >= v => best,
            _ => Some((i, v)),
        })
        .map(|(i, _)| i)
}

/// Why an output block could not be decoded into predictions.
#[derive(Clone, PartialEq, Debug)]
pub enum DecodeError {
    /// The output is not a classification head, so there are no classes to name.
    NotClassification { kind: OutputKind },
    /// The output block's element count is not a whole number of class rows.
    Ragged { len: usize, classes: usize },
    /// The model emitted a different number of rows than there were windows.
    WindowMismatch { rows: usize, windows: usize },
    /// The manifest declared no class count and the shape did not reveal one.
    UnknownClassCount,
}

impl std::fmt::Display for DecodeError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::NotClassification { kind } =>
                write!(f, "output is {kind:?}, not a classification head — nothing to label"),
            Self::Ragged { len, classes } =>
                write!(f, "output has {len} value(s), not a whole multiple of {classes} class(es)"),
            Self::WindowMismatch { rows, windows } =>
                write!(f, "model returned {rows} row(s) for {windows} window(s)"),
            Self::UnknownClassCount =>
                write!(f, "manifest declares neither a class count nor labels"),
        }
    }
}

impl std::error::Error for DecodeError {}

/// Decode a model's raw output block into a prediction per window.
///
/// `out_shape` is the shape the runtime reported; only its trailing axis (the class axis)
/// is load-bearing, so a `[N, C]` and a `[N, 1, C]` head decode identically.  The class
/// count comes from the shape when it is informative, else from the manifest's `dim` or
/// `labels`.
///
/// [`OutputKind::Logits`] is softmaxed; [`OutputKind::Probs`] is taken as given (and
/// renormalised only if it does not sum to 1, so a head that already normalised is left
/// bit-identical).
pub fn decode(
    input:     &ModelInput,
    spec:      &OutputSpec,
    out_shape: &[usize],
    values:    &[f32],
) -> Result<Predictions, DecodeError> {
    decode_with_geometry(input.n, &input.starts, input.window_len, input.sfreq, spec, out_shape, values)
}

/// Decode a model's raw output block using explicit window geometry (shared by both
/// whole-tensor [`decode`] and streaming batch execution).
pub fn decode_with_geometry(
    n:          usize,
    starts:     &[usize],
    window_len: usize,
    sfreq:      f32,
    spec:       &OutputSpec,
    out_shape:  &[usize],
    values:     &[f32],
) -> Result<Predictions, DecodeError> {
    match spec.kind {
        OutputKind::Logits | OutputKind::Probs => {}
        kind => return Err(DecodeError::NotClassification { kind }),
    }
    // Trailing axis wins when shape has ≥ 2 axes (handles 1-window `[1, C]` cleanly);
    // otherwise fall back to manifest `dim` or `labels`.
    let classes = out_shape.last().copied()
        .filter(|&c| c > 0 && (out_shape.len() >= 2 || c != values.len()))
        .or(if spec.dim > 0 { Some(spec.dim) } else { None })
        .or(if !spec.labels.is_empty() { Some(spec.labels.len()) } else { None })
        .ok_or(DecodeError::UnknownClassCount)?;
    if spec.dim > 0 && classes != spec.dim {
        return Err(DecodeError::Ragged { len: values.len(), classes: spec.dim });
    }
    if classes == 0 || !values.len().is_multiple_of(classes) {
        return Err(DecodeError::Ragged { len: values.len(), classes });
    }
    let rows = values.len() / classes;
    let window_span_s = |i: usize| -> (f64, f64) {
        let sf = sfreq as f64;
        let start = starts.get(i).copied().unwrap_or(0) as f64 / sf;
        (start, start + window_len as f64 / sf)
    };

    // Where each output row sits on the recording's clock.  Two shapes, and picking the
    // wrong one does not fail loudly — it silently rescales the whole track.
    let span: Option<(f64, usize)> = match spec.span_s {
        // v1: one row per window, so a row's span is its window's.
        None => {
            if rows != n {
                return Err(DecodeError::WindowMismatch { rows, windows: n });
            }
            None
        }
        Some(s) if s.is_finite() && s > 0.0 => {
            let per = tokens_per_window(starts, window_len, sfreq, s)
                .ok_or(DecodeError::WindowMismatch { rows, windows: n })?;
            if rows != n * per {
                return Err(DecodeError::WindowMismatch { rows, windows: n * per });
            }
            Some((s, per))
        }
        Some(_) => return Err(DecodeError::WindowMismatch { rows, windows: n }),
    };

    let t0 = window_span_s(0).0;
    let items = (0..rows).map(|w| {
        let raw = &values[w * classes..(w + 1) * classes];
        let probs = match spec.kind {
            OutputKind::Logits => softmax(raw),
            // Already normalised in the common case; sanitize NaN/Inf/negative values and
            // rescale if the head did not sum to 1.
            _ => {
                let clean: Vec<f32> = raw.iter()
                    .map(|&v| if v.is_finite() && v > 0.0 { v } else { 0.0 })
                    .collect();
                let sum: f64 = clean.iter().map(|&v| v as f64).sum();
                if sum <= 0.0 {
                    vec![1.0 / classes as f32; classes]
                } else if (sum - 1.0).abs() < 1e-3 && raw.iter().all(|&v| v.is_finite() && v >= 0.0) {
                    raw.to_vec()
                } else {
                    clean.into_iter().map(|v| (v as f64 / sum) as f32).collect()
                }
            }
        };
        let class = argmax(&probs).unwrap_or(0);
        let (window, start_s, end_s) = match span {
            None => { let (a, b) = window_span_s(w); (w, a, b) }
            Some((s, per)) => (w / per.max(1), t0 + w as f64 * s, t0 + (w + 1) as f64 * s),
        };
        Prediction { window, start_s, end_s, class,
                     score: probs.get(class).copied().unwrap_or(0.0), probs }
    }).collect();

    Ok(Predictions { labels: spec.labels.clone(), items })
}

/// How many `span_s`-long output rows one window covers, or `None` when the geometry does
/// not admit a whole number of them.
fn tokens_per_window(starts: &[usize], window_len: usize, sfreq: f32, span_s: f64) -> Option<usize> {
    let window_s = window_len as f64 / sfreq as f64;
    if window_s <= 0.0 || !window_s.is_finite() || !span_s.is_finite() || span_s <= 0.0 {
        return None;
    }
    // Windows tile when every consecutive pair of starts is exactly `window_len` samples apart.
    for pair in starts.windows(2) {
        if pair[1].checked_sub(pair[0]) != Some(window_len) {
            return None;
        }
    }
    let per = window_s / span_s;
    let rounded = per.round();
    (rounded >= 1.0 && (per - rounded).abs() < 1e-6).then_some(rounded as usize)
}

// ── Post-run trust checks, annotation agreement & provenance ──────────────────────────────

/// Whether an annotation label marks a `BAD` artifact span (`"BAD"`, `"BAD_muscle"`,
/// `"bad-blink"`, `"BAD movement"` — rejects unrelated words like `"badge"`).
pub fn is_bad_annotation(text: &str) -> bool {
    let trimmed = text.trim();
    if trimmed.len() < 3 || !trimmed[..3].eq_ignore_ascii_case("bad") {
        return false;
    }
    trimmed[3..].chars().next().is_none_or(|c| !c.is_alphanumeric())
}

/// Merge overlapping `[start, end)` intervals (sorted by start) so overlapping `BAD_*`
/// annotations never double-count artifact duration.
fn merge_intervals(mut ivs: Vec<(f64, f64)>) -> Vec<(f64, f64)> {
    ivs.retain(|&(a, b)| a.is_finite() && b.is_finite() && b > a);
    ivs.sort_by(|x, y| x.0.total_cmp(&y.0));
    let mut out: Vec<(f64, f64)> = Vec::with_capacity(ivs.len());
    for (a, b) in ivs {
        match out.last_mut() {
            Some(prev) if a <= prev.1 => prev.1 = prev.1.max(b),
            _ => out.push((a, b)),
        }
    }
    out
}

/// Post-run quality & sanity summary for a scored track.
#[derive(Clone, Debug, PartialEq, Default, serde::Serialize)]
pub struct TrustSummary {
    pub total_windows:       usize,
    /// Number of predicted windows overlapped by at least one `BAD*` annotation.
    pub bad_overlap_windows: usize,
    /// Duration-weighted fraction of scored windows covered by `BAD*` spans, in `[0, 1]`.
    pub bad_overlap_frac:    f32,
    /// Mean winning-class confidence across all predicted windows, in `[0, 1]`.
    pub mean_confidence:     f32,
    /// Mean normalized Shannon entropy `H(p) / ln(K)` across windows, in `[0, 1]`.
    pub mean_entropy_norm:   f32,
    /// Single class predicted across every window, if collapsed.
    pub only_class:          Option<String>,
    /// Class with the largest share of predicted duration: `(label, fraction)`.
    pub dominant_class:      Option<(String, f32)>,
    /// Actionable human-readable warnings (empty when everything looks healthy).
    pub warnings:            Vec<String>,
}

/// Compute post-run trust signals for `preds` against existing recording `annotations`.
pub fn compute_trust_summary(
    preds:        &Predictions,
    presentation: Presentation,
    annotations:  &[crate::io::Annotation],
) -> TrustSummary {
    let total_windows = preds.items.len();
    if total_windows == 0 {
        return TrustSummary::default();
    }

    let mut bad_spans: Vec<(f64, f64)> = Vec::new();
    let mut bad_points: Vec<f64> = Vec::new();
    for a in annotations {
        if !is_bad_annotation(&a.text) || !a.onset_s.is_finite() {
            continue;
        }
        let dur = if a.duration_s.is_finite() { a.duration_s.max(0.0) } else { 0.0 };
        if dur > 0.0 {
            bad_spans.push((a.onset_s, a.onset_s + dur));
        } else {
            bad_points.push(a.onset_s);
        }
    }
    let merged_bad = merge_intervals(bad_spans);

    let mut bad_overlap_windows = 0usize;
    let mut bad_overlap_s = 0.0_f64;
    let mut total_dur_s   = 0.0_f64;
    let mut ent_sum       = 0.0_f64;
    let mut ent_cnt       = 0usize;

    for p in &preds.items {
        let a = p.start_s;
        let b = p.end_s.max(p.start_s);
        let dur = (b - a).max(0.0);
        total_dur_s += dur;

        let mut win_ov = 0.0_f64;
        for &(ba, bb) in &merged_bad {
            if bb <= a { continue; }
            if ba >= b { break; }
            win_ov += (b.min(bb) - a.max(ba)).max(0.0);
        }
        let has_point = bad_points.iter().any(|&t| t >= a && t < b);
        if win_ov > 0.0 || has_point {
            bad_overlap_windows += 1;
            bad_overlap_s += win_ov.min(dur);
        }

        let k = p.probs.len();
        if k >= 2 {
            let mut h = 0.0_f64;
            for &v in &p.probs {
                if v.is_finite() && v > 0.0 {
                    let vf = v as f64;
                    h -= vf * vf.ln();
                }
            }
            let norm = (h / (k as f64).ln()).clamp(0.0, 1.0);
            ent_sum += norm;
            ent_cnt += 1;
        }
    }

    let bad_overlap_frac = if total_dur_s > 0.0 {
        (bad_overlap_s / total_dur_s).clamp(0.0, 1.0) as f32
    } else {
        0.0
    };
    let mean_confidence = preds.mean_score();
    let mean_entropy_norm = if ent_cnt > 0 { (ent_sum / ent_cnt as f64) as f32 } else { 0.0 };
    let only_class = preds.only_class().map(|c| {
        preds.labels.get(c).cloned().unwrap_or_else(|| format!("class_{c}"))
    });
    let mix = preds.class_mix();
    let dominant_class = mix.iter().enumerate()
        .max_by(|a, b| a.1.total_cmp(b.1))
        .map(|(i, &frac)| (
            preds.labels.get(i).cloned().unwrap_or_else(|| format!("class_{i}")),
            frac,
        ));
    let n_classes = preds.items.first().map_or(preds.labels.len(), |p| p.probs.len());

    let mut warnings = Vec::new();
    if bad_overlap_frac >= 0.05 {
        warnings.push(format!(
            "High artifact overlap: {:.1}% of scored time overlaps BAD_* annotations ({bad_overlap_windows}/{total_windows} windows).",
            bad_overlap_frac * 100.0,
        ));
    } else if bad_overlap_windows > 0 && bad_overlap_frac == 0.0 {
        warnings.push(format!(
            "Artifact markers fall inside {bad_overlap_windows}/{total_windows} scored windows (point BAD_* annotations)."
        ));
    }
    if presentation == Presentation::StateSequence && total_windows >= 4 && n_classes >= 2 {
        if let Some(ref cls) = only_class {
            warnings.push(format!(
                "Collapsed prediction: model predicted \"{cls}\" for every window ({total_windows}/{total_windows})."
            ));
        } else if let Some((ref cls, frac)) = dominant_class {
            if frac >= 0.98 {
                warnings.push(format!(
                    "Near-collapsed prediction: \"{cls}\" covers {:.1}% of scored time.",
                    frac * 100.0,
                ));
            }
        }
    }
    if n_classes >= 2 && mean_entropy_norm >= 0.90 {
        warnings.push(format!(
            "Uncertain probabilities: mean normalized entropy is {mean_entropy_norm:.2} (near-uniform across {n_classes} classes)."
        ));
    }

    TrustSummary {
        total_windows,
        bad_overlap_windows,
        bad_overlap_frac,
        mean_confidence,
        mean_entropy_norm,
        only_class,
        dominant_class,
        warnings,
    }
}

/// Multi-class agreement between a `StateSequence` track and matching reference annotations.
#[derive(Clone, Debug, PartialEq, serde::Serialize)]
pub struct SequenceAgreement {
    pub n_epochs:     usize,
    pub total_epochs: usize,
    pub accuracy:     f32,
    pub macro_recall: Option<f32>,
    pub kappa:        Option<f32>,
    pub per_class:    Vec<(String, Option<f32>)>,
}

/// Compare state-sequence epochs against reference annotations (e.g. technician sleep staging).
/// Returns `None` when no annotation matches the model's label set or overlaps any epoch.
pub fn compare_sequence_annotations(
    epochs:      &[super::sleep::Epoch],
    labels:      &[String],
    annotations: &[crate::io::Annotation],
) -> Option<SequenceAgreement> {
    if epochs.is_empty() || labels.is_empty() || annotations.is_empty() {
        return None;
    }
    let is_sleep = super::sleep::stage_roles(labels).is_some();
    let sleep_canon: Vec<Option<&'static str>> = if is_sleep {
        labels.iter().map(|l| super::sleep::canonical_stage_label(l)).collect()
    } else {
        Vec::new()
    };
    let n3_idx = sleep_canon.iter().position(|&c| c == Some("N3"));
    let has_n4 = sleep_canon.contains(&Some("N4"));

    let map_label = |raw: &str| -> Option<usize> {
        let trimmed = raw.trim();
        if trimmed.is_empty() || is_bad_annotation(trimmed) {
            return None;
        }
        if is_sleep {
            let code = super::sleep::canonical_stage_label(trimmed)?;
            if let Some(i) = sleep_canon.iter().position(|&c| c == Some(code)) {
                return Some(i);
            }
            // Classic Sleep-EDF R&K compatibility: collapse Stage 4 into AASM N3 when model has no N4.
            if code == "N4" && !has_n4 {
                return n3_idx;
            }
            None
        } else {
            labels.iter().position(|l| l.trim().eq_ignore_ascii_case(trimmed))
        }
    };

    let matched_anns: Vec<(f64, f64, usize)> = annotations.iter()
        .filter_map(|a| {
            if !a.onset_s.is_finite() { return None; }
            let cls = map_label(&a.text)?;
            let dur = if a.duration_s.is_finite() { a.duration_s.max(0.0) } else { 0.0 };
            Some((a.onset_s, a.onset_s + dur, cls))
        })
        .collect();
    if matched_anns.is_empty() {
        return None;
    }

    let mut pred_vec = Vec::with_capacity(epochs.len());
    let mut truth_vec = Vec::with_capacity(epochs.len());
    for ep in epochs {
        let a = ep.start_s;
        let b = ep.end_s.max(ep.start_s);
        let mut best_dur: Option<(f64, f64, usize)> = None; // (overlap, -onset, cls)
        let mut best_pt: Option<(f64, usize)> = None;       // (onset, cls)
        for &(aa, ab, cls) in &matched_anns {
            if ab > aa {
                let ov = (b.min(ab) - a.max(aa)).max(0.0);
                if ov > 0.0 {
                    let take = match best_dur {
                        None => true,
                        Some((prev_ov, prev_onset, _)) =>
                            ov > prev_ov + 1e-9 || ((ov - prev_ov).abs() <= 1e-9 && aa < prev_onset),
                    };
                    if take {
                        best_dur = Some((ov, aa, cls));
                    }
                }
            } else if aa >= a && aa < b {
                let take = best_pt.is_none_or(|(prev_onset, _)| aa < prev_onset);
                if take {
                    best_pt = Some((aa, cls));
                }
            }
        }
        if let Some(truth_cls) = best_dur.map(|(_, _, c)| c).or_else(|| best_pt.map(|(_, c)| c)) {
            pred_vec.push(ep.class);
            truth_vec.push(truth_cls);
        }
    }
    if pred_vec.is_empty() {
        return None;
    }

    let ag = super::sleep::agreement(&pred_vec, &truth_vec, labels.len());
    let mut rec_sum = 0.0_f64;
    let mut rec_cnt = 0usize;
    let per_class: Vec<(String, Option<f32>)> = labels.iter().enumerate().map(|(k, lbl)| {
        let r = ag.recall.get(k).copied().flatten();
        if let Some(v) = r {
            rec_sum += v as f64;
            rec_cnt += 1;
        }
        (lbl.clone(), r)
    }).collect();
    let macro_recall = (rec_cnt > 0).then(|| (rec_sum / rec_cnt as f64) as f32);

    Some(SequenceAgreement {
        n_epochs: ag.n,
        total_epochs: epochs.len(),
        accuracy: ag.accuracy,
        macro_recall,
        kappa: ag.kappa,
        per_class,
    })
}

/// Binary detection agreement between a detector probability curve and reference annotations.
#[derive(Clone, Debug, PartialEq, serde::Serialize)]
pub struct DetectionAgreement {
    pub positive_label: String,
    pub matched_labels: Vec<String>,
    pub n_windows:      usize,
    pub n_pos_windows:  usize,
    pub roc_auc:        Option<f64>,
    pub threshold:      f32,
    pub tp:             usize,
    pub fp:             usize,
    pub fn_count:       usize,
    pub tn:             usize,
    pub precision:      Option<f32>,
    pub recall:         Option<f32>,
}

/// Sorted, deduplicated non-empty annotation labels excluding `BAD*` artifact spans.
pub fn distinct_annotation_labels(annotations: &[crate::io::Annotation]) -> Vec<String> {
    let mut out: Vec<String> = Vec::new();
    for a in annotations {
        let t = a.text.trim();
        if t.is_empty() || is_bad_annotation(t) { continue; }
        if !out.iter().any(|e| e.eq_ignore_ascii_case(t)) {
            out.push(t.to_string());
        }
    }
    out.sort_by_key(|a| a.to_ascii_lowercase());
    out
}

fn is_negated_event_label(lower: &str) -> bool {
    lower.contains("non-")
        || lower.contains("non ")
        || lower.contains("no ")
        || lower.contains("normal")
        || lower.contains("interictal")
        || lower.contains("preictal")
        || lower.contains("postictal")
}

fn matches_positive_detection_label(ann_text: &str, positive_label: &str) -> bool {
    let t = ann_text.trim();
    if t.is_empty() || is_bad_annotation(t) { return false; }
    let lower = t.to_ascii_lowercase();
    if is_negated_event_label(&lower) { return false; }
    let pos_lower = positive_label.trim().to_ascii_lowercase();
    if pos_lower.is_empty() { return false; }
    if lower == pos_lower || lower.contains(&pos_lower) {
        return true;
    }
    if (pos_lower.contains("seiz") || pos_lower.contains("ictal"))
        && (lower == "sz" || lower.contains("seiz") || lower.contains("ictal"))
    {
        return true;
    }
    if (pos_lower.contains("spike") || pos_lower == "ied")
        && (lower.contains("spike") || lower == "ied" || lower.contains("epileptiform"))
    {
        return true;
    }
    false
}

/// Compare binary detection probabilities against reference annotations.
///
/// When `filter_label` is `Some(lbl)`, only annotations matching `lbl` (case-insensitive)
/// count as positive ground truth; when `None`, positive annotations are auto-matched from
/// `preds.labels[positive_class]`.
pub fn compare_detection_annotations(
    preds:          &Predictions,
    positive_class: usize,
    threshold:      f32,
    annotations:    &[crate::io::Annotation],
    filter_label:   Option<&str>,
) -> Option<DetectionAgreement> {
    if preds.items.is_empty() || annotations.is_empty() {
        return None;
    }
    let positive_label = preds.labels.get(positive_class)
        .cloned()
        .unwrap_or_else(|| format!("class_{positive_class}"));

    let mut matched_labels: Vec<String> = Vec::new();
    let mut pos_spans: Vec<(f64, f64)> = Vec::new();
    let mut pos_points: Vec<f64> = Vec::new();

    for a in annotations {
        if !a.onset_s.is_finite() { continue; }
        let matched = match filter_label {
            Some(lbl) => a.text.trim().eq_ignore_ascii_case(lbl.trim()),
            None      => matches_positive_detection_label(&a.text, &positive_label),
        };
        if !matched { continue; }
        let lbl = a.text.trim();
        if !matched_labels.iter().any(|m| m.eq_ignore_ascii_case(lbl)) {
            matched_labels.push(lbl.to_string());
        }
        let dur = if a.duration_s.is_finite() { a.duration_s.max(0.0) } else { 0.0 };
        if dur > 0.0 {
            pos_spans.push((a.onset_s, a.onset_s + dur));
        } else {
            pos_points.push(a.onset_s);
        }
    }
    if matched_labels.is_empty() {
        return None;
    }
    matched_labels.sort_by_key(|a| a.to_ascii_lowercase());
    let merged_pos = merge_intervals(pos_spans);

    let mut y_true = Vec::with_capacity(preds.items.len());
    let mut scores = Vec::with_capacity(preds.items.len());
    let (mut tp, mut fp, mut fn_count, mut tn) = (0usize, 0usize, 0usize, 0usize);

    for p in &preds.items {
        let a = p.start_s;
        let b = p.end_s.max(p.start_s);
        let ov = merged_pos.iter().any(|&(pa, pb)| pb > a && pa < b)
            || pos_points.iter().any(|&t| t >= a && t < b);
        let score = p.probs.get(positive_class).copied().unwrap_or(0.0);
        let pred_pos = score.is_finite() && score >= threshold;
        match (ov, pred_pos) {
            (true,  true)  => tp += 1,
            (false, true)  => fp += 1,
            (true,  false) => fn_count += 1,
            (false, false) => tn += 1,
        }
        y_true.push(ov);
        scores.push(if score.is_finite() { score as f64 } else { 0.0 });
    }

    let n_pos_windows = y_true.iter().filter(|&&v| v).count();
    let roc_auc = crate::bci::riemann::binary_roc_auc(&y_true, &scores);
    let precision = (tp + fp > 0).then(|| tp as f32 / (tp + fp) as f32);
    let recall    = (tp + fn_count > 0).then(|| tp as f32 / (tp + fn_count) as f32);

    Some(DetectionAgreement {
        positive_label,
        matched_labels,
        n_windows: preds.items.len(),
        n_pos_windows,
        roc_auc,
        threshold,
        tp,
        fp,
        fn_count,
        tn,
        precision,
        recall,
    })
}

/// Full provenance payload nested inside BIDS companion `*_events.json` sidecars under
/// `"PhasicProvenance"`.
#[derive(Clone, Debug, serde::Serialize)]
pub struct EventsProvenance {
    pub phasic_version:    String,
    pub generated_unix_s:  u64,
    pub model_name:        String,
    pub manifest_path:     String,
    pub source_file:       Option<String>,
    pub profile_name:      Option<String>,
    pub presentation:      String,
    pub signal_provenance: super::tensorize::SignalProvenance,
    pub adaptations:       Vec<String>,
    pub windows:           usize,
    pub elapsed_s:         f64,
    pub epoch_s:            f64,
    pub threshold:          Option<f32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub execution_provider: Option<String>,
    pub trust:              TrustSummary,
}

impl EventsProvenance {
    /// Format a complete BIDS `*_events.json` sidecar containing standard column
    /// descriptors plus this provenance object under `"PhasicProvenance"`.
    pub fn to_events_json(&self) -> String {
        let val = serde_json::to_value(self).ok();
        crate::io::bids::format_events_json_sidecar(val.as_ref())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::infer::manifest::OutputKind;

    /// A `ModelInput` with `n` windows of `window_s` seconds — only the fields `decode`
    /// reads need to be real.
    fn input(n: usize, sfreq: f32, len: usize, hop: usize) -> ModelInput {
        ModelInput {
            tensor:       crate::infer::Tensor {
                              shape: vec![n, 1, len],
                              data:  crate::infer::TensorData::F32(vec![0.0; n * len]) },
            n,
            valid_len:    vec![len; n],
            channel_mask: vec![true],
            row_source:   vec![Some("A".into())],
            row_pos:      vec![None],
            row_anode_pos: vec![None],
            row_kind:     vec![crate::signal::ChannelKind::Eeg],
            event_labels: Vec::new(),
            groups:       vec![("g".to_string(), 0..1)],
            starts:       (0..n).map(|i| i * hop).collect(),
            window_len:   len,
            sfreq,
            adaptations:  Vec::new(),
        }
    }

    fn spec(kind: OutputKind, labels: &[&str]) -> OutputSpec {
        OutputSpec { kind, dim: labels.len(),
                     labels: labels.iter().map(|s| s.to_string()).collect(),
                     output_name: String::new(), span_s: None, presentation: None }
    }

    /// The same spec, but predicting on a sub-window grid.
    fn spec_spanned(kind: OutputKind, labels: &[&str], span_s: f64) -> OutputSpec {
        OutputSpec { span_s: Some(span_s), ..spec(kind, labels) }
    }

    /// A model that reads long windows and predicts on a much finer grid lands its rows on
    /// that grid, not on the windows'.  SleepFM's real geometry: 300 s windows at 128 Hz,
    /// one class per 5 s token, 60 tokens a window.
    #[test]
    fn spanned_output_decodes_onto_the_token_grid() {
        let (n, per) = (3usize, 60usize);
        let inp = input(n, 128.0, 300 * 128, 300 * 128);
        let s = spec_spanned(OutputKind::Logits, &["Wake", "N1", "N2", "N3", "REM"], 5.0);
        // Row `i` favours class `i % 5`, so every row is individually checkable.
        let values: Vec<f32> = (0..n * per)
            .flat_map(|i| (0..5).map(move |c| if c == i % 5 { 10.0 } else { 0.0 }))
            .collect();

        let p = decode(&inp, &s, &[1, n * per, 5], &values).expect("token-grid decode");
        assert_eq!(p.len(), n * per, "one prediction per token, not per window");
        assert_eq!((p.items[0].start_s, p.items[0].end_s), (0.0, 5.0));
        assert_eq!((p.items[1].start_s, p.items[1].end_s), (5.0, 10.0));
        // The last token ends exactly where the last window does — no drift over 180 rows.
        let last = p.items.last().unwrap();
        assert_eq!((last.start_s, last.end_s), (895.0, 900.0));
        assert_eq!(inp.window_span_s(n - 1).1, 900.0);
        // Tokens carry the window they came from, so provenance survives the finer grid.
        assert_eq!(p.items[0].window, 0);
        assert_eq!(p.items[per].window, 1);
        assert_eq!(p.items[0].class, 0);
        assert_eq!(p.items[3].class, 3);
    }

    /// A row count that is not a whole number of tokens per window is a mismatch, not
    /// something to round — the alternative is a track silently offset from the signal.
    #[test]
    fn spanned_output_rejects_a_wrong_row_count() {
        let inp = input(3, 128.0, 300 * 128, 300 * 128);
        let s = spec_spanned(OutputKind::Logits, &["a", "b"], 5.0);
        // 3 windows × 60 tokens = 180 rows expected; give it 179.
        let values = vec![0.0f32; 179 * 2];
        let err = decode(&inp, &s, &[1, 179, 2], &values).unwrap_err();
        assert_eq!(err, DecodeError::WindowMismatch { rows: 179, windows: 180 });
    }

    /// Overlapping windows have no single token timeline — a token would belong to two
    /// windows at two different times — so a sub-window span is refused there.
    #[test]
    fn spanned_output_requires_windows_to_tile() {
        // 300 s windows at a 150 s hop: overlapping.
        let inp = input(3, 128.0, 300 * 128, 150 * 128);
        let s = spec_spanned(OutputKind::Logits, &["a", "b"], 5.0);
        let values = vec![0.0f32; 180 * 2];
        assert!(decode(&inp, &s, &[1, 180, 2], &values).is_err(),
                "overlapping windows must not decode onto a token grid");

        // The same data with a tiling hop is fine — isolating the hop as the cause.
        let tiled = input(3, 128.0, 300 * 128, 300 * 128);
        assert!(decode(&tiled, &s, &[1, 180, 2], &values).is_ok());
    }

    /// `span_s: None` keeps v1 behaviour exactly: one row per window, spans from the
    /// windows themselves — the shape every v1 manifest means.
    #[test]
    fn unspanned_output_is_still_one_row_per_window() {
        let inp = input(4, 10.0, 50, 50);
        let s = spec(OutputKind::Logits, &["x", "y"]);
        let values: Vec<f32> = (0..4).flat_map(|_| [1.0f32, 0.0]).collect();
        let p = decode(&inp, &s, &[4, 2], &values).expect("v1 decode");
        assert_eq!(p.len(), 4);
        assert_eq!((p.items[0].start_s, p.items[0].end_s), inp.window_span_s(0));
        assert_eq!((p.items[3].start_s, p.items[3].end_s), inp.window_span_s(3));
        assert_eq!(p.items[3].window, 3);
    }

    /// Softmax normalises to 1 and preserves order.
    #[test]
    fn softmax_normalises_and_orders() {
        let p = softmax(&[1.0, 2.0, 3.0]);
        assert!((p.iter().sum::<f32>() - 1.0).abs() < 1e-6);
        assert!(p[2] > p[1] && p[1] > p[0]);
        assert!(softmax(&[]).is_empty());
    }

    /// Large logits must not overflow to NaN — the reason for the max-subtraction.
    #[test]
    fn softmax_is_stable_for_large_logits() {
        let p = softmax(&[1000.0, 999.0, -1000.0]);
        assert!(p.iter().all(|v| v.is_finite()), "{p:?}");
        assert!((p.iter().sum::<f32>() - 1.0).abs() < 1e-6);
        assert_eq!(argmax(&p), Some(0));
        // A uniform row stays uniform.
        let u = softmax(&[5.0, 5.0]);
        assert!((u[0] - 0.5).abs() < 1e-6 && (u[1] - 0.5).abs() < 1e-6);
    }

    /// Argmax takes the lowest index on a tie, and reports nothing for an empty row.
    #[test]
    fn argmax_breaks_ties_low() {
        assert_eq!(argmax(&[1.0, 3.0, 3.0]), Some(1));
        assert_eq!(argmax(&[0.0]), Some(0));
        assert_eq!(argmax(&[]), None);
        assert_eq!(argmax(&[-5.0, -1.0, -9.0]), Some(1));
    }

    /// Logits decode to per-window labelled spans on the recording's clock.
    #[test]
    fn decode_logits_to_windows() {
        let inp = input(3, 2.0, 4, 4);          // 3 windows of 2 s, non-overlapping
        let sp = spec(OutputKind::Logits, &["W", "N1", "REM"]);
        //          w0 → N1        w1 → REM        w2 → W
        let vals = [0.0, 5.0, 0.0,  0.0, 0.0, 9.0,  7.0, 0.0, 0.0];
        let p = decode(&inp, &sp, &[3, 3], &vals).expect("decodes");

        assert_eq!(p.len(), 3);
        assert_eq!(p.items.iter().map(|i| i.class).collect::<Vec<_>>(), vec![1, 2, 0]);
        assert_eq!(p.items[0].label(&p.labels), "N1");
        assert_eq!(p.items[1].label(&p.labels), "REM");
        assert_eq!((p.items[0].start_s, p.items[0].end_s), (0.0, 2.0));
        assert_eq!((p.items[2].start_s, p.items[2].end_s), (4.0, 6.0));
        assert!(p.items[1].score > 0.9, "confident window: {}", p.items[1].score);
        assert!((p.items[0].probs.iter().sum::<f32>() - 1.0).abs() < 1e-6);
    }

    /// A head that already emits probabilities is passed through untouched.
    #[test]
    fn decode_probs_are_not_resoftmaxed() {
        let inp = input(1, 1.0, 1, 1);
        let sp = spec(OutputKind::Probs, &["a", "b"]);
        let p = decode(&inp, &sp, &[1, 2], &[0.25, 0.75]).unwrap();
        assert_eq!(p.items[0].probs, vec![0.25, 0.75]);   // bit-identical, not re-normalised
        assert_eq!(p.items[0].class, 1);
        assert_eq!(p.items[0].score, 0.75);
    }

    /// A non-classification head has nothing to label and says so.
    #[test]
    fn decode_rejects_non_classification() {
        let inp = input(1, 1.0, 1, 1);
        for kind in [OutputKind::Regression, OutputKind::Embedding] {
            let sp = spec(kind, &[]);
            assert_eq!(decode(&inp, &sp, &[1, 4], &[0.0; 4]).unwrap_err(),
                       DecodeError::NotClassification { kind });
        }
    }

    /// A model returning the wrong number of rows is caught, not silently zipped short.
    #[test]
    fn decode_rejects_shape_mismatches() {
        let inp = input(3, 1.0, 1, 1);
        let sp = spec(OutputKind::Logits, &["a", "b"]);
        // 2 rows of 2 classes, but 3 windows.
        assert_eq!(decode(&inp, &sp, &[2, 2], &[0.0; 4]).unwrap_err(),
                   DecodeError::WindowMismatch { rows: 2, windows: 3 });
        // 5 values do not divide into 2-class rows.
        assert_eq!(decode(&inp, &sp, &[5], &[0.0; 5]).unwrap_err(),
                   DecodeError::Ragged { len: 5, classes: 2 });
    }

    /// The class count falls back to the manifest when the shape is uninformative — a
    /// flat `[6]` output still decodes against a 2-class contract.
    #[test]
    fn decode_falls_back_to_manifest_class_count() {
        let inp = input(3, 1.0, 1, 1);
        let sp = spec(OutputKind::Logits, &["a", "b"]);
        let p = decode(&inp, &sp, &[6], &[1.0, 0.0, 0.0, 1.0, 1.0, 0.0]).unwrap();
        assert_eq!(p.items.iter().map(|i| i.class).collect::<Vec<_>>(), vec![0, 1, 0]);
    }

    /// Consecutive same-class windows collapse into one span — the hypnogram bar.
    #[test]
    fn merge_runs_collapses_consecutive_windows() {
        let inp = input(5, 1.0, 1, 1);            // 5 windows of 1 s
        let sp = spec(OutputKind::Probs, &["W", "N"]);
        // W W N N W
        let vals = [1.0, 0.0,  1.0, 0.0,  0.0, 1.0,  0.0, 1.0,  1.0, 0.0];
        let p = decode(&inp, &sp, &[5, 2], &vals).unwrap();
        let runs = p.merge_runs();
        assert_eq!(runs.len(), 3);
        assert_eq!((runs[0].class, runs[0].start_s, runs[0].end_s), (0, 0.0, 2.0));
        assert_eq!((runs[1].class, runs[1].start_s, runs[1].end_s), (1, 2.0, 4.0));
        assert_eq!((runs[2].class, runs[2].start_s, runs[2].end_s), (0, 4.0, 5.0));
        // An empty track merges to nothing.
        assert!(Predictions::default().merge_runs().is_empty());
    }

    /// Overlapping windows (`hop < len`) still merge into one continuous span.
    #[test]
    fn merge_runs_handles_overlapping_windows() {
        let inp = input(3, 1.0, 2, 1);            // 2 s windows every 1 s
        let sp = spec(OutputKind::Probs, &["W"]);
        let p = decode(&inp, &sp, &[3, 1], &[1.0, 1.0, 1.0]).unwrap();
        let runs = p.merge_runs();
        assert_eq!(runs.len(), 1);
        assert_eq!((runs[0].start_s, runs[0].end_s), (0.0, 4.0));   // 0..2, 1..3, 2..4
    }

    /// Class mix is duration-weighted and index-aligned with the labels: two 1 s windows of
    /// "W" and one of "N" over 3 s of recording is two-thirds W, one-third N.
    #[test]
    fn class_mix_is_duration_weighted() {
        let inp = input(3, 1.0, 1, 1);
        let sp  = spec(OutputKind::Probs, &["W", "N"]);
        let vals = [1.0, 0.0,  1.0, 0.0,  0.0, 1.0];   // W W N
        let p = decode(&inp, &sp, &[3, 2], &vals).unwrap();
        let mix = p.class_mix();
        assert_eq!(mix.len(), 2);
        assert!((mix[0] - 2.0 / 3.0).abs() < 1e-6, "W share {}", mix[0]);
        assert!((mix[1] - 1.0 / 3.0).abs() < 1e-6, "N share {}", mix[1]);
        assert!((mix.iter().sum::<f32>() - 1.0).abs() < 1e-6);
        // An empty track has a zero mix of the label length, not an empty vec.
        assert_eq!(Predictions { labels: vec!["W".into(), "N".into()], items: vec![] }
                       .class_mix(), vec![0.0, 0.0]);
    }

    /// Predictions predicted on a finer grid than the window still weight correctly: a span
    /// covering more tokens dominates the mix even when every prediction is one token wide.
    #[test]
    fn class_mix_weights_by_time_not_count() {
        // Three 5 s tokens: N, N, R → N is two-thirds of the time.
        let inp = input(3, 1.0, 5, 5);
        let sp  = spec_spanned(OutputKind::Probs, &["N", "R"], 5.0);
        // input(3, .., 5, 5) has window_s = 5 s, 1 token/window ⇒ 3 rows.
        let vals = [1.0, 0.0,  1.0, 0.0,  0.0, 1.0];
        let p = decode(&inp, &sp, &[1, 3, 2], &vals).unwrap();
        let mix = p.class_mix();
        assert!((mix[0] - 2.0 / 3.0).abs() < 1e-6, "N share {}", mix[0]);
    }

    /// Mean score averages the winning-class confidences, and an empty track reads zero.
    #[test]
    fn mean_score_averages_confidence() {
        let inp = input(2, 1.0, 1, 1);
        let sp  = spec(OutputKind::Probs, &["a", "b"]);
        let p = decode(&inp, &sp, &[2, 2], &[0.8, 0.2,  0.4, 0.6]).unwrap();
        // Winners: 0.8 and 0.6 → mean 0.7.
        assert!((p.mean_score() - 0.7).abs() < 1e-6, "mean {}", p.mean_score());
        assert_eq!(Predictions::default().mean_score(), 0.0);
    }

    /// The CHB-MIT shape: an uncalibrated detector never crosses 0.5, so every window wins
    /// for class 0 and the argmax track is one flat bar — while the probabilities underneath
    /// rank the recording perfectly.  `only_class` is what spots that.
    #[test]
    fn only_class_detects_a_one_class_track() {
        let inp = input(3, 1.0, 1, 1);
        let sp  = spec(OutputKind::Probs, &["non_seizure", "seizure"]);
        let p = decode(&inp, &sp, &[3, 2], &[0.999, 0.001,  0.86, 0.14,  0.999, 0.001]).unwrap();
        assert_eq!(p.only_class(), Some(0));
        assert_eq!(p.merge_runs().len(), 1, "the useless single bar this exists to detect");
        // …and the class worth drawing instead is the one argmax never picks.
        assert_eq!(p.runner_up(0), Some(1));
        assert_eq!(Predictions::default().only_class(), None);
    }

    /// A track that genuinely changes class is *not* degenerate — the bars say something,
    /// so nothing should override them.
    #[test]
    fn only_class_is_none_when_the_track_moves() {
        let inp = input(2, 1.0, 1, 1);
        let sp  = spec(OutputKind::Probs, &["a", "b"]);
        let p = decode(&inp, &sp, &[2, 2], &[0.9, 0.1,  0.1, 0.9]).unwrap();
        assert_eq!(p.only_class(), None);
    }

    /// `runner_up` ranks by *mean* probability, so a class the model keeps putting weight on
    /// beats one with a single tall spike — the spike is as likely to be an artefact.
    #[test]
    fn runner_up_prefers_sustained_probability_over_one_spike() {
        let inp = input(3, 1.0, 1, 1);
        let sp  = spec(OutputKind::Probs, &["win", "steady", "spike"]);
        //                    win  steady spike
        let vals = [0.60, 0.39, 0.01,
                    0.60, 0.39, 0.01,
                    0.55, 0.01, 0.44];   // one big spike for class 2
        let p = decode(&inp, &sp, &[3, 3], &vals).unwrap();
        assert_eq!(p.only_class(), Some(0));
        assert_eq!(p.runner_up(0), Some(1), "mean 0.263 beats the spike's mean 0.153");
    }

    /// The curve is built from unmerged windows: merging is an argmax operation and would
    /// erase the very variation the curve exists to show.
    #[test]
    fn class_curve_keeps_every_window() {
        let inp = input(3, 1.0, 1, 1);
        let sp  = spec(OutputKind::Probs, &["a", "b"]);
        let p = decode(&inp, &sp, &[3, 2], &[0.9, 0.1,  0.8, 0.2,  0.7, 0.3]).unwrap();
        let curve = p.class_curve(1);
        assert_eq!(curve.len(), 3, "merge_runs would have collapsed these to 1");
        assert!((curve[1].2 - 0.2).abs() < 1e-6);
        assert_eq!(curve[2].0, 2.0, "spans keep their wall-clock start");
        // A class index past the row width reads zero rather than panicking.
        assert!(p.class_curve(9).iter().all(|&(_, _, v)| v == 0.0));
    }

    #[test]
    fn softmax_and_argmax_handle_nan_and_inf() {
        assert_eq!(softmax(&[1.0, f32::NAN, 2.0]), vec![1.0 / 3.0; 3]);
        assert_eq!(softmax(&[1.0, f32::INFINITY, f32::INFINITY]), vec![0.0, 0.5, 0.5]);
        assert_eq!(argmax(&[f32::NAN, 0.2, 0.8]), Some(2));
        assert_eq!(argmax(&[f32::NAN, f32::NAN]), None);
    }

    #[test]
    fn merge_runs_splits_across_temporal_gaps() {
        let p = Predictions {
            labels: vec!["a".into()],
            items: vec![
                Prediction { window: 0, start_s: 0.0, end_s: 5.0, class: 0, score: 0.8, probs: vec![0.8] },
                Prediction { window: 1, start_s: 10.0, end_s: 15.0, class: 0, score: 0.6, probs: vec![0.6] },
            ],
        };
        assert_eq!(p.merge_runs().len(), 2, "must not merge across a 5s gap");
    }

    #[test]
    fn decode_handles_single_window_and_sanitizes_probs() {
        let inp = input(1, 1.0, 2, 2);
        let sp  = spec(OutputKind::Probs, &["a", "b"]);
        let p = decode(&inp, &sp, &[1, 2], &[f32::NAN, 0.5]).unwrap();
        assert_eq!(p.len(), 1);
        assert_eq!(p.items[0].class, 1);
        assert!((p.items[0].probs[1] - 1.0).abs() < 1e-6);
    }

    #[test]
    fn is_bad_annotation_matches_artifact_prefixes_only() {
        assert!(is_bad_annotation("BAD"));
        assert!(is_bad_annotation("BAD_muscle"));
        assert!(is_bad_annotation("  bad-blink  "));
        assert!(is_bad_annotation("BAD movement"));
        assert!(!is_bad_annotation("badge"));
        assert!(!is_bad_annotation("seizure"));
        assert!(!is_bad_annotation(""));
    }

    #[test]
    fn trust_summary_flags_bad_overlap_collapse_and_high_entropy() {
        use crate::io::Annotation;
        let preds = Predictions {
            labels: vec!["Wake".into(), "N1".into(), "N2".into(), "REM".into()],
            items: (0..4).map(|w| Prediction {
                window: w,
                start_s: w as f64 * 30.0,
                end_s:   (w + 1) as f64 * 30.0,
                class:   0,
                score:   0.26,
                probs:   vec![0.26, 0.25, 0.25, 0.24],
            }).collect(),
        };
        // Overlapping BAD spans covering [10, 40) total = 30s of 120s (25%) across windows 0 and 1.
        let anns = vec![
            Annotation { onset_s: 10.0, duration_s: 20.0, text: "BAD_muscle".into() },
            Annotation { onset_s: 20.0, duration_s: 20.0, text: "bad_movement".into() },
            Annotation { onset_s: 70.0, duration_s: 0.0,  text: "BAD".into() },
            Annotation { onset_s: 90.0, duration_s: 10.0, text: "badge".into() },
        ];
        let ts = compute_trust_summary(&preds, Presentation::StateSequence, &anns);
        assert_eq!(ts.total_windows, 4);
        assert_eq!(ts.bad_overlap_windows, 3, "windows 0, 1 (spans) + window 2 (point)");
        assert!((ts.bad_overlap_frac - 0.25).abs() < 1e-4, "merged 30s / 120s = 0.25, got {}", ts.bad_overlap_frac);
        assert_eq!(ts.only_class.as_deref(), Some("Wake"));
        assert!(ts.mean_entropy_norm > 0.99);
        assert!(ts.warnings.iter().any(|w| w.contains("artifact overlap")));
        assert!(ts.warnings.iter().any(|w| w.contains("Collapsed")));
        assert!(ts.warnings.iter().any(|w| w.contains("Uncertain")));

        // Detection mode does NOT warn about single-class argmax collapse.
        let det_ts = compute_trust_summary(&preds, Presentation::Detection, &[]);
        assert!(!det_ts.warnings.iter().any(|w| w.contains("Collapsed")));
    }

    #[test]
    fn compare_sequence_annotations_handles_sleep_aliases_and_rk_n4() {
        use crate::infer::sleep::Epoch;
        use crate::io::Annotation;
        let labels: Vec<String> = ["Wake", "N1", "N2", "N3", "REM"].iter().map(|s| s.to_string()).collect();
        let epochs = vec![
            Epoch { start_s: 0.0,  end_s: 30.0,  class: 0, probs: vec![0.9, 0.1, 0.0, 0.0, 0.0] },
            Epoch { start_s: 30.0, end_s: 60.0,  class: 2, probs: vec![0.0, 0.1, 0.9, 0.0, 0.0] },
            Epoch { start_s: 60.0, end_s: 90.0,  class: 3, probs: vec![0.0, 0.0, 0.1, 0.9, 0.0] },
            Epoch { start_s: 90.0, end_s: 120.0, class: 4, probs: vec![0.0, 0.0, 0.0, 0.1, 0.9] },
        ];
        let anns = vec![
            Annotation { onset_s: 0.0,  duration_s: 30.0, text: "Sleep stage W".into() },
            Annotation { onset_s: 30.0, duration_s: 30.0, text: "Stage 2".into() },
            Annotation { onset_s: 60.0, duration_s: 30.0, text: "Sleep stage 4".into() }, // R&K N4 → N3
            Annotation { onset_s: 90.0, duration_s: 30.0, text: "R".into() },
            Annotation { onset_s: 10.0, duration_s: 5.0,  text: "BAD_blink".into() },
        ];
        let ag = compare_sequence_annotations(&epochs, &labels, &anns).expect("matched");
        assert_eq!(ag.n_epochs, 4);
        assert!((ag.accuracy - 1.0).abs() < 1e-6);
        assert!((ag.kappa.unwrap() - 1.0).abs() < 1e-6);
        assert!((ag.macro_recall.unwrap() - 1.0).abs() < 1e-6);
    }

    #[test]
    fn compare_detection_annotations_computes_roc_auc_and_respects_negations() {
        use crate::io::Annotation;
        let preds = Predictions {
            labels: vec!["normal".into(), "seizure".into()],
            items: vec![
                Prediction { window: 0, start_s: 0.0,  end_s: 10.0, class: 0, score: 0.95, probs: vec![0.95, 0.05] },
                Prediction { window: 1, start_s: 10.0, end_s: 20.0, class: 1, score: 0.90, probs: vec![0.10, 0.90] },
                Prediction { window: 2, start_s: 20.0, end_s: 30.0, class: 1, score: 0.80, probs: vec![0.20, 0.80] },
                Prediction { window: 3, start_s: 30.0, end_s: 40.0, class: 0, score: 0.85, probs: vec![0.85, 0.15] },
            ],
        };
        let anns = vec![
            Annotation { onset_s: 0.0,  duration_s: 10.0, text: "non-seizure".into() }, // must be ignored!
            Annotation { onset_s: 12.0, duration_s: 15.0, text: "ictal onset".into() }, // overlaps windows 1 & 2
            Annotation { onset_s: 30.0, duration_s: 10.0, text: "interictal".into() },  // must be ignored!
        ];
        let ag = compare_detection_annotations(&preds, 1, 0.5, &anns, None).expect("matched");
        assert_eq!(ag.n_pos_windows, 2);
        assert_eq!((ag.tp, ag.fp, ag.fn_count, ag.tn), (2, 0, 0, 2));
        assert!((ag.roc_auc.unwrap() - 1.0).abs() < 1e-6);
        assert!((ag.precision.unwrap() - 1.0).abs() < 1e-6);
        assert!((ag.recall.unwrap() - 1.0).abs() < 1e-6);

        // Explicit label filter selects arbitrary custom labels.
        let custom = vec![Annotation { onset_s: 12.0, duration_s: 5.0, text: "EVENT_X".into() }];
        assert!(compare_detection_annotations(&preds, 1, 0.5, &custom, None).is_none());
        let ag_c = compare_detection_annotations(&preds, 1, 0.5, &custom, Some("event_x")).expect("filtered");
        assert_eq!(ag_c.n_pos_windows, 1);
        assert_eq!(ag_c.tp, 1);
    }

    #[test]
    fn events_provenance_serializes_as_valid_bids_events_json() {
        let prov = EventsProvenance {
            phasic_version: "0.1.0".into(),
            generated_unix_s: 1_700_000_000,
            model_name: "BIOT".into(),
            manifest_path: "models/chbmit/manifest.json".into(),
            source_file: Some("chb01_03.edf".into()),
            profile_name: Some("CHB-MIT".into()),
            presentation: "Detection".into(),
            signal_provenance: crate::infer::SignalProvenance::default(),
            adaptations: vec!["resampled 256 -> 200 Hz".into()],
            windows: 10,
            elapsed_s: 0.42,
            epoch_s: 0.0,
            threshold: Some(0.5),
            execution_provider: Some("CPU".into()),
            trust: TrustSummary::default(),
        };
        let json_str = prov.to_events_json();
        let v: serde_json::Value = serde_json::from_str(&json_str).expect("valid json");
        assert!(v.get("onset").is_some());
        assert!(v.get("confidence").is_some());
        assert_eq!(v["PhasicProvenance"]["model_name"], "BIOT");
        assert_eq!(v["PhasicProvenance"]["profile_name"], "CHB-MIT");
        assert_eq!(v["PhasicProvenance"]["windows"], 10);
        assert_eq!(v["PhasicProvenance"]["execution_provider"], "CPU");

        let mut prov_none = prov;
        prov_none.execution_provider = None;
        let v2: serde_json::Value = serde_json::from_str(&prov_none.to_events_json()).expect("valid json");
        assert!(v2["PhasicProvenance"].get("execution_provider").is_none());
    }
}
