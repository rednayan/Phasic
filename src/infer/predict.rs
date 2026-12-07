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

use super::manifest::{OutputKind, OutputSpec};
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

    // Where each output row sits on the recording's clock.  Two shapes, and picking the
    // wrong one does not fail loudly — it silently rescales the whole track.
    let span: Option<(f64, usize)> = match spec.span_s {
        // v1: one row per window, so a row's span is its window's.
        None => {
            if rows != input.n {
                return Err(DecodeError::WindowMismatch { rows, windows: input.n });
            }
            None
        }
        Some(s) if s.is_finite() && s > 0.0 => {
            let per = tokens_per_window(input, s)
                .ok_or(DecodeError::WindowMismatch { rows, windows: input.n })?;
            if rows != input.n * per {
                return Err(DecodeError::WindowMismatch { rows, windows: input.n * per });
            }
            Some((s, per))
        }
        Some(_) => return Err(DecodeError::WindowMismatch { rows, windows: input.n }),
    };

    let t0 = input.window_span_s(0).0;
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
            None => { let (a, b) = input.window_span_s(w); (w, a, b) }
            Some((s, per)) => (w / per.max(1), t0 + w as f64 * s, t0 + (w + 1) as f64 * s),
        };
        Prediction { window, start_s, end_s, class,
                     score: probs.get(class).copied().unwrap_or(0.0), probs }
    }).collect();

    Ok(Predictions { labels: spec.labels.clone(), items })
}

/// How many `span_s`-long output rows one window covers, or `None` when the geometry does
/// not admit a whole number of them.
fn tokens_per_window(input: &ModelInput, span_s: f64) -> Option<usize> {
    let (start, end) = input.window_span_s(0);
    let window_s = end - start;
    if window_s <= 0.0 || !span_s.is_finite() || span_s <= 0.0 {
        return None;
    }
    // Windows tile when every consecutive pair of starts is exactly `window_len` samples apart.
    for pair in input.starts.windows(2) {
        if pair[1].checked_sub(pair[0]) != Some(input.window_len) {
            return None;
        }
    }
    let per = window_s / span_s;
    let rounded = per.round();
    (rounded >= 1.0 && (per - rounded).abs() < 1e-6).then_some(rounded as usize)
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
}
