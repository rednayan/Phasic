//! Pure, DC-invariant automatic bad-segment detection (`BAD_amp` / `BAD_flat`)
//! and range subtraction for time-domain excision.
//!
//! Evaluates per-window peak-to-peak amplitude (`max - min`) so large static
//! amplifier DC offsets (e.g., BioSemi 50 mV baselines) never cause false flags.

/// Parameters for [`detect_bad_segments`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BadSegmentConfig {
    /// Peak-to-peak amplitude ceiling (µV) in one window (`None` = disabled).
    pub ptp_max_uv:  Option<f64>,
    /// Peak-to-peak amplitude floor (µV) for flat/disconnected segments (`None` = disabled).
    pub flat_min_uv: Option<f64>,
    /// Sliding non-overlapping analysis window length (seconds, e.g., `1.0`).
    pub window_s:    f64,
    /// Padding added to each side of a flagged window (seconds) before merging.
    pub pad_s:       f64,
    /// Minimum number of channels tripping in a window to mark it bad (`≥ 1`).
    pub min_bad_ch:  usize,
}

/// Detect bad time spans `(start_s, end_s, label)` across `channels` (`C × T`, physical µV).
/// Returns sorted, merged, non-overlapping spans with label `"BAD_amp"` or `"BAD_flat"`.
pub fn detect_bad_segments(
    channels: &[&[f32]],
    sfreq:    f64,
    cfg:      &BadSegmentConfig,
) -> Vec<(f64, f64, &'static str)> {
    if channels.is_empty()
        || !sfreq.is_finite()
        || sfreq <= 0.0
        || (cfg.ptp_max_uv.is_none() && cfg.flat_min_uv.is_none())
    {
        return Vec::new();
    }
    let n_samples = channels.iter().map(|c| c.len()).min().unwrap_or(0);
    if n_samples < 2 {
        return Vec::new();
    }
    let dur_s = n_samples as f64 / sfreq;
    let win_n = ((cfg.window_s.max(0.05) * sfreq).round() as usize).clamp(2, n_samples);
    let pad_s = cfg.pad_s.max(0.0);
    let min_ch = cfg.min_bad_ch.max(1);

    let mut raw_spans: Vec<(f64, f64, &'static str)> = Vec::new();
    let mut start = 0usize;
    while start < n_samples {
        let end = (start + win_n).min(n_samples);
        if end - start < 2 {
            break;
        }
        let mut amp_bad = 0usize;
        let mut flat_bad = 0usize;
        for ch in channels {
            let mut lo = f64::INFINITY;
            let mut hi = f64::NEG_INFINITY;
            for &v in &ch[start..end] {
                if v.is_finite() {
                    let vf = v as f64;
                    if vf < lo { lo = vf; }
                    if vf > hi { hi = vf; }
                }
            }
            if !lo.is_finite() || !hi.is_finite() {
                flat_bad += 1;
                continue;
            }
            let ptp = hi - lo;
            if cfg.ptp_max_uv.is_some_and(|lim| lim > 0.0 && ptp > lim) {
                amp_bad += 1;
            } else if cfg.flat_min_uv.is_some_and(|lim| lim >= 0.0 && ptp < lim) {
                flat_bad += 1;
            }
        }
        if amp_bad >= min_ch || flat_bad >= min_ch {
            let label = if amp_bad >= min_ch { "BAD_amp" } else { "BAD_flat" };
            let t0 = (start as f64 / sfreq - pad_s).max(0.0);
            let t1 = (end as f64 / sfreq + pad_s).min(dur_s);
            if t1 > t0 {
                raw_spans.push((t0, t1, label));
            }
        }
        start = end;
    }

    // Merge overlapping / touching spans (prefer "BAD_amp" when mixed).
    let mut merged: Vec<(f64, f64, &'static str)> = Vec::with_capacity(raw_spans.len());
    for (s, e, lbl) in raw_spans {
        if let Some(last) = merged.last_mut() {
            if s <= last.1 + 1e-9 {
                last.1 = last.1.max(e);
                if lbl == "BAD_amp" {
                    last.2 = "BAD_amp";
                }
                continue;
            }
        }
        merged.push((s, e, lbl));
    }
    merged
}

/// Subtract sorted/unsorted `exclude` spans from a `keep = (start_s, end_s)` window,
/// returning non-empty remaining keep spans in ascending order.
pub fn subtract_ranges(keep: (f64, f64), exclude: &[(f64, f64)]) -> Vec<(f64, f64)> {
    let (k0, k1) = keep;
    if k1 <= k0 {
        return Vec::new();
    }
    let mut ex: Vec<(f64, f64)> = exclude.iter()
        .copied()
        .filter(|&(a, b)| b > a && b > k0 && a < k1)
        .map(|(a, b)| (a.max(k0), b.min(k1)))
        .collect();
    if ex.is_empty() {
        return vec![(k0, k1)];
    }
    ex.sort_by(|a, b| a.0.total_cmp(&b.0));

    let mut out = Vec::new();
    let mut cur = k0;
    for (a, b) in ex {
        if a > cur + 1e-6 {
            out.push((cur, a));
        }
        if b > cur {
            cur = b;
        }
    }
    if k1 > cur + 1e-6 {
        out.push((cur, k1));
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dc_offset_invariance_and_spike_and_flat_detection() {
        let fs = 100.0;
        // 10 seconds of 20 µV ptp sine sitting on a +50,000 µV BioSemi DC offset.
        let mut ch0: Vec<f32> = (0..1000)
            .map(|i| 50_000.0 + 10.0 * (2.0 * std::f32::consts::PI * 5.0 * i as f32 / fs as f32).sin())
            .collect();
        let mut ch1 = ch0.clone();

        // Inject a 500 µV spike at t = 3.2 s on ch0, and a flat segment [7.0, 8.0) s on both.
        ch0[320] += 500.0;
        for i in 700..800 {
            ch0[i] = 50_000.0;
            ch1[i] = 50_000.0;
        }

        let cfg = BadSegmentConfig {
            ptp_max_uv: Some(200.0),
            flat_min_uv: Some(0.5),
            window_s: 1.0,
            pad_s: 0.2,
            min_bad_ch: 1,
        };
        let spans = detect_bad_segments(&[&ch0, &ch1], fs, &cfg);
        assert_eq!(spans.len(), 2, "expected 2 bad spans, got {spans:?}");
        assert_eq!(spans[0].2, "BAD_amp");
        assert!((spans[0].0 - 2.8).abs() < 1e-6 && (spans[0].1 - 4.2).abs() < 1e-6);
        assert_eq!(spans[1].2, "BAD_flat");
        assert!((spans[1].0 - 6.8).abs() < 1e-6 && (spans[1].1 - 8.2).abs() < 1e-6);
    }

    #[test]
    fn subtract_ranges_excises_interior_and_edge_spans() {
        let kept = subtract_ranges((1.0, 10.0), &[(0.0, 2.0), (4.0, 5.5), (5.0, 6.0), (9.5, 12.0)]);
        assert_eq!(kept.len(), 2);
        assert!((kept[0].0 - 2.0).abs() < 1e-6 && (kept[0].1 - 4.0).abs() < 1e-6);
        assert!((kept[1].0 - 6.0).abs() < 1e-6 && (kept[1].1 - 9.5).abs() < 1e-6);
    }
}
