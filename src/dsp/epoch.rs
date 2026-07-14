//! Epoching and ERP averaging.
//!
//! Pure DSP, no UI/IO — like the rest of `dsp`, so it can be unit-tested in
//! isolation.  Given a set of *epochs* (peri-event slices of the continuous
//! signal, all sampled onto one shared time grid relative to the event onset),
//! it baseline-corrects each and averages them into an event-related potential
//! (ERP): a per-channel mean waveform plus its standard error across epochs.
//!
//! The heavy part — turning event onsets + the recording into aligned epochs —
//! lives in the background builder (`Document::ensure_erp`); this module only
//! does the arithmetic, so it stays testable.

/// One channel's averaged evoked response over the epoch time grid.
pub struct ErpChannel {
    pub name:   String,
    /// Baseline-corrected, epoch-averaged amplitude (µV), one per grid point.
    pub mean:   Vec<f64>,
    /// Standard error of the mean across epochs (µV); zero with < 2 epochs.
    pub stderr: Vec<f64>,
}

/// An averaged event-related potential over a fixed peri-event time grid.
pub struct Erp {
    /// Grid times in seconds relative to the event onset (negative = before).
    pub times:    Vec<f64>,
    pub channels: Vec<ErpChannel>,
    /// Number of epochs actually averaged in.
    pub n_epochs: usize,
}

impl Erp {
    /// Global Field Power: the spatial standard deviation of the channel means
    /// at each time point — a reference-free summary of evoked activity, peaking
    /// where the scalp field is strongest.  Empty when there are no channels.
    pub fn gfp(&self) -> Vec<f64> {
        let n_ch = self.channels.len();
        if n_ch == 0 {
            return Vec::new();
        }
        let n_t = self.times.len();
        (0..n_t).map(|t| {
            let mean = self.channels.iter()
                .map(|c| c.mean.get(t).copied().unwrap_or(0.0))
                .sum::<f64>() / n_ch as f64;
            let var = self.channels.iter()
                .map(|c| {
                    let v = c.mean.get(t).copied().unwrap_or(0.0) - mean;
                    v * v
                })
                .sum::<f64>() / n_ch as f64;
            var.sqrt()
        }).collect()
    }
}

/// The peri-event time grid (relative seconds) for a window `[pre_s, post_s]`
/// sampled at `sfreq` Hz.  `pre_s` is normally negative (samples before the
/// event); the grid always includes at least one point.
pub fn grid(pre_s: f64, post_s: f64, sfreq: f64) -> Vec<f64> {
    let n = (((post_s - pre_s) * sfreq).round() as i64).max(1) as usize;
    (0..n).map(|i| pre_s + i as f64 / sfreq).collect()
}

/// The half-open grid index range `[lo, hi)` covering the baseline window
/// `[lo_s, hi_s]` (relative seconds) — the samples whose mean is subtracted.
pub fn baseline_indices(times: &[f64], lo_s: f64, hi_s: f64) -> (usize, usize) {
    let lo = times.partition_point(|&t| t < lo_s);
    let hi = times.partition_point(|&t| t <= hi_s);
    (lo, hi)
}

/// Baseline-correct and average a set of epochs sharing one time grid.
/// `epochs[e][c][t]` is epoch `e`, channel `c`, grid point `t` (µV); every epoch
/// must have `names.len()` channels and each channel `times.len()` points
/// (malformed epochs/channels are skipped defensively).  `baseline`, when set,
/// is the half-open grid index range whose per-epoch per-channel mean is
/// subtracted before averaging.  Returns the per-channel mean ± standard error.
pub fn average(
    times:    Vec<f64>,
    names:    &[String],
    epochs:   &[Vec<Vec<f64>>],
    baseline: Option<(usize, usize)>,
) -> Erp {
    let n_ch = names.len();
    let n_t  = times.len();
    let mut sum   = vec![vec![0.0f64; n_t]; n_ch];
    let mut sumsq = vec![vec![0.0f64; n_t]; n_ch];
    let mut n = 0usize;

    for epoch in epochs {
        if epoch.len() != n_ch {
            continue;
        }
        n += 1;
        for c in 0..n_ch {
            let trace = &epoch[c];
            // Per-channel baseline: mean over the baseline window (clamped).
            let base = match baseline {
                Some((lo, hi)) => {
                    let (lo, hi) = (lo.min(n_t), hi.min(n_t));
                    if hi > lo {
                        trace.get(lo..hi).map_or(0.0, |s| s.iter().sum::<f64>() / (hi - lo) as f64)
                    } else {
                        0.0
                    }
                }
                None => 0.0,
            };
            for t in 0..n_t {
                let v = trace.get(t).copied().unwrap_or(0.0) - base;
                sum[c][t]   += v;
                sumsq[c][t] += v * v;
            }
        }
    }

    let inv = 1.0 / n.max(1) as f64;
    let channels = names.iter().enumerate().map(|(c, name)| {
        let mean: Vec<f64> = sum[c].iter().map(|s| s * inv).collect();
        let stderr: Vec<f64> = (0..n_t).map(|t| {
            if n < 2 {
                return 0.0;
            }
            let m = mean[t];
            // Population variance → sample variance (n/(n-1)) → SEM (÷√n).
            let var_pop = (sumsq[c][t] * inv - m * m).max(0.0);
            let var_samp = var_pop * n as f64 / (n as f64 - 1.0);
            (var_samp / n as f64).sqrt()
        }).collect();
        ErpChannel { name: name.clone(), mean, stderr }
    }).collect();

    Erp { times, channels, n_epochs: n }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn names(n: usize) -> Vec<String> {
        (0..n).map(|i| format!("ch{i}")).collect()
    }

    #[test]
    fn grid_spans_window() {
        let g = grid(-0.2, 0.8, 100.0); // 1.0 s * 100 Hz = 100 points
        assert_eq!(g.len(), 100);
        assert!((g[0] - -0.2).abs() < 1e-9);
        assert!((g[20] - 0.0).abs() < 1e-9); // event onset lands on a grid point
    }

    #[test]
    fn baseline_range_covers_prestimulus() {
        let g = grid(-0.2, 0.8, 100.0);
        let (lo, hi) = baseline_indices(&g, -0.2, 0.0);
        assert_eq!(lo, 0);
        assert_eq!(hi, 21); // inclusive of t = 0.0
    }

    #[test]
    fn averages_constant_epochs() {
        let times = grid(0.0, 0.04, 100.0); // 4 points
        // Two epochs, one channel: values 2.0 and 4.0 → mean 3.0 everywhere.
        let epochs = vec![
            vec![vec![2.0; times.len()]],
            vec![vec![4.0; times.len()]],
        ];
        let erp = average(times.clone(), &names(1), &epochs, None);
        assert_eq!(erp.n_epochs, 2);
        for &m in &erp.channels[0].mean {
            assert!((m - 3.0).abs() < 1e-9);
        }
    }

    #[test]
    fn baseline_subtracts_prestimulus_mean() {
        // Grid: 2 baseline points at 5.0, then 2 post points at 9.0.
        let times = vec![-0.02, -0.01, 0.0, 0.01];
        let epoch = vec![vec![5.0, 5.0, 9.0, 9.0]];
        let (lo, hi) = baseline_indices(&times, -0.02, -0.01); // first two points
        let erp = average(times, &names(1), &[epoch], Some((lo, hi)));
        // Baseline mean 5.0 subtracted → [0, 0, 4, 4].
        assert!((erp.channels[0].mean[0]).abs() < 1e-9);
        assert!((erp.channels[0].mean[3] - 4.0).abs() < 1e-9);
    }

    #[test]
    fn identical_epochs_have_zero_stderr() {
        let times = grid(0.0, 0.03, 100.0);
        let epochs = vec![
            vec![vec![1.0; times.len()]],
            vec![vec![1.0; times.len()]],
            vec![vec![1.0; times.len()]],
        ];
        let erp = average(times, &names(1), &epochs, None);
        for &e in &erp.channels[0].stderr {
            assert!(e.abs() < 1e-9);
        }
    }

    #[test]
    fn gfp_is_spatial_spread() {
        // Two channels at +1 and -1 → mean 0, population sd 1 → GFP 1.
        let times = vec![0.0];
        let epochs = vec![vec![vec![1.0], vec![-1.0]]];
        let erp = average(times, &names(2), &epochs, None);
        let g = erp.gfp();
        assert_eq!(g.len(), 1);
        assert!((g[0] - 1.0).abs() < 1e-9);
    }

    #[test]
    fn empty_epoch_list_yields_zero_erp() {
        let times = grid(0.0, 0.04, 100.0);
        let erp = average(times.clone(), &names(2), &[], None);
        assert_eq!(erp.n_epochs, 0);
        for ch in &erp.channels {
            assert!(ch.mean.iter().all(|&m| m == 0.0), "no epochs ⇒ zero mean, not NaN");
            assert!(ch.stderr.iter().all(|&e| e == 0.0));
            assert_eq!(ch.mean.len(), times.len());
        }
    }

    #[test]
    fn single_epoch_has_zero_stderr_and_passes_through() {
        let times = grid(0.0, 0.03, 100.0);
        let epoch = vec![vec![7.0; times.len()]];
        let erp = average(times, &names(1), &[epoch], None);
        assert_eq!(erp.n_epochs, 1);
        assert!(erp.channels[0].mean.iter().all(|&m| (m - 7.0).abs() < 1e-9));
        // n < 2 ⇒ SEM is defined as 0 (not a divide-by-zero NaN).
        assert!(erp.channels[0].stderr.iter().all(|&e| e == 0.0));
    }

    #[test]
    fn mismatched_channel_count_epochs_are_skipped() {
        let times = grid(0.0, 0.03, 100.0);
        let epochs = vec![
            vec![vec![2.0; times.len()], vec![2.0; times.len()]], // 2 ch — kept
            vec![vec![9.0; times.len()]],                          // 1 ch — skipped
        ];
        let erp = average(times, &names(2), &epochs, None);
        assert_eq!(erp.n_epochs, 1, "the wrong-shaped epoch is dropped");
        assert!(erp.channels[0].mean.iter().all(|&m| (m - 2.0).abs() < 1e-9));
    }
}
