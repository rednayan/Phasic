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
        let mask = vec![true; self.channels.len()];
        self.gfp_masked(&mask)
    }

    /// Global Field Power computed strictly over channels where `mask[i]` is
    /// true (e.g. scalp EEG channels only, excluding EOG/ECG/EMG/Resp/SaO2).
    /// Returns zeros when no channels are included (or empty if `channels` is empty).
    pub fn gfp_masked(&self, mask: &[bool]) -> Vec<f64> {
        if self.channels.is_empty() {
            return Vec::new();
        }
        let active: Vec<usize> = (0..self.channels.len())
            .filter(|&i| mask.get(i).copied().unwrap_or(true))
            .collect();
        let n_t = self.times.len();
        if active.is_empty() {
            return vec![0.0; n_t];
        }
        let n_ch = active.len() as f64;
        (0..n_t).map(|t| {
            let mean = active.iter()
                .map(|&i| self.channels[i].mean.get(t).copied().unwrap_or(0.0))
                .sum::<f64>() / n_ch;
            let var = active.iter()
                .map(|&i| {
                    let v = self.channels[i].mean.get(t).copied().unwrap_or(0.0) - mean;
                    v * v
                })
                .sum::<f64>() / n_ch;
            var.sqrt()
        }).collect()
    }

    /// Compute the difference wave `self − other` with exact independent-samples
    /// standard error `SEM = √(SEM_A² + SEM_B²)`.  Returns `None` if time grids
    /// or channel counts do not match.
    pub fn difference(&self, other: &Erp) -> Option<Erp> {
        if self.times.len() != other.times.len() || self.channels.len() != other.channels.len() {
            return None;
        }
        let channels = self.channels.iter().zip(other.channels.iter()).map(|(a, b)| {
            let mean: Vec<f64> = a.mean.iter().zip(b.mean.iter()).map(|(&va, &vb)| va - vb).collect();
            let stderr: Vec<f64> = a.stderr.iter().zip(b.stderr.iter())
                .map(|(&sa, &sb)| (sa * sa + sb * sb).sqrt())
                .collect();
            ErpChannel { name: a.name.clone(), mean, stderr }
        }).collect();
        Some(Erp {
            times:    self.times.clone(),
            channels,
            n_epochs: self.n_epochs.min(other.n_epochs),
        })
    }
}

/// Subtract each `(epoch, channel)`'s mean over the half-open sample index range
/// `[lo, hi)` in place.  Must be applied *before* Autoreject when baseline
/// correction is active so cross-validation losses and spherical-spline repair
/// are not corrupted by trial-to-trial drift or static DC offsets.
pub fn apply_baseline(epochs: &mut [Vec<Vec<f64>>], baseline: (usize, usize)) {
    let (lo, hi) = baseline;
    if hi <= lo {
        return;
    }
    for ep in epochs.iter_mut() {
        for trace in ep.iter_mut() {
            let l = lo.min(trace.len());
            let h = hi.min(trace.len());
            if h <= l {
                continue;
            }
            let base = trace[l..h].iter().sum::<f64>() / (h - l) as f64;
            for v in trace.iter_mut() {
                *v -= base;
            }
        }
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
    let mut sum = vec![vec![0.0f64; n_t]; n_ch];
    let mut valid_idx: Vec<usize> = Vec::with_capacity(epochs.len());
    let mut bases: Vec<Vec<f64>> = Vec::with_capacity(epochs.len());

    // Pass 1: per-epoch baseline mean + running sum for exact channel means.
    for (ei, epoch) in epochs.iter().enumerate() {
        if epoch.len() != n_ch {
            continue;
        }
        valid_idx.push(ei);
        let mut ep_base = vec![0.0f64; n_ch];
        for c in 0..n_ch {
            let trace = &epoch[c];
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
            ep_base[c] = base;
            for t in 0..n_t {
                let v = trace.get(t).copied().unwrap_or(0.0) - base;
                sum[c][t] += v;
            }
        }
        bases.push(ep_base);
    }

    let n = valid_idx.len();
    let inv = 1.0 / n.max(1) as f64;
    let means: Vec<Vec<f64>> = sum.iter().map(|s| s.iter().map(|&v| v * inv).collect()).collect();

    // Pass 2: exact two-pass variance → SEM = sqrt(sum((v - mean)²) / (n·(n-1))),
    // eliminating catastrophic cancellation on high-DC raw signals when baseline is None.
    let mut sq = vec![vec![0.0f64; n_t]; n_ch];
    if n >= 2 {
        for (&ei, ep_base) in valid_idx.iter().zip(bases.iter()) {
            let epoch = &epochs[ei];
            for c in 0..n_ch {
                let trace = &epoch[c];
                let base = ep_base[c];
                let mean_c = &means[c];
                let sq_c = &mut sq[c];
                for t in 0..n_t {
                    let v = trace.get(t).copied().unwrap_or(0.0) - base;
                    let d = v - mean_c[t];
                    sq_c[t] += d * d;
                }
            }
        }
    }

    let denom = if n >= 2 { (n as f64 - 1.0) * (n as f64) } else { 1.0 };
    let channels = names.iter().enumerate().map(|(c, name)| {
        let stderr: Vec<f64> = if n < 2 {
            vec![0.0; n_t]
        } else {
            sq[c].iter().map(|&s| (s / denom).max(0.0).sqrt()).collect()
        };
        ErpChannel { name: name.clone(), mean: means[c].clone(), stderr }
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

    #[test]
    fn two_pass_variance_survives_huge_dc_offset() {
        let times = grid(0.0, 0.04, 100.0);
        let vals = [1.0, 2.0, 3.0, 4.0, 5.0];
        let zero_dc: Vec<Vec<Vec<f64>>> = vals.iter().map(|&v| vec![vec![v; times.len()]]).collect();
        let high_dc: Vec<Vec<Vec<f64>>> = vals.iter().map(|&v| vec![vec![500_000.0 + v; times.len()]]).collect();
        let erp0 = average(times.clone(), &names(1), &zero_dc, None);
        let erp1 = average(times, &names(1), &high_dc, None);
        for (&s0, &s1) in erp0.channels[0].stderr.iter().zip(erp1.channels[0].stderr.iter()) {
            assert!((s0 - s1).abs() < 1e-9, "SEM mismatch under 500mV DC: {s0} vs {s1}");
        }
    }

    #[test]
    fn apply_baseline_matches_average_baseline() {
        let times = vec![-0.02, -0.01, 0.0, 0.01];
        let mut epochs = vec![
            vec![vec![5.0, 7.0, 10.0, 12.0]],
            vec![vec![15.0, 17.0, 22.0, 24.0]],
        ];
        let bl = baseline_indices(&times, -0.02, -0.01);
        let erp_direct = average(times.clone(), &names(1), &epochs, Some(bl));
        apply_baseline(&mut epochs, bl);
        let erp_pre = average(times, &names(1), &epochs, None);
        for (a, b) in erp_direct.channels[0].mean.iter().zip(&erp_pre.channels[0].mean) {
            assert!((a - b).abs() < 1e-12);
        }
        for (a, b) in erp_direct.channels[0].stderr.iter().zip(&erp_pre.channels[0].stderr) {
            assert!((a - b).abs() < 1e-12);
        }
    }

    #[test]
    fn gfp_masked_excludes_non_eeg_channels() {
        let times = vec![0.0];
        // Two EEG channels at +1 and -1 (GFP = 1.0), plus one non-EEG channel at +100.
        let epochs = vec![vec![vec![1.0], vec![-1.0], vec![100.0]]];
        let erp = average(times, &names(3), &epochs, None);
        let g_eeg = erp.gfp_masked(&[true, true, false]);
        assert!((g_eeg[0] - 1.0).abs() < 1e-9, "masked GFP should ignore ch2, got {}", g_eeg[0]);
    }

    #[test]
    fn difference_wave_computes_delta_and_combined_sem() {
        let times = vec![0.0, 0.1];
        // A: mean [4, 6], stderr [3, 0]; B: mean [1, 2], stderr [4, 0]
        let a = Erp {
            times: times.clone(),
            channels: vec![ErpChannel { name: "Pz".into(), mean: vec![4.0, 6.0], stderr: vec![3.0, 0.0] }],
            n_epochs: 20,
        };
        let b = Erp {
            times,
            channels: vec![ErpChannel { name: "Pz".into(), mean: vec![1.0, 2.0], stderr: vec![4.0, 0.0] }],
            n_epochs: 100,
        };
        let d = a.difference(&b).expect("compatible ERPs");
        assert_eq!(d.n_epochs, 20);
        assert!((d.channels[0].mean[0] - 3.0).abs() < 1e-12);
        assert!((d.channels[0].mean[1] - 4.0).abs() < 1e-12);
        assert!((d.channels[0].stderr[0] - 5.0).abs() < 1e-12); // sqrt(3^2 + 4^2) = 5
    }
}
