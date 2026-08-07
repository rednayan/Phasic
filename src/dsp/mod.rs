//! Pure DSP layer.
//!
//! No UI/IO dependencies — everything here is plain data + math so it can be unit-tested in
//! isolation.
//!
//! **Phase 1.1 layout** (web-plan): `filter` / `resample` / `spectrum` / `normalize` are
//! `phasic-core` content; `epoch` and `quality` are app-only analysis and stay behind when the
//! crate splits at 1.4, as does `spread_windows` (used only by `app/{batch,loader}.rs`).
//! `dejitter` joins core at Phase 4 with XDF.  Every `crate::dsp::…` path callers use is
//! preserved by the re-exports below.

// ── phasic-core ──────────────────────────────────────────────────────────────────────
mod filter;
mod resample;
pub mod normalize;
pub mod spectrum;

pub use filter::{FilterChain, FilterKind, FilterSpec, FilterState};
pub use normalize::Normalize;
pub use resample::{resample, resample_poly, resample_with, resampled_len, resampled_len_with,
                   ResampleMethod};
pub use spectrum::{default_nperseg, magnitude_spectrum, welch, Psd, SpectrumMethod};

// ── app-only (stays behind at 1.4) ───────────────────────────────────────────────────
pub mod dejitter;
pub mod epoch;
pub mod quality;

/// Evenly-spaced analysis windows across a recording of `dur` seconds: the whole
/// file as one window when it fits `budget_s`, otherwise `round(budget_s/window_s)`
/// windows of `window_s` seconds centred uniformly across the file — so a bounded
/// amount of data is analysed regardless of length, and the estimate is
/// representative (not just the often-atypical start).  Each window is clamped to
/// `[0, dur]`.  Shared by the background spectrum / bad-channel / ICA samplers.
pub fn spread_windows(dur: f64, budget_s: f64, window_s: f64) -> Vec<(f64, f64)> {
    if dur <= budget_s {
        return vec![(0.0, dur)];
    }
    let n = (budget_s / window_s).round().max(1.0) as usize;
    (0..n).map(|i| {
        let c  = dur * (i as f64 + 0.5) / n as f64;
        let t0 = (c - window_s * 0.5).max(0.0).min(dur - window_s).max(0.0);
        (t0, (t0 + window_s).min(dur))
    }).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn spread_windows_whole_file_when_short() {
        // Recording within budget ⇒ a single window covering it all.
        assert_eq!(spread_windows(120.0, 200.0, 25.0), vec![(0.0, 120.0)]);
        assert_eq!(spread_windows(200.0, 200.0, 25.0), vec![(0.0, 200.0)]);
    }

    #[test]
    fn spread_windows_spreads_and_clamps_for_long_files() {
        let dur = 1000.0;
        let w = spread_windows(dur, 200.0, 25.0);
        assert_eq!(w.len(), 8, "round(200/25) windows");
        // Every window is 25 s, in order, and within [0, dur].
        for (a, b) in &w {
            assert!(*a >= 0.0 && *b <= dur, "clamped to file: ({a}, {b})");
            assert!((b - a - 25.0).abs() < 1e-9, "window is window_s long");
        }
        assert!(w.windows(2).all(|p| p[0].0 <= p[1].0), "left-to-right");
        assert!(w[0].0 >= 0.0 && w.last().unwrap().1 <= dur);
    }
}
