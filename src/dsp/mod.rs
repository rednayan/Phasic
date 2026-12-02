//! DSP: the shared layer re-exported from `phasic-core`, plus the analysis this app keeps.
//!
//! `filter` / `spectrum` / `normalize` / `resample` live in `phasic-core` so the web build
//! shares one implementation of them; the glob below preserves every `crate::dsp::…` path.
//! `epoch`, `quality` and `spread_windows` are desktop analysis and stay here.  `dejitter`
//! joins core at web-plan Phase 4 with XDF.

pub use phasic_core::dsp::*;

pub mod autoreject;
pub mod epoch;
pub mod quality;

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
