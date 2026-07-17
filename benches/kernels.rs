//! Hot-kernel microbenchmarks for the Phase 6 performance program.
//!
//! Each bench isolates one stage of the decode pipeline and runs it on
//! synthetic in-memory data (no files, no disk), so the suite is storage-free
//! and reproducible.  Run with:
//! ```text
//! cargo bench                 # all kernels, saves a baseline
//! cargo bench -- filter       # only benches whose name matches "filter"
//! ```
//! Criterion persists results under target/criterion; a later run reports the
//! delta, which is how we prove an optimization actually moved the number.
//!
//! Built on default features deliberately: the `dev-profiler` counting
//! allocator is OFF here, so allocation overhead does not perturb timings.

use criterion::{black_box, criterion_group, criterion_main, BatchSize, Criterion, Throughput};
use rayon::prelude::*;

use g_signals::data::{assemble_cache, envelope_minmax, processed_cache};
use g_signals::dsp::{FilterChain, FilterKind, FilterSpec};
use g_signals::montage::{apply_channel, apply_common, MontageSpec};

// ── Synthetic data ────────────────────────────────────────────────────────────

const SFREQ: f32 = 512.0;
const N_CH: usize = 256;          // dense-tier channel count
const WIN_S: f64 = 30.0;          // a typical detail-window span
const WARMUP: usize = 1024;       // filter warm-up margin each side
const TARGET_POINTS: usize = 10_000;

/// Samples in one channel's visible window.
fn win_samples() -> usize {
    (WIN_S * SFREQ as f64) as usize
}

/// Deterministic EEG-ish channel: a few sinusoids + cheap noise, in µV.
fn gen_channel(ch: usize, n: usize) -> Vec<f64> {
    use std::f64::consts::PI;
    let inv = 1.0 / SFREQ as f64;
    (0..n)
        .map(|i| {
            let t = i as f64 * inv;
            let c = ch as f64;
            let s = 50.0 * (2.0 * PI * 2.0 * t + c * 0.1).sin()
                + 30.0 * (2.0 * PI * 10.0 * t + c * 0.3).sin()
                + 10.0 * (2.0 * PI * 20.0 * t + c * 0.7).sin();
            // xorshift noise, deterministic per (ch, i).
            let mut x = ((i * 2_654_435_761).wrapping_add(ch)) as u64 | 1;
            x ^= x >> 12; x ^= x << 25; x ^= x >> 27;
            let nz = (x >> 11) as f64 / (1u64 << 53) as f64 * 2.0 - 1.0;
            s + 15.0 * nz
        })
        .collect()
}

fn gen_channels(n_ch: usize, n: usize) -> Vec<Vec<f64>> {
    (0..n_ch).map(|c| gen_channel(c, n)).collect()
}

fn names(n: usize) -> Vec<String> {
    (0..n).map(|i| format!("EEG{:03}", i + 1)).collect()
}

/// Typical clinical band-pass (1–40 Hz, order 4) — the common interactive filter.
fn bandpass() -> FilterChain {
    FilterChain::design(
        &[FilterSpec {
            kind: FilterKind::BandPass { low_hz: 1.0, high_hz: 40.0, order: 4 },
            enabled: true,
        }],
        SFREQ,
    )
}

// ── 1. Decimation (min/max envelope) ──────────────────────────────────────────

fn bench_decimate(c: &mut Criterion) {
    let n = win_samples();
    let ch = gen_channel(0, n);
    let raw_per_bin = (n + (TARGET_POINTS / 2) - 1) / (TARGET_POINTS / 2);

    let mut g = c.benchmark_group("decimate");
    g.throughput(Throughput::Elements(n as u64));
    g.bench_function("envelope_1ch", |b| {
        b.iter(|| envelope_minmax(black_box(&ch), black_box(raw_per_bin)))
    });
    g.finish();
}

// ── 2. Filtering (zero-phase filtfilt) ─────────────────────────────────────────

fn bench_filter(c: &mut Criterion) {
    let n = win_samples() + 2 * WARMUP;
    let chain = bandpass();

    let mut g = c.benchmark_group("filter");

    // Per-channel kernel: pure DSP cost, no threading.  filtfilt mutates the
    // buffer (and reverses it), so each iteration gets a fresh clone.
    let one = gen_channel(0, n);
    g.throughput(Throughput::Elements(n as u64));
    g.bench_function("per_channel", |b| {
        b.iter_batched(
            || one.clone(),
            |mut buf| { chain.apply_zero_phase(&mut buf); buf },
            BatchSize::LargeInput,
        )
    });

    // Full parallel pass: what the user waits for when toggling a filter on a
    // dense montage.  Mirrors processed_cache's `par_iter_mut` filter step.
    let all = gen_channels(N_CH, n);
    g.throughput(Throughput::Elements((N_CH * n) as u64));
    g.bench_function("parallel_256ch", |b| {
        b.iter_batched(
            || all.clone(),
            |mut chans| {
                chans.par_iter_mut().for_each(|c| chain.apply_zero_phase(c));
                chans
            },
            BatchSize::LargeInput,
        )
    });
    g.finish();
}

// ── 3. Montage (Common Average Reference) ──────────────────────────────────────

fn bench_montage(c: &mut Criterion) {
    // CAR on a 5 s window.  Two impls, side by side:
    //  - naive: dense per-channel terms, each output re-sums all N inputs →
    //    O(N²·samples), parallel across outputs (the original decode path).
    //  - fast:  CommonRef plan, shared mean computed once → O(N·samples).
    let n = (5.0 * SFREQ as f64) as usize;
    let source = gen_channels(N_CH, n);
    let derived = MontageSpec::Average.compile(&names(N_CH));
    let plan = MontageSpec::Average.common_ref(N_CH).unwrap();

    let mut g = c.benchmark_group("montage");
    g.throughput(Throughput::Elements((N_CH * n) as u64));
    g.bench_function("car_naive_256ch", |b| {
        b.iter(|| {
            let out: Vec<Vec<f64>> = derived
                .par_iter()
                .map(|mc| {
                    let mut o = vec![0.0; n];
                    apply_channel(mc, black_box(&source), &mut o);
                    o
                })
                .collect();
            black_box(out)
        })
    });
    g.bench_function("car_fast_256ch", |b| {
        b.iter(|| black_box(apply_common(black_box(&plan), black_box(&source))))
    });
    g.finish();
}

// ── 4. Cache assembly (mean-subtract + p2/p98 range) ───────────────────────────

fn bench_assemble(c: &mut Criterion) {
    // Operates on already-decimated traces (~TARGET_POINTS each).  The expensive
    // path (fixed_row_height = None) clones + sorts each trace for its p2/p98
    // range — the `select_nth_unstable` optimization candidate.
    // The cache's sample buffer is flat + f32 (channel-major), which is also what every
    // producer now fills directly — so the bench feeds it the same shape the app does.
    let samples: Vec<f32> = gen_channels(N_CH, TARGET_POINTS)
        .iter().flat_map(|c| c.iter().map(|&v| v as f32)).collect();
    let ts: Vec<f64> = (0..TARGET_POINTS).map(|i| i as f64).collect();
    let nm = names(N_CH);

    let mut g = c.benchmark_group("assemble");
    g.throughput(Throughput::Elements((N_CH * TARGET_POINTS) as u64));
    g.bench_function("256ch_with_range", |b| {
        b.iter_batched(
            || (samples.clone(), ts.clone()),
            |(sm, t)| assemble_cache(&nm, t, sm, TARGET_POINTS, SFREQ, WIN_S, None),
            BatchSize::LargeInput,
        )
    });
    g.finish();
}

// ── 5. End-to-end decode pipeline ──────────────────────────────────────────────

fn bench_pipeline(c: &mut Criterion) {
    let n = win_samples() + 2 * WARMUP;
    let raw = gen_channels(N_CH, n);
    let nm = names(N_CH);
    let chain = bandpass();
    let inv_sf = 1.0 / SFREQ as f64;

    let mut g = c.benchmark_group("pipeline");
    g.throughput(Throughput::Elements((N_CH * n) as u64));

    // Unfiltered: montage-less decode = envelope + assemble across 256 channels.
    g.bench_function("processed_cache_raw_256ch", |b| {
        b.iter_batched(
            || raw.clone(),
            |r| processed_cache(&nm, r, WARMUP, WARMUP, None, TARGET_POINTS, 0.0, inv_sf, SFREQ, WIN_S, None, None),
            BatchSize::LargeInput,
        )
    });

    // Filtered: adds the parallel filtfilt pass — the full interactive cost.
    g.bench_function("processed_cache_filtered_256ch", |b| {
        b.iter_batched(
            || raw.clone(),
            |r| processed_cache(&nm, r, WARMUP, WARMUP, Some(&chain), TARGET_POINTS, 0.0, inv_sf, SFREQ, WIN_S, None, None),
            BatchSize::LargeInput,
        )
    });
    g.finish();
}

criterion_group!(
    benches,
    bench_decimate,
    bench_filter,
    bench_montage,
    bench_assemble,
    bench_pipeline,
);
criterion_main!(benches);
