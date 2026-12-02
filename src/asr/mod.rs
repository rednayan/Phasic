//! Pure ASR (Artifact Subspace Reconstruction) layer.
//!
//! No UI/IO dependencies — plain data + math, unit-tested in isolation, mirroring
//! `src/ica` and `src/interp`.  ASR is a continuous artifact-cleaning method
//! (Mullen et al. 2015 / EEGLAB `clean_rawdata`): it learns a covariance model
//! from clean reference data ([`calibrate`]), then slides over the recording
//! ([`process`]) and, in any window whose signal bursts into a statistically
//! abnormal spatial subspace, replaces that subspace with its best linear estimate
//! from the retained (clean) subspace.  This mirrors the reference implementation
//! in `mentalab/explore-signals` (`asr.py`).
//!
//! Unlike a montage / ICA rejection, ASR is **time-varying** — its reconstruction
//! matrix `R` changes every window — so it cannot be expressed as a static linear
//! channel plan.  It is instead *materialized*: [`process`] returns cleaned
//! full-rate samples, which the app wraps as an in-memory signal source.
//!
//! ## DC preservation
//! Detection runs on a ~0.5 Hz high-pass of the data (artifacts live in the AC
//! band, and ASR expects drift-free input), but the reconstruction is applied as a
//! *correction* to the original samples: `clean = X + (R − I)·highpass(X)`.  In a
//! clean window `R = I`, so the correction is zero and the output equals the input
//! exactly — the per-channel baseline/DC is preserved and the dimmed-original
//! overlay coincides with the cleaned trace everywhere except where an artifact was
//! actually removed.

pub mod linalg;

use linalg::Mat;
use rayon::prelude::*;
use crate::dsp::{FilterChain, FilterKind, FilterSpec};

/// Detection high-pass corner (Hz) — removes drift so the covariance reflects the
/// artifact-bearing AC band (matches the reference's 0.5 Hz).
const HP_HZ: f64 = 0.5;
/// Fraction of principal components ASR may reconstruct in any window (EEGLAB
/// `maxdims` = 0.66): the lowest-variance components are always kept, capping how
/// aggressively a single window can be rewritten.
const MAXDIMS_FRAC: f64 = 0.66;

/// Covariance geometry used for ASR calibration:
/// - [`Euclidean`](Self::Euclidean): standard ASR (Mullen et al. 2015) using the
///   Euclidean Weiszfeld geometric median of block covariances.
/// - [`Riemannian`](Self::Riemannian): **rASR** (Blum et al., *Frontiers in Human
///   Neuroscience* 2019) using the Affine-Invariant Riemannian geometric median on
///   `SPD(C)` over Ledoit–Wolf regularized block covariances.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub enum AsrMetric {
    #[default]
    Euclidean,
    Riemannian,
}

/// Sliding-window parameters for [`process`].
#[derive(Clone, Copy)]
pub struct AsrParams {
    /// Analysis/reconstruction window length in seconds (reference `ref_wndlen`).
    pub window_s: f64,
}

impl Default for AsrParams {
    fn default() -> Self { AsrParams { window_s: 0.5 } }
}

/// A completed calibration: the mixing matrix `M = sqrtm(robust cov)` and the
/// eigenbasis threshold operator `T = diag(thresholds)·Vᵀ` (with `V` the
/// eigenvectors of `M`).  Both `n×n` (`n` = channel count).
pub struct AsrState {
    pub mixing:    Mat,
    pub threshold: Mat,
}

/// The materialized clean signal: cleaned samples (kept-channel order, µV, full
/// rate), plus the channel `names`/`sfreq`/`duration_s` it was computed for (so a
/// stale buffer can be detected against a changed channel set, like `IcaModel`).
pub struct AsrClean {
    pub channels:   Vec<Vec<f32>>,
    pub names:      Vec<String>,
    pub sfreq:      f32,
    pub duration_s: f64,
}

/// High-pass every channel row (`HP_HZ`) with a zero-phase Butterworth, reusing the
/// DSP filter chain.  ASR detection needs drift-free input.  Parallel over channels
/// (each row is independent) — the whole-recording filtfilt is otherwise a serial
/// bottleneck on long files.
fn highpass_rows(rows: &[Vec<f64>], fs: f64) -> Vec<Vec<f64>> {
    let chain = FilterChain::design(
        &[FilterSpec { kind: FilterKind::HighPass { cutoff_hz: HP_HZ, order: 4 }, enabled: true }],
        fs as f32,
    );
    rows.par_iter().map(|r| { let mut b = r.clone(); chain.apply_zero_phase(&mut b); b }).collect()
}

/// Mean-removed channel covariance over columns `[a, b)`, `C = Xc·Xcᵀ / (N−1)`.
/// Symmetric `n×n`.
fn covariance(x: &[Vec<f64>], a: usize, b: usize) -> Mat {
    let n = x.len();
    let len = b - a;
    let denom = (len.max(2) - 1) as f64;
    let mean: Vec<f64> = (0..n).map(|i| x[i][a..b].iter().sum::<f64>() / len as f64).collect();
    let mut c = vec![vec![0.0; n]; n];
    for i in 0..n {
        for j in i..n {
            let s: f64 = (a..b).map(|t| (x[i][t] - mean[i]) * (x[j][t] - mean[j])).sum();
            let v = s / denom;
            c[i][j] = v;
            c[j][i] = v;
        }
    }
    c
}

/// Inverse standard-normal CDF (probit) — Acklam's rational approximation, abs
/// error < 1.15e-9.  Used to fit a Gaussian to the clean quantiles of a component's
/// amplitude distribution.  (Constants are the canonical published coefficients.)
#[allow(clippy::excessive_precision)]
fn inv_normal_cdf(p: f64) -> f64 {
    const A: [f64; 6] = [-3.969683028665376e+01, 2.209460984245205e+02, -2.759285104469687e+02,
                          1.383577518672690e+02, -3.066479806614716e+01, 2.506628277459239e+00];
    const B: [f64; 5] = [-5.447609879822406e+01, 1.615858368580409e+02, -1.556989798598866e+02,
                          6.680131188771972e+01, -1.328068155288572e+01];
    const C: [f64; 6] = [-7.784894002430293e-03, -3.223964580411365e-01, -2.400758277161838e+00,
                         -2.549732539343734e+00, 4.374664141464968e+00, 2.938163982698783e+00];
    const D: [f64; 4] = [7.784695709041462e-03, 3.224671290700398e-01,
                         2.445134137142996e+00, 3.754408661907416e+00];
    let p = p.clamp(1e-9, 1.0 - 1e-9);
    let plow = 0.02425;
    if p < plow {
        let q = (-2.0 * p.ln()).sqrt();
        (((((C[0]*q+C[1])*q+C[2])*q+C[3])*q+C[4])*q+C[5]) / ((((D[0]*q+D[1])*q+D[2])*q+D[3])*q+1.0)
    } else if p <= 1.0 - plow {
        let q = p - 0.5;
        let r = q * q;
        (((((A[0]*r+A[1])*r+A[2])*r+A[3])*r+A[4])*r+A[5])*q / (((((B[0]*r+B[1])*r+B[2])*r+B[3])*r+B[4])*r+1.0)
    } else {
        let q = (-2.0 * (1.0 - p).ln()).sqrt();
        -(((((C[0]*q+C[1])*q+C[2])*q+C[3])*q+C[4])*q+C[5]) / ((((D[0]*q+D[1])*q+D[2])*q+D[3])*q+1.0)
    }
}

/// Estimate the mean and standard deviation of the **clean** part of an amplitude
/// distribution, robust to the artifact-inflated upper tail — a simplification of
/// EEGLAB's `fit_eeg_distribution`.  Fits `x ≈ mu + sig·Φ⁻¹(p)` by least squares to
/// the lower-middle quantile band (10th–65th percentile), which excludes the
/// artifacts, so the threshold `mu + cutoff·sig` reflects genuinely clean data.
fn fit_clean_gaussian(mut v: Vec<f64>) -> (f64, f64) {
    let m = v.len();
    if m < 4 {
        let mu = v.iter().sum::<f64>() / m.max(1) as f64;
        let var = v.iter().map(|&x| (x - mu).powi(2)).sum::<f64>() / m.max(1) as f64;
        return (mu, var.sqrt().max(1e-12));
    }
    v.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    let lo = ((0.10 * m as f64) as usize).min(m - 2);
    let hi = ((0.65 * m as f64) as usize).clamp(lo + 2, m);
    let (mut sz, mut szz, mut sx, mut sxz) = (0.0, 0.0, 0.0, 0.0);
    let cnt = (hi - lo) as f64;
    for (off, &x) in v[lo..hi].iter().enumerate() {
        let z = inv_normal_cdf(((lo + off) as f64 + 0.5) / m as f64);
        sz += z; szz += z * z; sx += x; sxz += x * z;
    }
    let denom = cnt * szz - sz * sz;
    let sig = if denom.abs() > 1e-12 { (cnt * sxz - sz * sx) / denom } else { 0.0 };
    let mu = (sx - sig * sz) / cnt;
    (mu, sig.abs().max(1e-12))
}

/// Robust covariance by the geometric median (Weiszfeld iteration) of per-block
/// covariances — the reference's `_geometric_median_covariance`.  Blocks are
/// `win`-length with 50% overlap; each is mean-removed.  Falls back to the whole
/// span's covariance when the data is shorter than one block.
fn geometric_median_cov(hp: &[Vec<f64>], win: usize) -> Mat {
    let n = hp.len();
    let t = hp[0].len();
    let block = win.clamp(2, t.max(2));
    let step = (block / 2).max(1);
    let dim = n * n;

    let mut blocks: Vec<Vec<f64>> = Vec::new();
    let mut s = 0;
    while s + block <= t {
        let cov = covariance(hp, s, s + block);
        blocks.push(cov.into_iter().flatten().collect());
        s += step;
    }
    if blocks.is_empty() {
        return covariance(hp, 0, t);
    }

    // Initialise at the arithmetic mean, then reweight by inverse distance.
    let mut med: Vec<f64> = (0..dim)
        .map(|k| blocks.iter().map(|b| b[k]).sum::<f64>() / blocks.len() as f64)
        .collect();
    for _ in 0..50 {
        let mut wsum = 0.0;
        let mut next = vec![0.0; dim];
        for b in &blocks {
            let dist = b.iter().zip(&med).map(|(&x, &m)| (x - m) * (x - m)).sum::<f64>().sqrt().max(1e-12);
            let w = 1.0 / dist;
            wsum += w;
            for (nk, &bk) in next.iter_mut().zip(b) { *nk += w * bk; }
        }
        for nk in next.iter_mut() { *nk /= wsum; }
        let delta = next.iter().zip(&med).map(|(&a, &b)| (a - b) * (a - b)).sum::<f64>().sqrt();
        med = next;
        if delta < 1e-9 { break; }
    }
    (0..n).map(|i| (0..n).map(|j| med[i * n + j]).collect()).collect()
}

/// Robust covariance on the SPD manifold via the **Riemannian geometric median**
/// (Fletcher et al. 2009; Blum et al. 2019 rASR): Ledoit–Wolf block covariances
/// aggregated by Weiszfeld inverse-geodesic-distance weighting on `SPD(C)`.
/// Falls back to [`geometric_median_cov`] if any matrix operation degenerates.
fn riemannian_median_cov(hp: &[Vec<f64>], win: usize) -> Mat {
    use phasic_core::linalg::{
        cov_lwf, karcher_mean, mat_exp_sym, mat_inv_sqrt_sym, mat_log_sym, mat_sqrt_sym, Matrix,
    };
    let n = hp.len();
    let t = hp[0].len();
    let block = win.clamp(2, t.max(2));
    let step = (block / 2).max(1);

    let mut blocks: Vec<Matrix> = Vec::new();
    let mut s = 0;
    while s + block <= t {
        let slice: Vec<Vec<f64>> = hp.iter().map(|ch| ch[s..s + block].to_vec()).collect();
        if let Some(cov) = cov_lwf(&slice) {
            blocks.push(cov);
        }
        s += step;
    }
    if blocks.is_empty() {
        return cov_lwf(hp)
            .map(|m| m.to_rows())
            .unwrap_or_else(|| geometric_median_cov(hp, win));
    }
    if blocks.len() == 1 {
        return blocks[0].to_rows();
    }

    // Initialize with a quick Karcher mean, then refine with Riemannian Weiszfeld weights
    // w_b = 1 / max(δ_R(M, C_b), ε) so burst blocks inside the calibration window are
    // geometrically downweighted on SPD(C).
    let Some(mut mean) = karcher_mean(&blocks, None, 1e-5, 10) else {
        return geometric_median_cov(hp, win);
    };
    for _ in 0..15 {
        let m_sq = mat_sqrt_sym(&mean);
        let Some(m_isq) = mat_inv_sqrt_sym(&mean, 1e-15) else { break };

        let mut logs = Vec::with_capacity(blocks.len());
        let mut weights = Vec::with_capacity(blocks.len());
        let mut wsum = 0.0;
        for b in &blocks {
            let mut whitened = m_isq.matmul(b).matmul(&m_isq);
            whitened.symmetrize();
            let Some(l) = mat_log_sym(&whitened) else { continue };
            let dist = l.frobenius_norm().max(1e-6);
            let w = 1.0 / dist;
            wsum += w;
            logs.push(l);
            weights.push(w);
        }
        if logs.is_empty() || wsum <= 0.0 { break; }

        let mut j = Matrix::zeros(n, n);
        for (l, w) in logs.iter().zip(&weights) {
            let wn = w / wsum;
            for (dst, &src) in j.data.iter_mut().zip(&l.data) {
                *dst += wn * src;
            }
        }
        j.symmetrize();
        let crit = j.frobenius_norm();
        let exp_j = mat_exp_sym(&j);
        mean = m_sq.matmul(&exp_j).matmul(&m_sq);
        mean.symmetrize();
        if crit < 1e-6 { break; }
    }
    mean.to_rows()
}

/// Calibrate on clean reference `cal` (row per channel, column per sample) using
/// the Euclidean geometric median (standard ASR).  Returns `None` for degenerate
/// input (fewer than two channels, ragged rows, or fewer samples than channels).
/// `cutoff` is the burst-rejection threshold in standard deviations.
pub fn calibrate(cal: &[Vec<f64>], fs: f64, cutoff: f64) -> Option<AsrState> {
    calibrate_with_metric(cal, fs, cutoff, AsrMetric::Euclidean)
}

/// Calibrate ASR on clean reference `cal` using the chosen covariance geometry
/// (`AsrMetric::Euclidean` for standard ASR, or `AsrMetric::Riemannian` for rASR).
pub fn calibrate_with_metric(
    cal:    &[Vec<f64>],
    fs:     f64,
    cutoff: f64,
    metric: AsrMetric,
) -> Option<AsrState> {
    let n = cal.len();
    if n < 2 { return None; }
    let t = cal[0].len();
    if t < n || cal.iter().any(|r| r.len() != t) { return None; }

    let win = ((0.5 * fs) as usize).clamp(n, t);
    let hp = highpass_rows(cal, fs);

    // Baseline: M = sqrtm(robust covariance); eigenbasis of M for thresholding.
    let cov = match metric {
        AsrMetric::Euclidean  => geometric_median_cov(&hp, win),
        AsrMetric::Riemannian => riemannian_median_cov(&hp, win),
    };
    let mixing = linalg::sqrtm_sym(&cov);
    let (_dm, vm) = linalg::jacobi_eigen(&mixing);
    let vmt = linalg::transpose(&vm); // row j = eigenvector j

    // Per-component threshold from the distribution of each component's windowed RMS
    // amplitude: fit a Gaussian to the clean (lower) portion and set the threshold at
    // mu + cutoff·sig (EEGLAB's fit_eeg_distribution, simplified).
    let y = linalg::matmul(&vmt, &hp); // n×t, y[j][t] = ⟨vⱼ, x(t)⟩
    let step = ((win as f64 * 0.34) as usize).max(1); // ~66% window overlap
    let mut thresh = vec![0.0; n];
    for (j, tj) in thresh.iter_mut().enumerate() {
        let mut rms: Vec<f64> = Vec::new();
        let mut s = 0;
        while s + win <= t {
            let acc: f64 = y[j][s..s + win].iter().map(|&v| v * v).sum();
            rms.push((acc / win as f64).sqrt());
            s += step;
        }
        if rms.is_empty() {
            rms.push((y[j].iter().map(|&v| v * v).sum::<f64>() / t as f64).sqrt());
        }
        let (mu, sig) = fit_clean_gaussian(rms);
        *tj = mu + cutoff * sig;
    }
    let threshold: Mat = (0..n).map(|j| (0..n).map(|k| thresh[j] * vmt[j][k]).collect()).collect();

    Some(AsrState { mixing, threshold })
}

/// The reconstruction matrix `R` for one window `[a, b)` of the high-passed
/// detection data.  A component (eigenvector of the window covariance) is *bad*
/// when its energy `√λ` exceeds the calibrated threshold `‖T·Aᵢ‖`; bad components
/// are dropped and reconstructed from the retained subspace via
/// `R = M·pinv(H)·Aᵀ` where `H = diag(keep)·Aᵀ·M`.  A fully-clean window returns
/// the identity.
fn window_recon(hp: &[Vec<f64>], a: usize, b: usize, m: &[Vec<f64>], t_mat: &[Vec<f64>]) -> Mat {
    let n = hp.len();
    let cov = covariance(hp, a, b);
    let (d, av) = linalg::jacobi_eigen(&cov); // A = av, columns are eigenvectors
    let tv = linalg::matmul(t_mat, &av);      // T·A, column i ↔ component i

    // Keep component i when its energy √λᵢ ≤ ‖(T·A)_i‖  ⇔  λᵢ ≤ ‖(T·A)_i‖².  Plus the
    // `maxdims` cap: the lowest-variance components are always kept so no window can
    // reconstruct more than a 0.66 fraction of the subspace.
    let n_protect = n - ((MAXDIMS_FRAC * n as f64).round() as usize).min(n);
    let mut order: Vec<usize> = (0..n).collect();
    order.sort_by(|&a, &b| d[a].partial_cmp(&d[b]).unwrap_or(std::cmp::Ordering::Equal));
    let mut keep = vec![false; n];
    for (rank, &i) in order.iter().enumerate() {
        let thr2: f64 = (0..n).map(|r| tv[r][i] * tv[r][i]).sum();
        keep[i] = rank < n_protect || d[i].max(0.0) <= thr2;
    }
    if keep.iter().all(|&k| k) { return linalg::identity(n); }

    // H = diag(keep)·(Aᵀ·M): zero the rows of the dropped components.
    let avt = linalg::transpose(&av); // Aᵀ
    let atm = linalg::matmul(&avt, m); // Aᵀ·M
    let h: Mat = (0..n).map(|i| if keep[i] { atm[i].clone() } else { vec![0.0; n] }).collect();
    // R = M · pinv(H) · Aᵀ.
    let mp = linalg::matmul(m, &linalg::pinv(&h, 1e-8));
    linalg::matmul(&mp, &avt)
}

/// Clean `data` (row per channel, column per sample) with a calibrated `state`.
/// Slides a half-overlapped window; each window's reconstruction `R` is derived from
/// the high-passed detection signal and applied as a **correction** to the original
/// samples — `clean = X + (R − I)·highpass(X)` — so clean regions pass through
/// untouched (preserving per-channel DC) and only artifact subspaces are replaced.
///
/// This whole-array `f64` path is the tested reference; production uses the
/// memory-lean [`clean`], which streams the recording in `f32` chunks.  Both share
/// [`chunk_correction`], so the reconstruction math is validated once here.
pub fn process(state: &AsrState, data: &[Vec<f64>], fs: f64, p: AsrParams) -> Vec<Vec<f64>> {
    let n = data.len();
    if n == 0 { return Vec::new(); }
    let t = data[0].len();
    if t == 0 || data.iter().any(|r| r.len() != t) { return data.to_vec(); }

    let mut win = ((p.window_s * fs) as usize).clamp(2, t);
    if win % 2 == 1 { win = (win + 1).min(t); }
    let hop = (win / 2).max(1);
    let blend = (win / 4).max(1);
    let hp = highpass_rows(data, fs);
    let corr = chunk_correction(&hp, |s, e| window_recon(&hp, s, e, &state.mixing, &state.threshold),
                                0, t, t, win, hop, blend);

    // `clean = X + correction`, so a clean window (R = I ⇒ correction 0) is untouched.
    let mut out = data.to_vec();
    for (i, ci) in corr.iter().enumerate() {
        for (off, &c) in ci.iter().enumerate() { out[i][off] += c; }
    }
    out
}

/// Target processing-chunk length (seconds) for [`clean`].  Only a few chunks are
/// resident at once, so peak memory is bounded independent of file length.
const CHUNK_S: f64 = 30.0;
/// Warmup margin (seconds) around each chunk so the chunk-local zero-phase high-pass
/// has settled (and the tail has a full look-ahead window) before the kept region.
const CHUNK_MARGIN_S: f64 = 1.0;

/// Memory-lean whole-recording clean, used in production.  Streams the recording in
/// fixed-size time chunks (processed `num_cpus` at a time), reading only a chunk plus
/// margins at a time via `read(i0, i1)` (kept-channel `f32` samples for `[i0, i1)`) —
/// so the full recording is never materialized: peak memory is ~1× the recording (the
/// `f32` output) plus a few live chunks.  `total` = samples per channel, `n` =
/// channels.  When given, `progress` is set to the percent (0–100) complete.
///
/// `read` must return exactly `n` channel rows, each of length `i1 − i0`.  It is
/// called from worker threads, so it must be `Sync` (e.g. a closure over an
/// `Arc<dyn SignalSource>` calling `read_raw`).
pub fn clean_streaming(
    state: &AsrState, n: usize, total: usize, fs: f64, p: AsrParams,
    read: impl Fn(usize, usize) -> Vec<Vec<f32>> + Sync,
    progress: Option<&std::sync::atomic::AtomicU32>,
) -> Vec<Vec<f32>> {
    use std::sync::atomic::Ordering;
    if n == 0 || total == 0 { return vec![Vec::new(); n]; }
    let t = total;

    let mut win = ((p.window_s * fs) as usize).clamp(2, t);
    if win % 2 == 1 { win = (win + 1).min(t); }
    let hop = (win / 2).max(1);
    let blend = (win / 4).max(1);
    let margin = ((CHUNK_MARGIN_S * fs) as usize).max(win);
    let chunk_len = ((CHUNK_S * fs) as usize).max(win * 2);

    let mut out: Vec<Vec<f32>> = vec![vec![0.0; t]; n];
    let ranges: Vec<(usize, usize)> = (0..t).step_by(chunk_len)
        .map(|s| (s, (s + chunk_len).min(t)))
        .collect();

    // Process `num_cpus` chunks at a time; write each batch's results and drop them
    // before the next batch so only a bounded number of chunks are ever resident.
    let cores = rayon::current_num_threads().max(1);
    let mut done = 0usize;
    for batch in ranges.chunks(cores) {
        let segs: Vec<(usize, Vec<Vec<f32>>)> = batch.par_iter().map(|&(start, end)| {
            // Read the chunk + margins (the only per-chunk large allocation) as f64.
            let rs = start.saturating_sub(margin);
            let re = (end + win + margin).min(t);
            let seg: Vec<Vec<f64>> = read(rs, re).into_iter()
                .map(|row| row.into_iter().map(|v| v as f64).collect())
                .collect();
            let hp = highpass_rows(&seg, fs);
            // Correction for [start, end) in this segment's local index space.
            let (ls, le) = (start - rs, end - rs);
            let proc_e = (le + win).min(re - rs);
            let corr = chunk_correction(&hp, |s, e| window_recon(&hp, s, e, &state.mixing, &state.threshold),
                                        ls, le, proc_e, win, hop, blend);
            let cleaned: Vec<Vec<f32>> = (0..n).map(|i| {
                (0..(le - ls)).map(|o| (seg[i][ls + o] + corr[i][o]) as f32).collect()
            }).collect();
            (start, cleaned)
        }).collect();
        for (start, cleaned) in segs {
            for (i, ci) in cleaned.iter().enumerate() {
                out[i][start..start + ci.len()].copy_from_slice(ci);
            }
        }
        done += batch.iter().map(|&(s, e)| e - s).sum::<usize>();
        if let Some(pr) = progress { pr.store(((done * 100 / t) as u32).min(100), Ordering::Relaxed); }
    }
    out
}

/// In-memory convenience wrapper over [`clean_streaming`] — reads slices of an
/// already-materialized recording.  Used by tests; production streams from the source.
pub fn clean(state: &AsrState, data: &[Vec<f32>], fs: f64, p: AsrParams) -> Vec<Vec<f32>> {
    let n = data.len();
    let total = data.first().map_or(0, |r| r.len());
    if n == 0 || total == 0 || data.iter().any(|r| r.len() != total) {
        return data.to_vec();
    }
    clean_streaming(state, n, total, fs, p,
        |i0, i1| data.iter().map(|r| r[i0..i1].to_vec()).collect(), None)
}

/// Online (streaming, causal-with-delay) ASR finalizer for a **live** stream.
///
/// The batch [`process`]/[`clean_streaming`] paths clean a whole finite recording; a live
/// stream grows without end, so instead this holds the calibrated [`AsrState`] and, on each
/// [`advance`](Self::advance), finalizes cleaned samples up to `head − (win + margin)` — the
/// bounded look-ahead delay that guarantees every finalized sample has the full settled
/// window the reference math assumes.  It reuses [`chunk_correction`] and [`highpass_rows`]
/// **unchanged** (windows are placed on the same global hop grid, so the output matches the
/// offline path within the reconstruction tolerance), recomputing a short grid-aligned
/// look-back each call for crossfade continuity and emitting only the newly-settled samples.
pub struct AsrLive {
    state:     AsrState,
    fs:        f64,
    n:         usize,
    win:       usize,
    hop:       usize,
    blend:     usize,
    margin:    usize,
    finalized: usize,   // absolute count of cleaned samples emitted so far
    /// Memoized window reconstructions keyed by **absolute** window-start index (always
    /// hop-aligned).  Each [`advance`](Self::advance) re-processes a fixed look-back for
    /// crossfade continuity, so without this every tick recomputed ~`delay/hop` full-window
    /// eigensolves that a previous tick already produced — the redundancy that saturated the
    /// worker.  A window's recon is a pure function of its settled `hp` samples and the
    /// (fixed-until-refit) model, so caching it is exact.  Pruned to the live look-back each
    /// call, so it holds only ~`delay/hop` entries; cleared on [`refit`](Self::refit).
    recon:     std::collections::HashMap<usize, Mat>,
}

/// The live windowing geometry `(win, hop, blend, margin)` for a rate/params — a function of
/// `fs` and the window length alone, *not* of the calibration.  Shared by [`AsrLive::new`]
/// and [`live_delay`] so the two can't drift (a cutoff re-fit leaves all of it unchanged,
/// which is what lets [`AsrLive::refit`] swap only the state).
fn live_geometry(fs: f64, p: AsrParams) -> (usize, usize, usize, usize) {
    let mut win = ((p.window_s * fs) as usize).max(2);
    if win % 2 == 1 { win += 1; }
    let hop    = (win / 2).max(1);
    let blend  = (win / 4).max(1);
    let margin = ((CHUNK_MARGIN_S * fs) as usize).max(win);
    (win, hop, blend, margin)
}

/// The live look-ahead delay (samples), `win + margin` — how far the cleaned edge trails the
/// raw write head.  Exposed so the UI can show the "~Xs behind" figure while the (now
/// off-thread) model fit is still running and no [`AsrLive`] exists yet.
pub fn live_delay(fs: f64, p: AsrParams) -> usize {
    let (win, _, _, margin) = live_geometry(fs, p);
    win + margin
}

/// Scatter a scoped cleaning's `cleaned` rows back over `full` at the source positions `rows`.
///
/// ASR is scoped to the scalp-EEG channels — an ECG's QRS spikes or a bounded SpO2 trace would
/// dominate the burst covariance and make the model one of the wrong thing — so the cleaner only
/// ever sees a subset. The rest of the recording must still reach the consumer untouched and in
/// source order, and this is the step that puts it back. Shared by the file path
/// (`app::batch::asr_clean_scoped`) and the live worker (`app::loader::spawn_live_asr`) so the two
/// cannot drift on what cleaning is allowed to modify.
///
/// A row whose length doesn't match its cleaned counterpart is left alone rather than half-written.
pub fn scatter_cleaned(full: &mut [Vec<f32>], rows: &[usize], cleaned: &[Vec<f32>]) {
    for (k, &c) in rows.iter().enumerate() {
        if let (Some(dst), Some(src)) = (full.get_mut(c), cleaned.get(k)) {
            if dst.len() == src.len() { dst.clone_from(src); }
        }
    }
}

impl AsrLive {
    /// Build a finalizer from a completed calibration, beginning to clean at absolute
    /// sample index `start` (the raw write head at calibration time — cleaning runs
    /// *forward* from there).  `win`/`hop`/`blend`/`margin` mirror [`clean_streaming`]
    /// (there's no fixed length to clamp `win` against, so a live stream just uses the
    /// nominal window).
    pub fn new(state: AsrState, fs: f64, p: AsrParams, start: usize) -> Self {
        let (win, hop, blend, margin) = live_geometry(fs, p);
        let n = state.mixing.len();
        AsrLive { state, fs, n, win, hop, blend, margin, finalized: start,
                  recon: std::collections::HashMap::new() }
    }

    /// Absolute number of cleaned samples finalized so far (the cleaned edge, `win+margin`
    /// behind the live write head).
    pub fn finalized(&self) -> usize { self.finalized }

    /// The fixed look-ahead delay (samples) between the raw write head and the cleaned edge.
    pub fn delay(&self) -> usize { self.win + self.margin }

    /// The window hop (samples) — the grid corrections are aligned to.  The worker finalizes
    /// in much smaller (~15 ms) steps than this for a smooth write-head; hop-sized batching is
    /// still exercised as a correctness invariant by `tests::live_finalizer_hop_batched_matches_batch`.
    pub fn hop(&self) -> usize { self.hop }

    /// Swap in a re-fitted model (a cutoff tweak) **without disturbing the cursor**.  The
    /// windowing (`win`/`hop`/`blend`/`margin`) depends only on `fs` and the window length,
    /// not on the calibration, so a cutoff change touches nothing but `state`: cleaning
    /// continues from exactly where it is, already-emitted samples keeping the prior model
    /// and everything from here using the new one.  Applied by the worker itself (which
    /// holds the authoritative `finalized`), so no cross-thread cursor can drift.
    pub fn refit(&mut self, state: AsrState) {
        debug_assert_eq!(state.mixing.len(), self.n, "re-fit changed the channel count");
        self.state = state;
        self.recon.clear();   // cached recons were computed under the old model
    }

    /// Finalize cleaned samples up to `head − (win + margin)`, reading raw samples via
    /// `read(i0, i1)` (kept-channel `f32`, `n` rows each `i1 − i0` long — e.g. a live ring
    /// read).  Returns the newly-finalized cleaned rows (`n` rows, possibly empty when the
    /// stream hasn't advanced a full delay yet) and advances the internal cursor.
    pub fn advance(&mut self, head: usize,
                   read: impl Fn(usize, usize) -> Vec<Vec<f32>>) -> Vec<Vec<f32>> {
        let target = head.saturating_sub(self.win + self.margin);
        // Finalize whatever is newly settled *this frame* (even a few samples) so the cleaned
        // edge advances smoothly, matching the raw live path — batching into `hop` chunks
        // made the write head jump forward ~0.25 s at a time.  Each call reprocesses a small
        // fixed look-back (a ~2 s high-pass + a handful of window reconstructions, ~2M ops);
        // cheap enough to run per frame, unlike the whole-window re-decode it replaced.
        if target <= self.finalized { return vec![Vec::new(); self.n]; }

        // Windows start on the same global hop grid as the offline path (so corrections
        // coincide), one look-back window before the kept region for crossfade continuity;
        // the hp read reaches a further `margin` earlier so the zero-phase filter is settled
        // by the kept region.  The right edge carries the full look-ahead + settle margin.
        let ps         = self.finalized.saturating_sub(self.win + self.margin);
        let proc_start = (ps / self.hop) * self.hop;
        let rs         = proc_start.saturating_sub(self.margin);
        let re         = (target + self.win + self.margin).min(head);

        let seg: Vec<Vec<f64>> = read(rs, re).into_iter()
            .map(|row| row.into_iter().map(|v| v as f64).collect())
            .collect();
        if seg.len() != self.n || seg.first().map_or(0, Vec::len) < (re - rs) {
            return vec![Vec::new(); self.n];   // short read (aged out); try again next tick
        }
        let hp = highpass_rows(&seg, self.fs);

        let ls     = proc_start - rs;
        let le     = target - rs;
        let proc_e = (le + self.win).min(re - rs);
        // Reconstruct through the memoized cache: a window is keyed by its absolute start
        // (`rs + s`, hop-aligned), so the look-back this tick shares with the last is a hit
        // and only the newly-settled window is actually computed.  Truncated frontier windows
        // (`e - s < win`) are never cached — they become full once more data arrives.  Disjoint
        // borrows: `mixing`/`thr` read `self.state`, `cache` is `&mut self.recon`.
        let (win, mixing, thr) = (self.win, &self.state.mixing, &self.state.threshold);
        let cache = &mut self.recon;
        let corr   = chunk_correction(&hp, |s, e| {
            if e - s != win { return window_recon(&hp, s, e, mixing, thr); }
            let key = rs + s;
            if let Some(r) = cache.get(&key) { return r.clone(); }
            let r = window_recon(&hp, s, e, mixing, thr);
            cache.insert(key, r.clone());
            r
        }, ls, le, proc_e, self.win, self.hop, self.blend);
        // Drop windows older than this tick's look-back start (the oldest ever referenced).
        cache.retain(|&k, _| k >= proc_start);

        // Emit only [finalized, target): raw + correction, offset into the grid-aligned corr.
        let emit_off = self.finalized - proc_start;
        let keep     = target - self.finalized;
        let base     = self.finalized - rs;
        let cleaned: Vec<Vec<f32>> = (0..self.n).map(|i| {
            (0..keep).map(|k| (seg[i][base + k] + corr[i][emit_off + k]) as f32).collect()
        }).collect();
        self.finalized = target;
        cleaned
    }
}

/// Compute the ASR correction `(R − I)·hp` for the samples `[start, keep_end)` of
/// one chunk.  Windows slide from `start` (up to `proc_end`, a forward margin so the
/// tail is covered by full windows), each applying its full correction with a
/// raised-cosine crossfade over the first `blend` samples of the overlap with the
/// previous window.  Returns `n × (keep_end − start)` corrections.
/// The window reconstruction `window_recon(hp, s, e, …)` is the expensive part (an
/// eigensolve + pinv, ~17 ms at 64 ch), so it is supplied as a closure rather than called
/// directly: the batch callers pass one that just computes it, while the live finalizer
/// passes one that memoizes by absolute grid position (a window's recon is stable once its
/// settle margin has arrived, so the look-back it re-processes every tick is computed once).
#[allow(clippy::too_many_arguments)]
fn chunk_correction(
    hp: &[Vec<f64>], mut recon: impl FnMut(usize, usize) -> Vec<Vec<f64>>,
    start: usize, keep_end: usize, proc_end: usize,
    win: usize, hop: usize, blend: usize,
) -> Vec<Vec<f64>> {
    let n = hp.len();
    let keep_len = keep_end - start;
    let mut corr = vec![vec![0.0; keep_len]; n];
    let mut written = vec![false; keep_len];
    let mut s = start;
    while s < keep_end {
        let e = (s + win).min(proc_end);
        let r = recon(s, e);
        for off in 0..(e - s) {
            let tt = s + off;
            if tt >= keep_end { break; }
            let local = tt - start;
            let a = if written[local] && off < blend {
                0.5 * (1.0 - (std::f64::consts::PI * off as f64 / blend as f64).cos()) // 0→1
            } else {
                1.0
            };
            for i in 0..n {
                let cnew: f64 = (0..n).map(|j| r[i][j] * hp[j][tt]).sum::<f64>() - hp[i][tt];
                corr[i][local] = (1.0 - a) * corr[i][local] + a * cnew;
            }
            written[local] = true;
        }
        s += hop;
    }
    corr
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::f64::consts::PI;

    /// Deterministic multi-channel "clean" data: sinusoids with a slow amplitude
    /// modulation (so windowed statistics genuinely vary) plus a small
    /// incommensurate wobble — like real EEG, fixed and RNG-free.
    fn clean_data(n: usize, t: usize, fs: f64) -> Vec<Vec<f64>> {
        (0..n).map(|c| {
            (0..t).map(|i| {
                let s = i as f64 / fs;
                let amp = 1.0 + 0.4 * (2.0 * PI * 0.3 * s + c as f64).sin();
                let base = (2.0 * PI * (6.0 + c as f64) * s).sin()
                    + 0.5 * (2.0 * PI * (11.0 + 2.0 * c as f64) * s).sin();
                amp * base + 0.2 * (i as f64 * 0.13 + c as f64 * 1.7).sin()
            }).collect()
        }).collect()
    }

    /// With a high cutoff nothing is flagged, so the correction is zero and process
    /// reproduces the input essentially exactly (DC preserved).
    #[test]
    fn clean_data_passes_through() {
        let (n, t, fs) = (4, 2000, 200.0);
        let x = clean_data(n, t, fs);
        let st = calibrate(&x, fs, 1000.0).unwrap();
        let y = process(&st, &x, fs, AsrParams::default());
        for c in 0..n {
            for i in 0..t {
                assert!((y[c][i] - x[c][i]).abs() < 1e-6, "ch{c}[{i}] {} vs {}", y[c][i], x[c][i]);
            }
        }
    }

    /// A per-channel DC offset survives cleaning untouched (the correction acts only
    /// on the high-passed band).
    #[test]
    fn preserves_dc_offset() {
        let (n, t, fs) = (4, 2000, 200.0);
        let mut x = clean_data(n, t, fs);
        for (c, row) in x.iter_mut().enumerate() {
            let dc = 50.0 + 10.0 * c as f64;
            for v in row.iter_mut() { *v += dc; }
        }
        let st = calibrate(&x, fs, 1000.0).unwrap();
        let y = process(&st, &x, fs, AsrParams::default());
        for c in 0..n {
            let mean_in: f64 = x[c].iter().sum::<f64>() / t as f64;
            let mean_out: f64 = y[c].iter().sum::<f64>() / t as f64;
            assert!((mean_out - mean_in).abs() < 1e-3, "ch{c} DC drift: {mean_out} vs {mean_in}");
        }
    }

    /// A large transient burst injected into one window is strongly attenuated,
    /// while a clean control window elsewhere is left essentially untouched.
    #[test]
    fn attenuates_injected_burst() {
        let (n, t, fs) = (4, 4000, 200.0);
        let clean = clean_data(n, t, fs);
        let st = calibrate(&clean, fs, 10.0).unwrap();

        // Corrupt channel 0 with a big spike train over samples [2000, 2100).
        let mut x = clean.clone();
        let (bs, be) = (2000, 2100);
        for i in bs..be {
            x[0][i] += 15.0 * ((i - bs) as f64 * 0.7).sin();
        }
        let y = process(&st, &x, fs, AsrParams::default());

        let peak = |v: &[f64], a: usize, b: usize| v[a..b].iter().fold(0.0f64, |m, &x| m.max(x.abs()));
        let burst_in  = peak(&x[0], bs, be);
        let burst_out = peak(&y[0], bs, be);
        assert!(burst_out < 0.6 * burst_in, "burst not attenuated: {burst_out} vs {burst_in}");

        // A clean control window stays close to the original (RMS within ~15%).
        let (cs, ce) = (400, 900);
        let rms = |v: &[f64]| (v[cs..ce].iter().map(|x| x * x).sum::<f64>() / (ce - cs) as f64).sqrt();
        for c in 0..n {
            let (ri, ro) = (rms(&x[c]), rms(&y[c]));
            assert!((ro - ri).abs() < 0.15 * ri + 1e-6, "ch{c} control drift: {ro} vs {ri}");
        }
    }

    /// The clean-Gaussian fit recovers the underlying mean/std from a distribution
    /// whose upper tail is contaminated by artifacts — the property median+MAD lacks
    /// and the reason ASR thresholds must be fit to the clean portion only.
    #[test]
    fn clean_fit_ignores_artifact_tail() {
        // 900 "clean" samples ~N(10, 2) (deterministic via the probit), plus 100
        // huge artifact values that must NOT inflate the estimated mean/std.
        let mut v: Vec<f64> = (0..900).map(|i| {
            10.0 + 2.0 * inv_normal_cdf((i as f64 + 0.5) / 900.0)
        }).collect();
        v.extend((0..100).map(|i| 500.0 + i as f64)); // artifact tail
        let (mu, sig) = fit_clean_gaussian(v);
        assert!((mu - 10.0).abs() < 0.6, "mu = {mu}");
        assert!((sig - 2.0).abs() < 0.6, "sig = {sig}");
    }

    /// The memory-lean `f32` `clean` path agrees with `process`: a clean signal
    /// passes through (within f32 precision) and an injected burst is attenuated —
    /// exercising the chunked/streamed driver, including a chunk boundary crossed by
    /// forcing a tiny chunk size via a long recording.
    #[test]
    fn clean_f32_matches_process() {
        let (n, fs) = (4, 200.0);
        // Long enough (>30 s at 200 Hz) that `clean` spans multiple chunks.
        let t = 8000;
        let clean_sig = clean_data(n, t, fs);
        let f32sig: Vec<Vec<f32>> = clean_sig.iter().map(|r| r.iter().map(|&v| v as f32).collect()).collect();
        let st = calibrate(&clean_sig, fs, 1000.0).unwrap();
        let y = clean(&st, &f32sig, fs, AsrParams::default());
        for c in 0..n {
            for i in 0..t {
                assert!((y[c][i] - f32sig[c][i]).abs() < 1e-2, "ch{c}[{i}] {} vs {}", y[c][i], f32sig[c][i]);
            }
        }

        // Burst near a likely chunk boundary is attenuated.
        let mut x = f32sig.clone();
        let (bs, be) = (6000, 6100);
        for i in bs..be { x[0][i] += 15.0 * ((i - bs) as f32 * 0.7).sin(); }
        let st2 = calibrate(&clean_sig, fs, 10.0).unwrap();
        let cleaned = clean(&st2, &x, fs, AsrParams::default());
        let peak = |v: &[f32], a: usize, b: usize| v[a..b].iter().fold(0.0f32, |m, &x| m.max(x.abs()));
        assert!(peak(&cleaned[0], bs, be) < 0.6 * peak(&x[0], bs, be), "burst not attenuated");
    }

    /// Degenerate calibration input is rejected rather than panicking.
    #[test]
    fn rejects_degenerate_input() {
        let fs = 100.0;
        assert!(calibrate(&[vec![1.0; 50]], fs, 20.0).is_none());          // 1 channel
        assert!(calibrate(&[vec![1.0], vec![2.0]], fs, 20.0).is_none());   // T < n
        assert!(calibrate(&[vec![1.0, 2.0], vec![3.0]], fs, 20.0).is_none()); // ragged
    }

    /// Chunk-boundary continuity: the streamed `clean` output must track the
    /// monolithic `process` output across a chunk seam.  The per-chunk margins make
    /// them agree tightly in clean regions, and stay within a small fraction of the
    /// artifact amplitude even for a burst straddling the seam — i.e. the chunking
    /// injects no discontinuity at the 30 s boundary.
    #[test]
    fn streaming_matches_monolithic_across_chunk_seam() {
        let (n, fs) = (4, 200.0);
        let t = 8000; // 40 s @ 200 Hz ⇒ an internal chunk seam at sample 6000.
        let clean_sig = clean_data(n, fs as usize * 40, fs);
        let st = calibrate(&clean_sig, fs, 10.0).unwrap();

        // 12 µV burst straddling the seam at 6000.
        let mut x = clean_sig.clone();
        for i in 5960..6040 { x[0][i] += 12.0 * ((i - 5960) as f64 * 0.6).sin(); }

        let mono = process(&st, &x, fs, AsrParams::default());
        let f32sig: Vec<Vec<f32>> = x.iter().map(|r| r.iter().map(|&v| v as f32).collect()).collect();
        let streamed = clean(&st, &f32sig, fs, AsrParams::default());

        // Clean regions (away from the burst) must match tightly — no seam glitch.
        // The burst/seam zone may differ by a small fraction of the 12 µV artifact.
        let mut clean_diff = 0.0f64;
        let mut seam_diff  = 0.0f64;
        for c in 0..n {
            for i in 0..t {
                let d = (streamed[c][i] as f64 - mono[c][i]).abs();
                if (5000..6600).contains(&i) { seam_diff = seam_diff.max(d); }
                else                         { clean_diff = clean_diff.max(d); }
            }
        }
        assert!(clean_diff < 5e-2, "clean-region seam glitch: {clean_diff}");
        assert!(seam_diff  < 1.2,  "seam/burst divergence {seam_diff} exceeds ~10% of the 12 µV burst");
    }

    /// The online [`AsrLive`] finalizer, fed a stream in irregular growing heads, must
    /// reproduce the offline [`process`] over its finalized region within the same
    /// reconstruction tolerance — live ASR is the same math with a bounded delay.
    #[test]
    fn live_finalizer_matches_batch() {
        let (n, fs) = (4, 200.0);
        let t = 6000; // 30 s @ 200 Hz
        let clean_sig = clean_data(n, t, fs);
        let st = calibrate(&clean_sig, fs, 10.0).unwrap();

        // A 12 µV burst partway through, so the reconstruction is non-trivial.
        let mut x = clean_sig.clone();
        for i in 3000..3080 { x[0][i] += 12.0 * ((i - 3000) as f64 * 0.6).sin(); }

        let batch = process(&st, &x, fs, AsrParams::default());

        // Feed the finalizer in irregular, non-hop-aligned head increments (bursty arrival).
        let live_st = calibrate(&clean_sig, fs, 10.0).unwrap();   // deterministic ⇒ identical
        let mut live = AsrLive::new(live_st, fs, AsrParams::default(), 0);
        let read = |i0: usize, i1: usize| -> Vec<Vec<f32>> {
            x.iter().map(|r| r[i0..i1].iter().map(|&v| v as f32).collect()).collect()
        };
        let mut out: Vec<Vec<f32>> = vec![Vec::new(); n];
        let mut head = 0usize;
        while head < t {
            head = (head + 137).min(t);
            let rows = live.advance(head, &read);
            for i in 0..n { out[i].extend_from_slice(&rows[i]); }
        }
        let m = live.finalized();
        assert!(m >= t - (live.delay() + 200), "finalized too little: {m}/{t}");

        let mut clean_diff = 0.0f64;
        let mut burst_diff = 0.0f64;
        for c in 0..n {
            for i in 0..m {
                let d = (out[c][i] as f64 - batch[c][i]).abs();
                if (2800..3300).contains(&i) { burst_diff = burst_diff.max(d); }
                else                         { clean_diff = clean_diff.max(d); }
            }
        }
        assert!(clean_diff < 5e-2, "live vs batch clean-region drift: {clean_diff}");
        assert!(burst_diff < 1.2,  "live vs batch burst divergence: {burst_diff}");
    }

    /// Scoped live cleaning: the worker gathers the scalp-EEG rows, cleans only those, and
    /// scatters them back over the raw span.  This pins the bug that scoping fixed — before it,
    /// the live path fed *every* channel to `calibrate`, so a 500 µV ECG or a bounded SpO2 trace
    /// dominated the burst covariance and changed what ASR rejected on the **brain** channels.
    ///
    /// Two things must hold: the non-EEG row comes back exactly as captured, and the EEG rows
    /// match offline `process` over the EEG-only data — i.e. the loud neighbour changed nothing.
    /// Source order is interleaved (EEG at 0/1/3/4, the intruder at 2) so a scatter that merely
    /// appended rather than indexing would fail.
    #[test]
    fn live_scoped_cleaning_ignores_non_eeg_rows() {
        let (n_eeg, fs) = (4, 200.0);
        let t = 6000;   // 30 s @ 200 Hz
        let mut eeg = clean_data(n_eeg, t, fs);
        for i in 3000..3080 { eeg[0][i] += 12.0 * ((i - 3000) as f64 * 0.6).sin(); }

        let st    = calibrate(&clean_data(n_eeg, t, fs), fs, 10.0).unwrap();
        let batch = process(&st, &eeg, fs, AsrParams::default());

        // Mixed source order: EEG rows scattered around a large non-EEG row at index 2.
        let sel = [0usize, 1, 3, 4];
        // A QRS-like intruder: sharp ~800 µV spikes at 1 Hz over a slow baseline.  The *shape*
        // is the point — a smooth high-amplitude sine barely perturbs the EEG reconstruction
        // (measured: 0.29 µV), because ASR rejects on transients.  Spikes are what trip the
        // burst detector and, through the mixing matrix, drag the brain channels with them.
        let ecg: Vec<f32> = (0..t).map(|i| {
            let phase = i % 200;
            let qrs   = if phase < 3 { 800.0 * (1.0 - phase as f64 / 3.0) } else { 0.0 };
            (qrs + 20.0 * (i as f64 * 0.02).sin()) as f32
        }).collect();
        let mut src: Vec<Vec<f32>> = vec![vec![0.0; t]; 5];
        for (k, &c) in sel.iter().enumerate() {
            src[c] = eeg[k].iter().map(|&v| v as f32).collect();
        }
        src[2] = ecg.clone();

        // Mirror `spawn_live_asr`: calibrate on the EEG rows only, gather them for each read,
        // then scatter the cleaned result back over an untouched raw read of the same span.
        let live_st  = calibrate(&clean_data(n_eeg, t, fs), fs, 10.0).unwrap();
        let mut live = AsrLive::new(live_st, fs, AsrParams::default(), 0);
        let read = |i0: usize, i1: usize| -> Vec<Vec<f32>> {
            sel.iter().map(|&c| src[c][i0..i1].to_vec()).collect()
        };
        let mut out: Vec<Vec<f32>> = vec![Vec::new(); 5];
        let mut head = 0usize;
        while head < t {
            let prev = live.finalized();
            head = (head + 137).min(t);
            let cleaned = live.advance(head, read);
            let m = cleaned[0].len();
            if m == 0 { continue; }
            let mut full: Vec<Vec<f32>> =
                (0..5).map(|c| src[c][prev..prev + m].to_vec()).collect();
            scatter_cleaned(&mut full, &sel, &cleaned);
            for c in 0..5 { out[c].extend_from_slice(&full[c]); }
        }
        let m = live.finalized();
        assert!(m >= t - (live.delay() + 200), "finalized too little: {m}/{t}");

        // 1. The non-EEG row never entered the cleaning — bit-identical to what was captured.
        assert_eq!(out[2].as_slice(), &ecg[..m], "non-EEG row was modified by ASR");

        // 2. The EEG rows match offline `process` over the EEG-only data, to the same
        //    reconstruction tolerance `live_finalizer_matches_batch` uses.
        let (mut clean_diff, mut burst_diff) = (0.0f64, 0.0f64);
        for (k, &c) in sel.iter().enumerate() {
            for i in 0..m {
                let d = (out[c][i] as f64 - batch[k][i]).abs();
                if (2800..3300).contains(&i) { burst_diff = burst_diff.max(d); }
                else                         { clean_diff = clean_diff.max(d); }
            }
        }
        assert!(clean_diff < 5e-2, "scoped live vs offline EEG-only drift: {clean_diff}");
        assert!(burst_diff < 1.2,  "scoped live vs offline EEG-only burst divergence: {burst_diff}");

        // 3. …and the intruder is not inert, so 1–2 above have teeth.  This is the *old*
        //    behaviour: calibrate and clean over all five rows.  If including a 500 µV non-EEG
        //    neighbour made no difference to the brain channels, the scoping would be pointless
        //    and this test would pass no matter what the code did.  Measured: **12.7 µV** on the
        //    EEG rows — the same order as the 12 µV burst the cleaner exists to remove, i.e. the
        //    unscoped path was corrupting brain channels by about as much as it was fixing.
        let mixed: Vec<Vec<f64>> = src.iter()
            .map(|r| r.iter().map(|&v| v as f64).collect()).collect();
        let unscoped_st = calibrate(&mixed, fs, 10.0).unwrap();
        let unscoped    = process(&unscoped_st, &mixed, fs, AsrParams::default());
        let worst = sel.iter().enumerate()
            .flat_map(|(k, &c)| (0..m).map(move |i| (k, c, i)))
            .fold(0.0f64, |acc, (k, c, i)| acc.max((unscoped[c][i] - batch[k][i]).abs()));
        assert!(worst > 1.0,
                "unscoped cleaning barely differs ({worst}) — the fixture's non-EEG row is too \
                 tame for this test to prove anything");
    }

    /// The background worker gates `advance` on `head − finalized ≥ delay + hop`, so each
    /// call finalises ≈ a hop of output rather than a frame's worth — the redundancy cut
    /// that lets it keep up at high channel counts.  That gating is just a coarser head
    /// cadence, so the finalised region must still reproduce offline [`process`] exactly
    /// (the invariant that keeps the worker bit-identical to the tested kernel).
    #[test]
    fn live_finalizer_hop_batched_matches_batch() {
        let (n, fs) = (4, 200.0);
        let t = 6000; // 30 s @ 200 Hz
        let clean_sig = clean_data(n, t, fs);
        let st = calibrate(&clean_sig, fs, 10.0).unwrap();

        let mut x = clean_sig.clone();
        for i in 3000..3080 { x[0][i] += 12.0 * ((i - 3000) as f64 * 0.6).sin(); }
        let batch = process(&st, &x, fs, AsrParams::default());

        let live_st = calibrate(&clean_sig, fs, 10.0).unwrap();
        let mut live = AsrLive::new(live_st, fs, AsrParams::default(), 0);
        let read = |i0: usize, i1: usize| -> Vec<Vec<f32>> {
            x.iter().map(|r| r[i0..i1].iter().map(|&v| v as f32).collect()).collect()
        };
        // The head grows a few samples at a time (a realistic delivery cadence), but the
        // worker only calls advance once at least `delay + hop` are unfinalised — exactly
        // the gate `app::loader::spawn_live_asr` applies.
        let (delay, hop) = (live.delay(), live.hop());
        let mut out: Vec<Vec<f32>> = vec![Vec::new(); n];
        let mut head = 0usize;
        while head < t {
            head = (head + 11).min(t);              // bursty arrival, not hop-aligned
            if head - live.finalized() < delay + hop { continue; }   // gate closed
            let rows = live.advance(head, &read);
            for i in 0..n { out[i].extend_from_slice(&rows[i]); }
        }
        // Flush the tail the gate is still holding back (the real worker keeps ticking).
        let rows = live.advance(t, &read);
        for i in 0..n { out[i].extend_from_slice(&rows[i]); }

        let m = live.finalized();
        assert!(m >= t - (delay + hop + 200), "finalized too little: {m}/{t}");

        let mut clean_diff = 0.0f64;
        let mut burst_diff = 0.0f64;
        for c in 0..n {
            for i in 0..m {
                let d = (out[c][i] as f64 - batch[c][i]).abs();
                if (2800..3300).contains(&i) { burst_diff = burst_diff.max(d); }
                else                         { clean_diff = clean_diff.max(d); }
            }
        }
        assert!(clean_diff < 5e-2, "hop-batched clean-region drift: {clean_diff}");
        assert!(burst_diff < 1.2,  "hop-batched burst divergence: {burst_diff}");
    }

    #[test]
    fn riemannian_rasr_attenuates_burst_and_passes_clean_data() {
        let (n, fs) = (4, 200.0);
        let t = 4000; // 20 s @ 200 Hz
        let clean = clean_data(n, t, fs);
        let state = calibrate_with_metric(&clean, fs, 8.0, AsrMetric::Riemannian).unwrap();

        // 1. Clean data passes through essentially untouched.
        let out_clean = process(&state, &clean, fs, AsrParams::default());
        let mut max_clean_err = 0.0f64;
        for c in 0..n {
            for i in 200..t - 200 {
                max_clean_err = max_clean_err.max((out_clean[c][i] - clean[c][i]).abs());
            }
        }
        assert!(max_clean_err < 1e-6, "rASR altered clean data by {max_clean_err}");

        // 2. Large injected burst on channel 0 is strongly attenuated.
        let mut x = clean.clone();
        for i in 2000..2100 { x[0][i] += 25.0 * ((i - 2000) as f64 * 0.5).sin(); }
        let out_burst = process(&state, &x, fs, AsrParams::default());
        let raw_peak: f64 = (2000..2100).map(|i| (x[0][i] - clean[0][i]).abs()).fold(0.0, f64::max);
        let res_peak: f64 = (2000..2100).map(|i| (out_burst[0][i] - clean[0][i]).abs()).fold(0.0, f64::max);
        assert!(
            res_peak < raw_peak * 0.35,
            "rASR did not attenuate burst enough: raw={raw_peak:.2}, residual={res_peak:.2}"
        );
    }
}


