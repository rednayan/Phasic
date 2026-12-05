//! Multitaper spectral estimation using Discrete Prolate Spheroidal Sequences
//! (Slepian tapers; Slepian 1978, Grünbaum 1981, Thomson 1982, Prerau et al. 2017).
//!
//! Pure DSP, no UI/IO, zero external linear-algebra crates — compiles identically
//! on native desktop and `wasm32`.
//!
//! ## Algorithm
//! 1. **Exact DPSS tapers via Grünbaum's (1981) commuting tridiagonal matrix:**
//!    Instead of diagonalizing the exponentially ill-conditioned Toeplitz sinc
//!    matrix `Sᵢⱼ = sin(2πW(i−j)) / (π(i−j))` (whose top eigenvalues cluster
//!    near `1.0`), we construct the symmetric tridiagonal matrix `T` with
//!    `dᵢ = ((N − 1)/2 − i)² cos(2πW)` and `eᵢ = (i + 1)(N − 1 − i) / 2`, which
//!    shares the exact same eigenvectors while keeping eigenvalues widely
//!    separated.  We isolate only the top `K` eigenvalues via Sturm-sequence
//!    bisection and recover each unit-norm taper in `O(N)` via pivoted
//!    tridiagonal inverse iteration with parity enforcement and Modified
//!    Gram–Schmidt re-orthogonalization.
//! 2. **Exact spectral concentration ratios `λₖ ∈ (0, 1)`:**
//!    Computed in `O(N log N)` via Parseval's identity on the zero-padded FFT
//!    autocorrelation `rₖ[τ]` of each taper:
//!    `λₖ = 2W·rₖ[0] + 2·Σ_{τ=1}^{N−1} rₖ[τ]·sin(2πWτ)/(πτ)` (matches exact sinc
//!    eigenvalues to ~`1e-14`).
//! 3. **PSD estimation (one-sided density, µV²/Hz):**
//!    Each segment is mean-detrended, multiplied by each unit-energy taper
//!    (`Σ vₖ² = 1`), FFT'd via `rustfft`, and combined across the `K`
//!    eigenspectra using either **Thomson (1982) adaptive weighting** or
//!    **eigenvalue (`λₖ`) weighting**.  Matches MNE-Python
//!    `psd_array_multitaper` and Phasic's [`super::welch`] Parseval normalization.

use std::f64::consts::PI;
use std::sync::Arc;
use rustfft::{num_complex::Complex, Fft, FftPlanner};

use super::spectrum::Psd;

/// Default time-half-bandwidth product `NW` for whole/window PSD (MNE default = 4.0 → 7 tapers).
pub const DEFAULT_NW: f64 = 4.0;
/// Default time-half-bandwidth product `NW` for short-window spectrograms (Prerau 2017 = 3.0 → 5 tapers).
pub const DEFAULT_SPECTRO_NW: f64 = 3.0;

/// How the `K` tapered eigenspectra are combined into one PSD estimate.
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
pub enum MultitaperWeighting {
    /// Thomson (1982) adaptive weighting: iteratively downweights higher-order
    /// (leakier) tapers in low-power spectral valleys while reducing to exact
    /// eigenvalue weighting on flat white noise.
    #[default]
    Adaptive,
    /// Concentration-ratio (`λₖ`) weighted average (fast; Prerau 2017 / MNE `adaptive=False`).
    Eigenvalue,
}

/// Precomputed Discrete Prolate Spheroidal Sequences (Slepian tapers) of length
/// `len` and time-half-bandwidth `nw`.  Build once and reuse across channels,
/// overlapping segments, or spectrogram columns.
#[derive(Clone)]
pub struct DpssTapers {
    pub len:    usize,
    pub nw:     f64,
    /// `K` orthonormal tapers, each of length `len` (`‖taper‖₂ = 1`).
    pub tapers: Vec<Vec<f64>>,
    /// Exact spectral concentration ratios `λₖ ∈ (0, 1)` for each taper.
    pub ratios: Vec<f64>,
}

impl DpssTapers {
    /// Compute `K` orthonormal DPSS tapers of length `n` with time-half-bandwidth
    /// product `nw` (`W = nw / n`).
    ///
    /// When `n_tapers` is `None`, defaults to `floor(2 * nw) - 1` (the standard
    /// Shannon number minus one, clamped to `>= 1`).  Returns `None` for invalid
    /// parameters (`n < 4`, `nw <= 0.5`, `nw >= n / 2`, or non-finite inputs).
    pub fn new(n: usize, nw: f64, n_tapers: Option<usize>) -> Option<Self> {
        if n < 4 || !nw.is_finite() || nw <= 0.5 || nw >= (n as f64) * 0.5 {
            return None;
        }
        let default_k = ((2.0 * nw).floor() as usize).saturating_sub(1).max(1);
        let k_count = n_tapers.unwrap_or(default_k).clamp(1, n.min(64));
        let w = nw / n as f64;

        // Grünbaum symmetric tridiagonal matrix T:
        //   d[i] = ((n - 1)/2 - i)² · cos(2πW)
        //   e[i] = (i + 1)(n - 1 - i) / 2   (for i = 0..n-1)
        let cos_2pi_w = (2.0 * PI * w).cos();
        let half = (n as f64 - 1.0) * 0.5;
        let d: Vec<f64> = (0..n).map(|i| {
            let t = half - i as f64;
            t * t * cos_2pi_w
        }).collect();
        let e: Vec<f64> = (0..n - 1)
            .map(|i| 0.5 * (i + 1) as f64 * (n - 1 - i) as f64)
            .collect();

        // Gershgorin interval bounding all eigenvalues of T.
        let mut g_lo = f64::INFINITY;
        let mut g_hi = f64::NEG_INFINITY;
        for i in 0..n {
            let rad = (if i > 0 { e[i - 1].abs() } else { 0.0 })
                + (if i + 1 < n { e[i].abs() } else { 0.0 });
            g_lo = g_lo.min(d[i] - rad);
            g_hi = g_hi.max(d[i] + rad);
        }
        let pad = (g_hi - g_lo).abs().max(1.0) * 1e-6;
        g_lo -= pad;
        g_hi += pad;

        // Extract top K eigenvalues (descending) via Sturm bisection, then each
        // eigenvector via pivoted tridiagonal inverse iteration + MGS.
        let mut tapers: Vec<Vec<f64>> = Vec::with_capacity(k_count);
        let mut upper = g_hi;
        for k in 0..k_count {
            let target_less = n - 1 - k; // number of eigenvalues strictly smaller than μₖ
            let mu = bisect_eigenvalue(&d, &e, g_lo, upper, target_less);
            let v = inverse_iteration(&d, &e, mu, k, &tapers);
            tapers.push(v);
            // Next eigenvalue μ_{k+1} < μₖ; narrow the upper bracket tightly.
            upper = mu;
        }

        // Exact spectral concentration ratios λₖ via O(N log N) FFT autocorrelation.
        let ratios = concentration_ratios(&tapers, w);

        Some(Self { len: n, nw, tapers, ratios })
    }

    /// Number of tapers `K`.
    pub fn n_tapers(&self) -> usize {
        self.tapers.len()
    }

    /// Estimate the one-sided PSD (µV²/Hz) of a single segment of length `self.len`.
    pub fn psd(&self, segment: &[f64], fs: f64, weighting: MultitaperWeighting) -> Psd {
        if fs <= 0.0 || segment.len() != self.len {
            return Psd { freqs: Vec::new(), psd: Vec::new() };
        }
        let mut planner = FftPlanner::<f64>::new();
        let fft = planner.plan_fft_forward(self.len);
        let mut work = MultitaperScratch::new(self.len, self.tapers.len());
        let psd = self.psd_segment(segment, fs, weighting, &*fft, &mut work);
        let freqs: Vec<f64> = (0..psd.len())
            .map(|k| k as f64 * fs / self.len as f64)
            .collect();
        Psd { freqs, psd }
    }

    /// Estimate the one-sided PSD bins for one segment of length `self.len`,
    /// reusing a pre-planned `Fft` and scratch buffers (zero inner allocations
    /// for multi-segment PSDs and 500-column spectrograms).
    pub fn psd_segment(
        &self,
        segment:   &[f64],
        fs:        f64,
        weighting: MultitaperWeighting,
        fft:       &dyn Fft<f64>,
        scratch:   &mut MultitaperScratch,
    ) -> Vec<f64> {
        let n = self.len;
        let n_bins = n / 2 + 1;
        let k_count = self.tapers.len();
        if fs <= 0.0 || segment.len() != n || k_count == 0 {
            return Vec::new();
        }

        // Mean-detrend segment and compute sample variance σ² (for adaptive weighting).
        let mean = segment.iter().sum::<f64>() / n as f64;
        let mut var = 0.0;
        for (dst, &x) in scratch.centered.iter_mut().zip(segment) {
            let xc = x - mean;
            *dst = xc;
            var += xc * xc;
        }
        var /= n as f64;

        // Compute raw eigenspectra |Jₖ(f)|² for each taper k = 0..K.
        for (k, taper) in self.tapers.iter().enumerate() {
            for (slot, (&xc, &w)) in scratch.fft_buf.iter_mut().zip(scratch.centered.iter().zip(taper)) {
                *slot = Complex { re: xc * w, im: 0.0 };
            }
            fft.process_with_scratch(&mut scratch.fft_buf, &mut scratch.fft_work);
            let row = &mut scratch.eig_pow[k * n_bins..(k + 1) * n_bins];
            for (bin, slot) in row.iter_mut().enumerate() {
                *slot = scratch.fft_buf[bin].norm_sqr();
            }
        }

        let inv_fs = 1.0 / fs;
        let mut out = vec![0.0f64; n_bins];

        match weighting {
            MultitaperWeighting::Eigenvalue => {
                let weight_sum: f64 = self.ratios.iter().sum::<f64>().max(1e-30);
                for (bin, slot) in out.iter_mut().enumerate() {
                    let mut acc = 0.0;
                    for (k, &lam) in self.ratios.iter().enumerate() {
                        acc += lam * scratch.eig_pow[k * n_bins + bin];
                    }
                    let one_sided = if bin == 0 || (n % 2 == 0 && bin == n / 2) { 1.0 } else { 2.0 };
                    *slot = (acc / weight_sum) * inv_fs * one_sided;
                }
            }
            MultitaperWeighting::Adaptive => {
                // Thomson (1982) Eq. 5.3–5.4 adaptive weighting per frequency bin.
                // Guard flat/zero-variance signals cleanly.
                if var <= 1e-300 || k_count == 1 {
                    let lam0 = self.ratios[0].max(1e-30);
                    for (bin, slot) in out.iter_mut().enumerate() {
                        let one_sided = if bin == 0 || (n % 2 == 0 && bin == n / 2) { 1.0 } else { 2.0 };
                        *slot = (scratch.eig_pow[bin] * lam0 / lam0) * inv_fs * one_sided;
                    }
                    return out;
                }
                let sqrt_lam: Vec<f64> = self.ratios.iter().map(|&l| l.max(0.0).sqrt()).collect();
                let one_minus_lam_var: Vec<f64> = self.ratios.iter()
                    .map(|&l| (1.0 - l).max(0.0) * var)
                    .collect();

                for (bin, slot) in out.iter_mut().enumerate() {
                    // Initial estimate: mean of the first two (most concentrated) eigenspectra.
                    let mut s = 0.5 * (scratch.eig_pow[bin] + scratch.eig_pow[n_bins + bin]);
                    for _ in 0..20 {
                        let mut num = 0.0;
                        let mut den = 0.0;
                        for k in 0..k_count {
                            let lam = self.ratios[k];
                            let d_den = lam * s + one_minus_lam_var[k];
                            if d_den <= 1e-300 { continue; }
                            let dk = (sqrt_lam[k] * s) / d_den;
                            let dk2 = dk * dk;
                            num += dk2 * scratch.eig_pow[k * n_bins + bin];
                            den += dk2;
                        }
                        if den <= 1e-300 { break; }
                        let s_next = num / den;
                        let rel = (s_next - s).abs() / s_next.abs().max(1e-30);
                        s = s_next;
                        if rel < 1e-6 { break; }
                    }
                    let one_sided = if bin == 0 || (n % 2 == 0 && bin == n / 2) { 1.0 } else { 2.0 };
                    *slot = s * inv_fs * one_sided;
                }
            }
        }
        out
    }

    /// Frequency bin centres (Hz) for sample rate `fs`.
    pub fn freqs(&self, fs: f64) -> Vec<f64> {
        let n_bins = self.len / 2 + 1;
        (0..n_bins).map(|k| k as f64 * fs / self.len as f64).collect()
    }

    /// Segmented (Welch-style) multitaper PSD using these precomputed tapers of
    /// length `self.len`, overlapping by `noverlap`.  Ideal for parallel
    /// multi-channel calls where the DPSS tapers are computed once and shared
    /// across channels.
    pub fn psd_segmented(
        &self,
        signal:    &[f64],
        fs:        f64,
        noverlap:  usize,
        weighting: MultitaperWeighting,
    ) -> Psd {
        let n = self.len;
        if fs <= 0.0 || n < 8 || signal.len() < n {
            return Psd { freqs: Vec::new(), psd: Vec::new() };
        }
        let mut planner = FftPlanner::<f64>::new();
        let fft: Arc<dyn Fft<f64>> = planner.plan_fft_forward(n);
        let mut scratch = MultitaperScratch::new(n, self.tapers.len());
        let step = n.saturating_sub(noverlap).max(1);
        let n_bins = n / 2 + 1;
        let mut acc = vec![0.0f64; n_bins];
        let mut n_seg = 0usize;
        let mut start = 0usize;
        while start + n <= signal.len() {
            let seg_psd = self.psd_segment(&signal[start..start + n], fs, weighting, &*fft, &mut scratch);
            for (a, &p) in acc.iter_mut().zip(&seg_psd) { *a += p; }
            n_seg += 1;
            start += step;
        }
        let inv = 1.0 / n_seg.max(1) as f64;
        for v in &mut acc { *v *= inv; }
        Psd { freqs: self.freqs(fs), psd: acc }
    }
}

/// Reusable working memory for [`DpssTapers::psd_segment`] so spectrogram and
/// segmented multitaper loops perform zero heap allocations per segment.
pub struct MultitaperScratch {
    centered: Vec<f64>,
    fft_buf:  Vec<Complex<f64>>,
    fft_work: Vec<Complex<f64>>,
    eig_pow:  Vec<f64>,
}

impl MultitaperScratch {
    pub fn new(n: usize, n_tapers: usize) -> Self {
        let mut planner = FftPlanner::<f64>::new();
        let fft = planner.plan_fft_forward(n);
        let work_len = fft.get_inplace_scratch_len();
        Self {
            centered: vec![0.0; n],
            fft_buf:  vec![Complex { re: 0.0, im: 0.0 }; n],
            fft_work: vec![Complex { re: 0.0, im: 0.0 }; work_len],
            eig_pow:  vec![0.0; n_tapers * (n / 2 + 1)],
        }
    }
}

/// Single-window Multitaper PSD of `signal` (µV) at `fs` Hz.  Uses all samples
/// as one multitaper window with time-half-bandwidth `nw` (clamped if `signal`
/// is very short).  Returns an empty [`Psd`] on degenerate inputs.
pub fn multitaper(
    signal:    &[f64],
    fs:        f64,
    nw:        f64,
    weighting: MultitaperWeighting,
) -> Psd {
    let n = signal.len();
    if fs <= 0.0 || n < 8 {
        return Psd { freqs: Vec::new(), psd: Vec::new() };
    }
    let nw_eff = nw.min((n as f64) * 0.45);
    let Some(tapers) = DpssTapers::new(n, nw_eff, None) else {
        return Psd { freqs: Vec::new(), psd: Vec::new() };
    };
    tapers.psd(signal, fs, weighting)
}

/// Segmented (Welch-style) Multitaper PSD: splits `signal` into overlapping
/// segments of length `nperseg` (hop = `nperseg - noverlap`), computes the
/// multitaper PSD on each segment using precomputed DPSS tapers, and averages.
///
/// Shares the exact frequency grid of [`super::welch`] while providing
/// substantially lower variance and superior spectral leakage suppression.
pub fn multitaper_segmented(
    signal:    &[f64],
    fs:        f64,
    nperseg:   usize,
    noverlap:  usize,
    nw:        f64,
    weighting: MultitaperWeighting,
) -> Psd {
    if fs <= 0.0 || nperseg < 8 || signal.len() < nperseg {
        return Psd { freqs: Vec::new(), psd: Vec::new() };
    }
    let nw_eff = nw.min((nperseg as f64) * 0.45);
    let Some(tapers) = DpssTapers::new(nperseg, nw_eff, None) else {
        return Psd { freqs: Vec::new(), psd: Vec::new() };
    };
    let mut planner = FftPlanner::<f64>::new();
    let fft: Arc<dyn Fft<f64>> = planner.plan_fft_forward(nperseg);
    let mut scratch = MultitaperScratch::new(nperseg, tapers.n_tapers());
    let step = nperseg.saturating_sub(noverlap).max(1);
    let n_bins = nperseg / 2 + 1;
    let mut acc = vec![0.0f64; n_bins];
    let mut n_seg = 0usize;
    let mut start = 0usize;
    while start + nperseg <= signal.len() {
        let seg_psd = tapers.psd_segment(&signal[start..start + nperseg], fs, weighting, &*fft, &mut scratch);
        for (a, &p) in acc.iter_mut().zip(&seg_psd) { *a += p; }
        n_seg += 1;
        start += step;
    }
    let inv = 1.0 / n_seg.max(1) as f64;
    for v in &mut acc { *v *= inv; }
    Psd { freqs: tapers.freqs(fs), psd: acc }
}

// ── Tridiagonal Sturm bisection & pivoted inverse iteration ──────────────────

/// Number of eigenvalues of the symmetric tridiagonal matrix `(d, e)` that are
/// strictly smaller than `x`, via the exact 3-term Sturm recursion.
fn sturm_count_less(d: &[f64], e: &[f64], x: f64) -> usize {
    let n = d.len();
    let mut count = 0usize;
    let mut q = d[0] - x;
    if q < 0.0 { count += 1; }
    for i in 1..n {
        let denom = if q == 0.0 { -1e-300 } else { q };
        q = (d[i] - x) - (e[i - 1] * e[i - 1]) / denom;
        if q < 0.0 { count += 1; }
    }
    count
}

/// Bisect the symmetric tridiagonal eigenvalue whose index in ascending order is
/// `target_less` (so `target_less` eigenvalues are strictly smaller than it).
fn bisect_eigenvalue(d: &[f64], e: &[f64], mut lo: f64, mut hi: f64, target_less: usize) -> f64 {
    for _ in 0..90 {
        let mid = 0.5 * (lo + hi);
        let tol = 1e-13 * (lo.abs() + hi.abs()).max(1.0);
        if hi - lo <= tol { return mid; }
        if sturm_count_less(d, e, mid) <= target_less {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    0.5 * (lo + hi)
}

/// Factor `(T - mu·I)` using Gaussian elimination with partial pivoting for a
/// symmetric tridiagonal matrix.  Partial pivoting introduces at most one extra
/// superdiagonal (`sup2`), keeping factorization and solves strictly `O(N)`.
struct TridiagLu {
    diag:    Vec<f64>,
    sup1:    Vec<f64>,
    sup2:    Vec<f64>,
    mult:    Vec<f64>,
    swapped: Vec<bool>,
}

impl TridiagLu {
    fn factor(d: &[f64], e: &[f64], mu: f64) -> Self {
        let n = d.len();
        let mut diag: Vec<f64> = d.iter().map(|&di| di - mu).collect();
        let mut sup1: Vec<f64> = e.to_vec();
        sup1.push(0.0);
        let mut sup2 = vec![0.0; n];
        let mut mult = vec![0.0; n];
        let mut swapped = vec![false; n];

        let scale = d.iter().map(|x| x.abs()).fold(1.0f64, f64::max)
            + e.iter().map(|x| x.abs()).fold(0.0f64, f64::max);
        let tiny = 1e-15 * scale;

        for i in 0..n - 1 {
            let sub = e[i]; // entry at row (i+1), col i
            if sub.abs() > diag[i].abs() {
                // Swap rows i and i+1.
                swapped[i] = true;
                let a = sub;
                let b = diag[i + 1];
                let c = sup1[i + 1];

                let old_diag = diag[i];
                let old_sup1 = sup1[i];

                diag[i] = a;
                sup1[i] = b;
                sup2[i] = c;

                let factor = old_diag / a;
                mult[i] = factor;
                diag[i + 1] = old_sup1 - factor * b;
                sup1[i + 1] = -factor * c;
            } else {
                let piv = if diag[i].abs() < tiny {
                    if diag[i] >= 0.0 { tiny } else { -tiny }
                } else {
                    diag[i]
                };
                diag[i] = piv;
                let factor = sub / piv;
                mult[i] = factor;
                diag[i + 1] -= factor * sup1[i];
                // sup1[i+1] unchanged because row i has 0 at col i+2 when unswapped.
            }
        }
        if diag[n - 1].abs() < tiny {
            diag[n - 1] = if diag[n - 1] >= 0.0 { tiny } else { -tiny };
        }
        Self { diag, sup1, sup2, mult, swapped }
    }

    fn solve(&self, rhs: &[f64]) -> Vec<f64> {
        let n = self.diag.len();
        let mut y = rhs.to_vec();
        for i in 0..n - 1 {
            if self.swapped[i] {
                y.swap(i, i + 1);
            }
            y[i + 1] -= self.mult[i] * y[i];
        }
        // Back substitution with up to 2 superdiagonals.
        y[n - 1] /= self.diag[n - 1];
        if n >= 2 {
            y[n - 2] = (y[n - 2] - self.sup1[n - 2] * y[n - 1]) / self.diag[n - 2];
        }
        for i in (0..n.saturating_sub(2)).rev() {
            y[i] = (y[i] - self.sup1[i] * y[i + 1] - self.sup2[i] * y[i + 2]) / self.diag[i];
        }
        y
    }
}

/// Recover the `k`-th unit-norm DPSS taper via pivoted tridiagonal inverse
/// iteration with centrosymmetric parity enforcement, Modified Gram–Schmidt
/// re-orthogonalization, and Slepian/SciPy sign normalization.
fn inverse_iteration(
    d:    &[f64],
    e:    &[f64],
    mu:   f64,
    k:    usize,
    prev: &[Vec<f64>],
) -> Vec<f64> {
    let n = d.len();
    let even = k % 2 == 0;
    let lu = TridiagLu::factor(d, e, mu);

    // Deterministic initial guess with the exact symmetry of taper k.
    let mut v: Vec<f64> = (0..n).map(|i| {
        let t = (i as f64 + 0.5) / n as f64;
        if even { ((k as f64 + 1.0) * PI * t).sin() }
        else    { ((k as f64 + 1.0) * PI * t).cos() }
    }).collect();
    enforce_parity(&mut v, even);
    orthogonalize_and_normalize(&mut v, prev);

    for _ in 0..6 {
        let mut next = lu.solve(&v);
        enforce_parity(&mut next, even);
        orthogonalize_and_normalize(&mut next, prev);
        // Check eigenvector convergence (up to sign flip).
        let dot: f64 = v.iter().zip(&next).map(|(&a, &b)| a * b).sum();
        v = next;
        if 1.0 - dot.abs() < 1e-14 { break; }
    }

    // Standard Slepian / SciPy / MATLAB sign convention:
    //   even k: sum(v) >= 0 (positive DC lobe)
    //   odd  k: sum((n - 1 - 2i) * v[i]) >= 0 (positive first half)
    let flip = if even {
        v.iter().sum::<f64>() < 0.0
    } else {
        let s: f64 = v.iter().enumerate()
            .map(|(i, &vi)| (n as f64 - 1.0 - 2.0 * i as f64) * vi)
            .sum();
        s < 0.0
    };
    if flip {
        for x in &mut v { *x = -*x; }
    }
    v
}

/// Project onto the exact even (`v[i] = v[n-1-i]`) or odd (`v[i] = -v[n-1-i]`)
/// subspace of the centrosymmetric Grünbaum operator.
fn enforce_parity(v: &mut [f64], even: bool) {
    let n = v.len();
    for i in 0..n / 2 {
        let j = n - 1 - i;
        if even {
            let m = 0.5 * (v[i] + v[j]);
            v[i] = m;
            v[j] = m;
        } else {
            let m = 0.5 * (v[i] - v[j]);
            v[i] = m;
            v[j] = -m;
        }
    }
    if !even && n % 2 == 1 {
        v[n / 2] = 0.0;
    }
}

/// Two-pass Modified Gram–Schmidt against `prev` followed by L2 normalization.
fn orthogonalize_and_normalize(v: &mut [f64], prev: &[Vec<f64>]) {
    for _ in 0..2 {
        for p in prev {
            let dot: f64 = v.iter().zip(p).map(|(&a, &b)| a * b).sum();
            for (vi, &pi) in v.iter_mut().zip(p) { *vi -= dot * pi; }
        }
    }
    let norm = v.iter().map(|x| x * x).sum::<f64>().sqrt();
    if norm > 1e-30 {
        let inv = 1.0 / norm;
        for x in v.iter_mut() { *x *= inv; }
    }
}

/// Exact spectral concentration ratios `λₖ = ∫_{-W}^{W} |Vₖ(f)|² df` via
/// zero-padded FFT autocorrelation `rₖ[τ]`:
///   `λₖ = 2W·rₖ[0] + 2·Σ_{τ=1}^{N−1} rₖ[τ]·sin(2πWτ)/(πτ)`.
fn concentration_ratios(tapers: &[Vec<f64>], w: f64) -> Vec<f64> {
    let Some(first) = tapers.first() else { return Vec::new(); };
    let n = first.len();
    let m = (2 * n).next_power_of_two();
    let mut planner = FftPlanner::<f64>::new();
    let fft_fwd = planner.plan_fft_forward(m);
    let fft_inv = planner.plan_fft_inverse(m);
    let inv_m = 1.0 / m as f64;

    let sinc_lags: Vec<f64> = (1..n)
        .map(|tau| (2.0 * PI * w * tau as f64).sin() / (PI * tau as f64))
        .collect();

    let mut buf = vec![Complex { re: 0.0, im: 0.0 }; m];
    tapers.iter().map(|taper| {
        buf.fill(Complex { re: 0.0, im: 0.0 });
        for (dst, &v) in buf.iter_mut().zip(taper) { dst.re = v; }
        fft_fwd.process(&mut buf);
        for c in &mut buf { *c = Complex { re: c.norm_sqr(), im: 0.0 }; }
        fft_inv.process(&mut buf);
        let r0 = buf[0].re * inv_m;
        let sum: f64 = sinc_lags.iter().enumerate()
            .map(|(idx, &s)| (buf[idx + 1].re * inv_m) * s)
            .sum();
        (2.0 * w * r0 + 2.0 * sum).clamp(0.0, 1.0)
    }).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Tapers are strictly orthonormal (`V·Vᵀ = I`) to near machine precision,
    /// have exact alternating even/odd symmetry, and decreasing concentration ratios.
    #[test]
    fn dpss_tapers_are_orthonormal_and_symmetric() {
        let d = DpssTapers::new(256, 4.0, None).expect("valid DPSS");
        assert_eq!(d.n_tapers(), 7);
        for i in 0..d.n_tapers() {
            for j in 0..d.n_tapers() {
                let dot: f64 = d.tapers[i].iter().zip(&d.tapers[j]).map(|(&a, &b)| a * b).sum();
                let want = if i == j { 1.0 } else { 0.0 };
                assert!((dot - want).abs() < 1e-12, "⟨v{i}, v{j}⟩ = {dot} (want {want})");
            }
            // Exact parity check.
            let even = i % 2 == 0;
            for t in 0..d.len / 2 {
                let a = d.tapers[i][t];
                let b = d.tapers[i][d.len - 1 - t];
                let diff = if even { (a - b).abs() } else { (a + b).abs() };
                assert!(diff < 1e-13, "parity broken on taper {i} at {t}: {a} vs {b}");
            }
        }
        // Concentration ratios strictly decrease and stay in (0, 1).
        for k in 1..d.ratios.len() {
            assert!(d.ratios[k - 1] > d.ratios[k], "ratios not decreasing: {:?}", d.ratios);
        }
        assert!(d.ratios[0] > 0.999999);
    }

    /// Frozen external oracle generated with NumPy (`eigh` on Grünbaum + direct
    /// sinc Toeplitz matrix) at `N = 128, NW = 4.0, K = 7`.
    #[test]
    fn dpss_matches_python_numpy_golden_oracle() {
        let d = DpssTapers::new(128, 4.0, Some(7)).unwrap();
        let expected_ratios = [
            0.9999999997, 0.9999999731, 0.9999988169, 0.9999680891,
            0.9994167543, 0.9925560207, 0.9368556668,
        ];
        for (k, (&got, &want)) in d.ratios.iter().zip(&expected_ratios).enumerate() {
            assert!((got - want).abs() < 1e-9, "ratio[{k}]: got {got:.10}, want {want:.10}");
        }
        let expected_t0 = [1.30723e-05, 2.78099e-05, 5.05037e-05, 8.37431e-05];
        let expected_t1 = [0.0001131707, 0.0002193615, 0.0003723964, 0.0005840351];
        for (i, &want) in expected_t0.iter().enumerate() {
            assert!((d.tapers[0][i] - want).abs() < 1e-9, "t0[{i}]: {} vs {want}", d.tapers[0][i]);
        }
        for (i, &want) in expected_t1.iter().enumerate() {
            assert!((d.tapers[1][i] - want).abs() < 1e-9, "t1[{i}]: {} vs {want}", d.tapers[1][i]);
        }
    }

    /// Frozen external oracle for BOTH Thomson Adaptive and Eigenvalue-weighted
    /// Multitaper PSDs on a multi-tone signal (10 Hz + off-grid 23.5 Hz + 50 Hz + DC),
    /// independently computed in NumPy.
    #[test]
    fn multitaper_psd_matches_python_numpy_thomson_oracle() {
        let n = 256;
        let fs = 256.0;
        let x: Vec<f64> = (0..n).map(|i| {
            let t = i as f64 / fs;
            5.0 * (2.0 * PI * 10.0 * t).sin()
                + 2.0 * (2.0 * PI * 23.5 * t).cos()
                + 0.5 * (2.0 * PI * 50.0 * t).sin()
                + 7.0
        }).collect();

        let adapt = multitaper(&x, fs, 4.0, MultitaperWeighting::Adaptive);
        let eig   = multitaper(&x, fs, 4.0, MultitaperWeighting::Eigenvalue);

        let want_adapt: &[(usize, f64)] = &[
            (0, 1.1869e-05), (10, 1.7293849171), (23, 0.2638789972),
            (24, 0.2632816478), (50, 0.0184388473), (80, 0.0), (128, 0.0),
        ];
        let want_eig: &[(usize, f64)] = &[
            (0, 0.0003648556), (10, 1.7419778393), (23, 0.2666248871),
            (24, 0.2660367816), (50, 0.0181698555), (80, 2.48933e-05), (128, 8.1658e-06),
        ];

        for &(bin, want) in want_adapt {
            let got = adapt.psd[bin];
            assert!((got - want).abs() < 1e-6, "adapt bin {bin}: got {got:.10}, want {want:.10}");
        }
        for &(bin, want) in want_eig {
            let got = eig.psd[bin];
            assert!((got - want).abs() < 1e-6, "eig bin {bin}: got {got:.10}, want {want:.10}");
        }
        // Adaptive weighting suppresses empty-valley leakage (bin 80) far below fixed weighting.
        assert!(adapt.psd[80] < 1e-3 * eig.psd[80]);
    }

    /// Parseval's theorem: integrating the one-sided multitaper PSD over `[0, fs/2]`
    /// recovers the exact mean square (`A²/2`) for BOTH Adaptive and Eigenvalue weighting.
    #[test]
    fn multitaper_obeys_parseval() {
        let fs = 256.0;
        let n = 1024;
        let f0 = 16.0;
        let amp = 4.0;
        let sig: Vec<f64> = (0..n)
            .map(|i| amp * (2.0 * PI * f0 * i as f64 / fs).sin() + 12.5) // + DC offset
            .collect();
        let expected = amp * amp * 0.5; // AC mean square = 8.0

        for weighting in [MultitaperWeighting::Adaptive, MultitaperWeighting::Eigenvalue] {
            let p = multitaper(&sig, fs, DEFAULT_NW, weighting);
            let total = p.band_power(0.0, fs * 0.5);
            assert!(
                (total - expected).abs() / expected < 0.02,
                "{weighting:?} Parseval mismatch: got {total}, expected {expected}"
            );
            // Peak lands cleanly at 16 Hz.
            let (kmax, _) = p.psd.iter().enumerate()
                .max_by(|a, b| a.1.partial_cmp(b.1).unwrap())
                .unwrap();
            assert!((p.freqs[kmax] - f0).abs() < 0.5, "peak at {} Hz", p.freqs[kmax]);
        }
    }

    /// Multitaper suppresses out-of-band spectral leakage far better than a bare
    /// single-window periodogram: a strong 10 Hz alpha tone leaks almost nothing
    /// into the 20–40 Hz band.
    #[test]
    fn multitaper_suppresses_spectral_leakage() {
        let fs = 256.0;
        let n = 1024;
        // Off-grid frequency (10.37 Hz) specifically stresses spectral leakage!
        let sig: Vec<f64> = (0..n)
            .map(|i| 10.0 * (2.0 * PI * 10.37 * i as f64 / fs).sin())
            .collect();
        let p = multitaper(&sig, fs, 4.0, MultitaperWeighting::Adaptive);
        let in_band = p.band_power(8.0, 13.0);
        let out_band = p.band_power(20.0, 40.0);
        assert!(in_band > 1e5 * out_band, "insufficient leakage suppression: {in_band} vs {out_band}");
    }

    /// Segmented multitaper matches Parseval on a long multi-segment signal and
    /// produces the exact same frequency grid as `welch`.
    #[test]
    fn segmented_multitaper_matches_welch_grid_and_parseval() {
        let fs = 256.0;
        let n = 4096;
        let amp = 3.0;
        let sig: Vec<f64> = (0..n).map(|i| amp * (2.0 * PI * 20.0 * i as f64 / fs).sin()).collect();

        let mt = multitaper_segmented(&sig, fs, 512, 256, DEFAULT_NW, MultitaperWeighting::Adaptive);
        let w = crate::dsp::welch(&sig, fs, 512, 256);
        assert_eq!(mt.freqs, w.freqs, "frequency grid must match welch");

        let total = mt.band_power(0.0, fs * 0.5);
        let expected = amp * amp * 0.5;
        assert!((total - expected).abs() / expected < 0.03, "got {total}, want {expected}");
    }

    /// Invalid parameters return `None` / empty `Psd` safely (no panic or NaN).
    #[test]
    fn degenerate_inputs_handled_safely() {
        assert!(DpssTapers::new(3, 1.0, None).is_none());
        assert!(DpssTapers::new(64, 0.4, None).is_none());
        assert!(DpssTapers::new(64, 32.0, None).is_none());
        assert!(DpssTapers::new(64, f64::NAN, None).is_none());
        assert!(multitaper(&[], 256.0, 4.0, MultitaperWeighting::Adaptive).psd.is_empty());
        assert!(multitaper(&[1.0; 32], 0.0, 4.0, MultitaperWeighting::Adaptive).psd.is_empty());
        // Flat (zero-variance) signal produces finite zeros.
        let flat = multitaper(&[5.0; 128], 256.0, 4.0, MultitaperWeighting::Adaptive);
        assert!(flat.psd.iter().all(|&v| v.is_finite() && v >= 0.0));
    }

    /// High-sample-rate (2048 Hz, 2 s / 4 s) DPSS tapers stay strictly orthonormal
    /// and obey Parseval on a 10 Hz tone.
    #[test]
    fn dpss_and_multitaper_stable_at_high_sample_rate() {
        for n in [4096usize, 8192] {
            let d = DpssTapers::new(n, DEFAULT_NW, None).expect("high-fs DPSS");
            assert_eq!(d.n_tapers(), 7);
            for i in 0..d.n_tapers() {
                let norm2: f64 = d.tapers[i].iter().map(|&x| x * x).sum();
                assert!((norm2 - 1.0).abs() < 1e-11, "n={n} taper {i} norm2={norm2}");
                if i > 0 {
                    assert!(d.ratios[i - 1] >= d.ratios[i], "n={n} ratios {:?}", d.ratios);
                }
            }
            let fs = 2048.0;
            let amp = 3.0;
            let sig: Vec<f64> = (0..n).map(|i| amp * (2.0 * PI * 10.0 * i as f64 / fs).sin()).collect();
            let p = d.psd(&sig, fs, MultitaperWeighting::Adaptive);
            let total = p.band_power(0.0, fs * 0.5);
            let expected = amp * amp * 0.5;
            assert!(
                (total - expected).abs() / expected < 0.03,
                "n={n} Parseval {total} vs {expected}"
            );
        }
    }
}
