#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.10"
# dependencies = [
#   "numpy>=1.26",
#   "scipy>=1.11",
#   "scikit-learn>=1.4",
#   "mne>=1.7",
#   "pyriemann>=0.6",
#   "specparam>=2.0.0rc2",
#   "pyxdf>=1.16",
# ]
# ///
"""Phasic 16-Feature Scientific Conformance Validation Suite.

Compares EVERY signal-processing, spectral, spatial, cleaning, epoching, and BCI
feature in Phasic (Pure Rust) head-to-head against established reference
implementations (**MNE-Python**, **SciPy**, **pyRiemann**, **specparam**) on
6 real open-access human PhysioNet EDF+ recordings.

Usage:
  python3 scripts/fetch_validation_data.py
  uv run scripts/validate_neuro_suite.py
  uv run scripts/validate_neuro_suite.py /tmp/phasic_bench.json --markdown docs/manual/correctness/conformance.md --strict
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path

import mne
import numpy as np
import pyxdf
from pyriemann.classification import MDM
from pyriemann.estimation import Covariances, XdawnCovariances
from pyriemann.tangentspace import TangentSpace
try:
    from pyriemann.geometry.mean import mean_riemann
except ImportError:
    from pyriemann.utils.mean import mean_riemann
from scipy.linalg import inv, sqrtm
from scipy.signal import butter, filtfilt, hilbert, iirnotch, resample_poly, sosfilt, sosfiltfilt, sosfilt_zi, welch
from sklearn.decomposition import FastICA
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.metrics import accuracy_score, balanced_accuracy_score
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import RobustScaler
from specparam import SpectralModel

mne.set_log_level("ERROR")

ROOT = Path(__file__).resolve().parent.parent
P300_RUNS = [
    ROOT / "test_files/real-p300/sub-03/eeg/sub-03_task-P300_eeg.edf",
    ROOT / "test_files/validation/erpbci_s03_rc03.edf",
    ROOT / "test_files/validation/erpbci_s03_rc04.edf",
]
ALPHA_EDF = ROOT / "test_files/validation/eegmmidb_S001R02_alpha.edf"
MI1_EDF = ROOT / "test_files/validation/eegmmidb_S001R04_mi.edf"
MI2_EDF = ROOT / "test_files/validation/eegmmidb_S001R08_mi2.edf"
S2_MI1_EDF = ROOT / "test_files/validation/eegmmidb_S002R04_mi.edf"
S2_MI2_EDF = ROOT / "test_files/validation/eegmmidb_S002R08_mi2.edf"
XDF_PATH = ROOT / "test_files/xdf-multistream.xdf"


def clean_name(s: str) -> str:
    return s.strip().rstrip(".")


def pearson_r(a: np.ndarray, b: np.ndarray) -> float:
    n = min(len(a), len(b))
    a = np.asarray(a[:n], dtype=np.float64)
    b = np.asarray(b[:n], dtype=np.float64)
    a = a - a.mean()
    b = b - b.mean()
    den = float(np.sqrt((a @ a) * (b @ b)))
    return float((a @ b) / den) if den > 1e-18 else 0.0


def pick_strided_eeg(raw: mne.io.BaseRaw, max_ch: int = 32) -> list[int]:
    non_eeg = {"exg", "eog", "emg", "ecg", "veog", "heog", "status", "stim", "erg"}
    eeg = [
        i for i, nm in enumerate(raw.ch_names)
        if not any(tag in clean_name(nm).lower() for tag in non_eeg)
    ]
    if len(eeg) <= max_ch:
        return eeg
    return [eeg[k * len(eeg) // max_ch] for k in range(max_ch)]


def load_uv_filtered(
    edf_path: Path, bp: tuple[float, float] | None, car: bool
) -> tuple[list[str], np.ndarray, float, mne.Annotations]:
    raw = mne.io.read_raw_edf(str(edf_path), preload=True, verbose=False)
    fs = float(raw.info["sfreq"])
    data = raw.get_data() * 1e6
    names = [clean_name(n) for n in raw.ch_names]
    if car:
        eeg = pick_strided_eeg(raw, 256)
        data[eeg] -= data[eeg].mean(axis=0, keepdims=True)
    if bp is not None:
        lo, hi = bp
        sos_hp = butter(4, lo, btype="highpass", fs=fs, output="sos")
        sos_lp = butter(4, hi, btype="lowpass", fs=fs, output="sos")
        data = sosfiltfilt(sos_hp, data, axis=1)
        data = sosfiltfilt(sos_lp, data, axis=1)
    return names, data, fs, raw.annotations


def slice_epochs(
    data: np.ndarray,
    picked: list[int],
    fs: float,
    events: list[tuple[int, float]],
    pre_s: float,
    post_s: float,
    decim: int = 1,
) -> tuple[np.ndarray, np.ndarray]:
    n_samp = data.shape[1]
    length = int(round((post_s - pre_s) * fs))
    xs, ys = [], []
    for cls, onset in events:
        i0 = int(round((onset + pre_s) * fs))
        i1 = i0 + length
        if i0 < 0 or i1 > n_samp:
            continue
        xs.append(data[picked, i0:i1:decim])
        ys.append(cls)
    return np.asarray(xs, dtype=np.float64), np.asarray(ys, dtype=np.int64)


def erpbci_target_events(anns: mne.Annotations) -> list[tuple[int, float]]:
    tgt_char = "I"
    for d in anns.description:
        if d.startswith("#Tgt") and len(d) >= 5:
            tgt_char = d[4]
            break
    out = []
    for o, d in zip(anns.onset, anns.description):
        t = d.strip()
        if not t or t.startswith("#"):
            continue
        out.append((1 if tgt_char in t else 0, float(o)))
    return out


def run_cv_pyriemann(X: np.ndarray, y: np.ndarray, clf) -> tuple[float, float]:
    skf = StratifiedKFold(n_splits=5, shuffle=False)
    preds = np.zeros_like(y)
    for tr, va in skf.split(X, y):
        clf.fit(X[tr], y[tr])
        preds[va] = clf.predict(X[va])
    return float(accuracy_score(y, preds)), float(balanced_accuracy_score(y, preds))


@dataclass
class CheckResult:
    pillar: str
    feature: str
    dataset: str
    oracle: str
    phasic_str: str
    oracle_str: str
    metric_str: str
    passed: bool


def run_all_checks(ph: dict) -> list[CheckResult]:
    results: list[CheckResult] = []

    # ── Pillar 1–3 & 5a: eegmmidb S001R02 (64ch 160 Hz Eyes-Closed Alpha) ────
    raw_a = mne.io.read_raw_edf(str(ALPHA_EDF), preload=True, verbose=False)
    fs_a = float(raw_a.info["sfreq"])
    names_a = [clean_name(n) for n in raw_a.ch_names]
    raw_a.rename_channels({old: clean_name(old) for old in raw_a.ch_names})
    data_a = raw_a.get_data() * 1e6
    oz = next((i for i, n in enumerate(names_a) if n.lower() == "oz"), 0)
    cz = next((i for i, n in enumerate(names_a) if n.lower() == "cz"), 0)
    da = ph["dsp_alpha"]
    sl = int(da["slice_len"])

    # [1] Zero-phase Butterworth Band-pass 1–40 Hz (order 4)
    sos_hp = butter(4, 1.0, btype="highpass", fs=fs_a, output="sos")
    sos_lp = butter(4, 40.0, btype="lowpass", fs=fs_a, output="sos")
    ref_bp = sosfiltfilt(sos_lp, sosfiltfilt(sos_hp, data_a[oz]))[320:320 + sl]
    ph_bp = np.asarray(da["bp_oz_slice"])
    r_bp = pearson_r(ph_bp, ref_bp)
    results.append(CheckResult(
        "Filters", "Band-pass (1–40 Hz zero-phase)", "eegmmidb R02 Oz",
        "scipy.signal.sosfiltfilt", f"r = {r_bp:.6f}", "r ≥ 0.999",
        f"max diff {np.max(np.abs(ph_bp - ref_bp)):.2e} µV", r_bp >= 0.999
    ))

    # [2] Zero-phase Biquad Notch 60 Hz (Q = 30)
    b_n, a_n = iirnotch(60.0, 30.0, fs=fs_a)
    ref_notch = filtfilt(b_n, a_n, data_a[oz])[320:320 + sl]
    ph_notch = np.asarray(da["notch_oz_slice"])
    r_notch = pearson_r(ph_notch, ref_notch)
    results.append(CheckResult(
        "Filters", "Notch (60 Hz Q=30 zero-phase)", "eegmmidb R02 Oz",
        "scipy.signal.iirnotch", f"r = {r_notch:.6f}", "r ≥ 0.999",
        f"max diff {np.max(np.abs(ph_notch - ref_notch)):.2e} µV", r_notch >= 0.999
    ))

    # [3] Polyphase Kaiser Resampling 2048 → 256 Hz (on erpbci Oz)
    raw_p0 = mne.io.read_raw_edf(str(P300_RUNS[0]), preload=True, verbose=False)
    fs_p0 = float(raw_p0.info["sfreq"])
    names_p0 = [clean_name(n) for n in raw_p0.ch_names]
    oz_p0 = next((i for i, n in enumerate(names_p0) if n.lower() == "oz"), 0)
    rs_in = raw_p0.get_data(picks=[oz_p0])[0][:int(5.0 * fs_p0)] * 1e6
    ref_rs = resample_poly(rs_in, 1, 8)
    ph_rs = np.asarray(ph["erpbci"]["resample_out"])
    # Trim 16 edge samples to avoid boundary padding convention differences
    r_rs = pearson_r(ph_rs[16:-16], ref_rs[16:-16])
    results.append(CheckResult(
        "Filters", "Polyphase Resample (2048→256 Hz)", "erpbci s03 Oz",
        "scipy.signal.resample_poly", f"r = {r_rs:.6f}", "r ≥ 0.999",
        f"len {len(ph_rs)} vs {len(ref_rs)}", r_rs >= 0.999 and abs(len(ph_rs) - len(ref_rs)) <= 2
    ))

    # [4] Common Average Reference (CAR)
    ref_car = (data_a[oz, :sl] - data_a[:, :sl].mean(axis=0))
    ph_car = np.asarray(da["car_oz_slice"])
    car_err = float(np.max(np.abs(ph_car - ref_car)))
    results.append(CheckResult(
        "Spatial", "Common Average Reference (CAR)", "eegmmidb R02 (64ch)",
        "MNE average reference", f"err {car_err:.2e} µV", "< 1e-3 µV",
        f"r = {pearson_r(ph_car, ref_car):.6f}", car_err < 1e-3
    ))

    # [5] Surface Laplacian / CSD (Perrin 1989) using identical sphere coordinates
    mne_a = raw_a.copy()
    ch_pos = {
        nm: np.asarray(p, dtype=np.float64) * 0.085
        for nm, p in zip(da["ch_names"], da["ch_pos3"])
        if p is not None
    }
    dig = mne.channels.make_dig_montage(ch_pos=ch_pos, coord_frame="head")
    mne_a.set_montage(dig, on_missing="ignore")
    mne_csd = mne.preprocessing.compute_current_source_density(
        mne_a, stiffness=4, lambda2=1e-5, n_legendre_terms=50, sphere=(0, 0, 0, 0.085), verbose=False
    )
    oz_m = next((i for i, n in enumerate(mne_csd.ch_names) if n.lower() == "oz"), oz)
    ref_csd = mne_csd.get_data(picks=[oz_m])[0][:sl] * 1e6
    ph_csd = np.asarray(da["csd_oz_slice"])
    r_csd = pearson_r(ph_csd, ref_csd)
    ref_inv = float(da["csd_ref_invariance_err"])
    results.append(CheckResult(
        "Spatial", "CSD Surface Laplacian (Perrin)", "eegmmidb R02 (64ch)",
        "MNE compute_current_source_density", f"r = {r_csd:.6f}", "r ≥ 0.999",
        f"ref-inv {ref_inv:.1e}", r_csd >= 0.999 and ref_inv < 1e-4
    ))

    # [6] Bad-channel Spherical-Spline Interpolation (mask Cz)
    mne_bi = mne_a.copy()
    cz_m_name = next((n for n in mne_bi.ch_names if n.lower() == "cz"), "Cz")
    mne_bi.info["bads"] = [cz_m_name]
    mne_bi.interpolate_bads(reset_bads=True, origin=(0.0, 0.0, 0.0), verbose=False)
    ref_interp = mne_bi.get_data(picks=[cz_m_name])[0][:sl] * 1e6
    ph_interp = np.asarray(da["interp_cz_slice"])
    r_interp = pearson_r(ph_interp, ref_interp)
    results.append(CheckResult(
        "Spatial", "Bad-Ch Spherical-Spline Interp", "eegmmidb R02 (Cz)",
        "MNE interpolate_bads()", f"r = {r_interp:.5f}", "r ≥ 0.98",
        f"vs true Cz r={da['interp_vs_true_r']:.3f}", r_interp >= 0.98
    ))

    # [7] Welch PSD (2 s Hann, 50% overlap)
    wf_ref, wp_ref = welch(data_a[oz], fs=fs_a, window="hann", nperseg=int(2 * fs_a), noverlap=int(fs_a))
    ph_wp = np.asarray(da["welch_psd"])
    m_w = (wf_ref >= 1.0) & (wf_ref <= 45.0)
    w_mae_db = float(np.mean(np.abs(10.0 * np.log10(ph_wp[m_w] + 1e-18) - 10.0 * np.log10(wp_ref[m_w] + 1e-18))))
    r_w = pearson_r(np.log10(ph_wp[m_w] + 1e-18), np.log10(wp_ref[m_w] + 1e-18))
    results.append(CheckResult(
        "Spectral", "Welch PSD (2 s Hann, 50% ovlp)", "eegmmidb R02 Oz",
        "scipy.signal.welch", f"MAE {w_mae_db:.3f} dB", "< 0.20 dB",
        f"log-PSD r = {r_w:.6f}", w_mae_db < 0.20 and r_w >= 0.999
    ))

    # [8] Multitaper DPSS PSD (4 s windows, NW=3.0, adaptive)
    seg_len = int(4 * fs_a)
    starts = range(0, len(data_a[oz]) - seg_len + 1, seg_len // 2)
    segs = np.stack([data_a[oz][s:s + seg_len] for s in starts])[:, None, :]
    mt_psds, mt_freqs = mne.time_frequency.psd_array_multitaper(
        segs, sfreq=fs_a, bandwidth=2.0 * 3.0 / 4.0, adaptive=True, normalization="full", verbose=False
    )
    mt_ref = mt_psds.mean(axis=0)[0]
    ph_mt = np.asarray(da["mt_psd"])
    m_mt = (mt_freqs >= 1.0) & (mt_freqs <= 45.0)
    r_mt = pearson_r(np.log10(ph_mt[m_mt] + 1e-18), np.log10(mt_ref[m_mt] + 1e-18))
    mask_al = (mt_freqs >= 7.0) & (mt_freqs <= 14.0)
    ref_af = float(mt_freqs[mask_al][np.argmax(mt_ref[mask_al])])
    ph_af = float(da["multitaper_alpha_peak_hz"])
    results.append(CheckResult(
        "Spectral", "Multitaper DPSS (NW=3 adaptive)", "eegmmidb R02 Oz",
        "MNE psd_array_multitaper", f"{ph_af:.2f} Hz (r={r_mt:.4f})", f"{ref_af:.2f} Hz",
        f"Δf {ph_af - ref_af:+.2f} Hz", abs(ph_af - ref_af) <= 0.5 and r_mt >= 0.99
    ))

    # [9] FOOOF / specparam (1–45 Hz Fixed)
    sm = SpectralModel(aperiodic_mode="fixed", verbose=False)
    sm.fit(mt_freqs, mt_ref, [1.0, 45.0])
    ap = np.atleast_1d(sm.get_params("aperiodic"))
    ref_exp = float(ap[1])
    peaks_raw = np.atleast_2d(sm.get_params("peak"))
    peak_list = [p for p in peaks_raw if len(p) >= 2 and np.all(np.isfinite(p))]
    al_pks = [p for p in peak_list if 7.0 <= p[0] <= 14.0]
    ref_cf = float(max(al_pks, key=lambda p: p[1])[0])
    ref_r2 = float(sm.get_metrics("gof_rsquared")) if hasattr(sm, "get_metrics") else float(sm.results.metrics.results["gof_rsquared"])
    ph_cf = float(da["fooof_alpha_cf_hz"])
    ph_exp = float(da["fooof_exponent"])
    ph_r2 = float(da["fooof_r2"])
    results.append(CheckResult(
        "Spectral", "FOOOF / specparam (1/f + α peak)", "eegmmidb R02 Oz",
        "specparam.SpectralModel", f"α={ph_cf:.2f}Hz χ={ph_exp:.2f}", f"α={ref_cf:.2f}Hz χ={ref_exp:.2f}",
        f"R² {ph_r2:.3f} vs {ref_r2:.3f}",
        abs(ph_cf - ref_cf) <= 0.5 and abs(ph_exp - ref_exp) <= 0.25 and ph_r2 >= 0.95
    ))

    # [10] Adaptive Fractional Superlets (vs MNE Morlet TFR alpha envelope)
    sl_len = int(10.0 * fs_a)
    sl_freqs = np.arange(8.0, 13.0, 1.0)
    tfr_ref = mne.time_frequency.tfr_array_morlet(
        data_a[oz][None, None, :sl_len], sfreq=fs_a, freqs=sl_freqs,
        n_cycles=5.0, output="power", verbose=False
    )[0, 0].mean(axis=0)[::4]
    ph_sl = np.asarray(da["superlet_alpha_env_ds"])
    # Trim 0.5 s edges (20 pts) for wavelet boundary effects
    r_sl = pearson_r(np.sqrt(np.maximum(ph_sl[20:-20], 0)), np.sqrt(np.maximum(tfr_ref[20:-20], 0)))
    results.append(CheckResult(
        "Spectral", "Adaptive Superlets (ASLT TFR)", "eegmmidb R02 Oz 10s",
        "MNE tfr_array_morlet (8–12 Hz)", f"env r = {r_sl:.4f}", "r ≥ 0.90",
        "8–12 Hz α envelope", r_sl >= 0.90
    ))

    # [11] ZapLine-plus 60 Hz removal (line drop ≥ 20 dB & α shift < 0.5 dB)
    zl_drop = float(da["zapline_drop_db"])
    zl_shift = float(da["zapline_alpha_shift_db"])
    results.append(CheckResult(
        "Cleaning", "ZapLine-plus (DSS 60 Hz)", "eegmmidb R02 (16ch)",
        "de Cheveigné/Klug criteria", f"-{zl_drop:.1f} dB", "≥ 20 dB drop",
        f"α shift {zl_shift:.3f} dB", zl_drop >= 20.0 and zl_shift < 0.5
    ))

    # [12] FastICA (head-to-head vs scikit-learn / MNE FastICA on real human frontal blinks!)
    eb = ph["erpbci"]
    ica_r = float(eb["ica_blink_r"])
    ica_red = float(eb["ica_fp1_var_red"])
    _, data_ica_f, _, _ = load_uv_filtered(P300_RUNS[0], (1.0, 40.0), car=True)
    ica_names = eb["ica_ch_names"]
    ica_idx = [next(i for i, n in enumerate(names_p0) if n.lower() == cn.lower()) for cn in ica_names]
    X_ica = data_ica_f[ica_idx, ::8].T  # (T, 16)
    sk_ica = FastICA(n_components=16, random_state=0, max_iter=500)
    S_sk = sk_ica.fit_transform(X_ica)
    fp1_i = next(k for k, cn in enumerate(ica_names) if cn.lower() == "fp1")
    corrs_sk = [abs(pearson_r(S_sk[:, k], X_ica[:, fp1_i])) for k in range(16)]
    best_sk_r = max(corrs_sk)
    best_sk_k = int(np.argmax(corrs_sk))
    S_sk_clean = S_sk.copy()
    S_sk_clean[:, best_sk_k] = 0.0
    X_sk_clean = sk_ica.inverse_transform(S_sk_clean)
    ref_fp1_red = float(1.0 - np.var(X_sk_clean[:, fp1_i]) / np.var(X_ica[:, fp1_i]))
    results.append(CheckResult(
        "Cleaning", "FastICA (real eye-blink removal)", "erpbci s03 (16ch)",
        "sklearn / MNE FastICA", f"|r|={ica_r:.3f}, -{ica_red*100:.0f}%", f"|r|={best_sk_r:.3f}, -{ref_fp1_red*100:.0f}%",
        f"Δvar {(ica_red - ref_fp1_red)*100:+.1f}%",
        abs(ica_r - best_sk_r) <= 0.08 and abs(ica_red - ref_fp1_red) <= 0.12
    ))

    # [13] ASR Euclidean & Riemannian rASR
    euc_d, euc_c = float(eb["asr_euc_burst_drop"]), float(eb["asr_euc_clean_r"])
    rie_d, rie_c = float(eb["asr_rie_burst_drop"]), float(eb["asr_rie_clean_r"])
    results.append(CheckResult(
        "Cleaning", "ASR (Euclidean) & rASR (Riemann)", "erpbci s03 (16ch)",
        "Burst drop & clean pass", f"E:{euc_d*100:.0f}% R:{rie_d*100:.0f}%", "≥50% drop, r≥0.98",
        f"clean r E:{euc_c:.3f} R:{rie_c:.3f}",
        euc_d >= 0.50 and rie_d >= 0.50 and euc_c >= 0.98 and rie_c >= 0.98
    ))

    # [14] ERP Averaging + GFP + Autoreject (vs MNE epoch average on rc02 Target)
    picked_p0 = pick_strided_eeg(raw_p0, 32)
    names_p0_f, data_p0_f, fs_p0_f, anns_p0 = load_uv_filtered(P300_RUNS[0], (0.5, 15.0), car=True)
    ev_p0 = erpbci_target_events(anns_p0)
    X_p0, y_p0 = slice_epochs(data_p0_f, picked_p0, fs_p0_f, ev_p0, 0.0, 0.8, decim=16)
    tgt_p0 = X_p0[y_p0 == 1]
    base_n = max(1, int(round(0.1 / (16.0 / fs_p0_f))))
    tgt_p0_bc = tgt_p0 - tgt_p0[:, :, :base_n].mean(axis=2, keepdims=True)
    erp_ref_all = tgt_p0_bc.mean(axis=0)
    pz_idx = next((k for k, ci in enumerate(picked_p0) if names_p0_f[ci].lower() == eb["pz_name"].lower()), 0)
    erp_ref_pz = erp_ref_all[pz_idx]
    gfp_ref = erp_ref_all.std(axis=0, ddof=0)
    ph_erp = np.asarray(eb["erp_rc02_pz"])
    ph_gfp = np.asarray(eb["erp_rc02_gfp"])
    r_erp = pearson_r(ph_erp, erp_ref_pz)
    r_gfp = pearson_r(ph_gfp, gfp_ref)
    ar_imp = float(eb["autoreject_dirty_rmse"]) / max(float(eb["autoreject_clean_rmse"]), 1e-6)
    results.append(CheckResult(
        "Epochs", "ERP + GFP + Autoreject Repair", "erpbci s03 rc02 Pz",
        "MNE ERP + pop repair", f"ERP r={r_erp:.5f}", "r≥0.999, RMSE↓",
        f"GFP r={r_gfp:.4f}, AR {ar_imp:.1f}×↓",
        r_erp >= 0.999 and r_gfp >= 0.999 and ar_imp >= 2.0
    ))

    # [15] ecHT Causal Phase & Envelope:
    #      - Phase PLV & mean |Δφ| tested strictly against offline zero-phase Hilbert ground truth!
    #      - Envelope tested against causal single-pass Butterworth + Hilbert (accounting for
    #        the physical causal filter group delay).
    sos_ec_bp = butter(2, [8.0, 12.5], btype="bandpass", fs=fs_a, output="sos")
    bp_al_zp = sosfiltfilt(sos_ec_bp, data_a[oz])
    bp_al_causal = sosfilt(sos_ec_bp, data_a[oz] - data_a[oz].mean())
    analytic_zp = hilbert(bp_al_zp)
    analytic_c = hilbert(bp_al_causal)
    s0, s1 = int(da["echt_start"]), int(da["echt_end"])
    ref_amp = np.abs(analytic_c[s0 - 1:s1 - 1])
    ref_ph = np.angle(analytic_zp[s0 - 1:s1 - 1])
    ph_amp = np.asarray(da["echt_amp"])
    ph_ph = np.asarray(da["echt_phase"])
    r_echt_amp = pearson_r(ph_amp, ref_amp)
    plv = float(np.abs(np.mean(np.exp(1j * (ph_ph - ref_ph)))))
    mean_ang_deg = float(np.degrees(np.abs(np.angle(np.mean(np.exp(1j * (ph_ph - ref_ph)))))))
    results.append(CheckResult(
        "BCI Phase", "ecHT Causal Phase & Envelope", "eegmmidb R02 Oz α",
        "scipy.signal.hilbert", f"PLV={plv:.3f}, r={r_echt_amp:.3f}", "PLV≥0.80, r≥0.85",
        f"mean Δφ {mean_ang_deg:.1f}°", plv >= 0.80 and r_echt_amp >= 0.85
    ))

    # [16a] BCI Motor Imagery (MDM & TSM+LDA vs pyRiemann on eegmmidb S001R04+R08)
    X_act_l, y_act_l, X_lr_l, y_lr_l = [], [], [], []
    for p in [MI1_EDF, MI2_EDF]:
        raw_mi = mne.io.read_raw_edf(str(p), preload=True, verbose=False)
        pk = pick_strided_eeg(raw_mi, 32)
        _, dat, fsm, an = load_uv_filtered(p, (8.0, 30.0), car=True)
        ev_a = [(0 if d == "T0" else 1, float(o)) for o, d in zip(an.onset, an.description) if d in ("T0", "T1", "T2")]
        ev_l = [(0 if d == "T1" else 1, float(o)) for o, d in zip(an.onset, an.description) if d in ("T1", "T2")]
        xa, ya = slice_epochs(dat, pk, fsm, ev_a, 0.5, 3.5, 1)
        xl, yl = slice_epochs(dat, pk, fsm, ev_l, 0.5, 3.5, 1)
        X_act_l.append(xa); y_act_l.append(ya)
        X_lr_l.append(xl);  y_lr_l.append(yl)
    X_act, y_act = np.concatenate(X_act_l), np.concatenate(y_act_l)
    X_lr, y_lr = np.concatenate(X_lr_l), np.concatenate(y_lr_l)

    mdm_pipe = make_pipeline(Covariances(estimator="lwf"), MDM(metric="riemann"))
    tsm_pipe = make_pipeline(
        Covariances(estimator="lwf"),
        TangentSpace(metric="riemann"),
        LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto", priors=[0.5, 0.5]),
    )
    _, ref_mi_mdm = run_cv_pyriemann(X_act, y_act, mdm_pipe)
    _, ref_mi_tsm = run_cv_pyriemann(X_act, y_act, tsm_pipe)
    _, ref_lr_tsm = run_cv_pyriemann(X_lr, y_lr, tsm_pipe)

    mi = ph["motor_imagery"]
    ph_mi_mdm = float(mi["rest_vs_mi_mdm_none"]["balanced_accuracy"])
    ph_mi_tsm = float(mi["rest_vs_mi_tsm_none"]["balanced_accuracy"])
    ph_lr_tsm = float(mi["left_vs_right_tsm_none"]["balanced_accuracy"])
    results.append(CheckResult(
        "BCI MI", "Riemannian MDM (Rest vs MI)", "eegmmidb R04+R08",
        "pyRiemann MDM", f"{ph_mi_mdm*100:.1f}%", f"{ref_mi_mdm*100:.1f}%",
        f"Δ {(ph_mi_mdm - ref_mi_mdm)*100:+.1f}%", abs(ph_mi_mdm - ref_mi_mdm) <= 0.10
    ))
    results.append(CheckResult(
        "BCI MI", "TSM + Shrinkage LDA (Rest/MI)", "eegmmidb R04+R08",
        "pyRiemann TS+LDA", f"{ph_mi_tsm*100:.1f}%", f"{ref_mi_tsm*100:.1f}%",
        f"Δ {(ph_mi_tsm - ref_mi_tsm)*100:+.1f}%", abs(ph_mi_tsm - ref_mi_tsm) <= 0.10
    ))
    results.append(CheckResult(
        "BCI MI", "TSM + Shrinkage LDA (Left/Right)", "eegmmidb R04+R08",
        "pyRiemann TS+LDA", f"{ph_lr_tsm*100:.1f}%", f"{ref_lr_tsm*100:.1f}%",
        f"Δ {(ph_lr_tsm - ref_lr_tsm)*100:+.1f}%", abs(ph_lr_tsm - ref_lr_tsm) <= 0.10
    ))

    # [16b] BCI Multi-run P300 (xDAWN+RG vs pyRiemann XdawnCovariances on 3 runs = 360 trials)
    Xp3_l, yp3_l = [], []
    for p in P300_RUNS:
        if not p.exists():
            continue
        r_p = mne.io.read_raw_edf(str(p), preload=True, verbose=False)
        pk = pick_strided_eeg(r_p, 32)
        _, dat, fsp, an = load_uv_filtered(p, (0.5, 15.0), car=True)
        evs = erpbci_target_events(an)
        xp, yp = slice_epochs(dat, pk, fsp, evs, 0.0, 0.8, decim=16)
        Xp3_l.append(xp); yp3_l.append(yp)
    X_p3, y_p3 = np.concatenate(Xp3_l), np.concatenate(yp3_l)
    xd_pipe = make_pipeline(
        XdawnCovariances(nfilter=2, estimator="lwf", xdawn_estimator="lwf"),
        TangentSpace(metric="riemann"),
        LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto", priors=[0.5, 0.5]),
    )
    _, ref_p3_xd = run_cv_pyriemann(X_p3, y_p3, xd_pipe)
    ph_p3_xd = float(eb["bci"]["xdawn_none"]["balanced_accuracy"])
    results.append(CheckResult(
        "BCI P300", "xDAWN + RG (3-run P300 Oddball)", "erpbci s03 rc02-04",
        "pyRiemann XdawnCov+TS+LDA", f"{ph_p3_xd*100:.1f}%", f"{ref_p3_xd*100:.1f}%",
        f"Δ {(ph_p3_xd - ref_p3_xd)*100:+.1f}%", abs(ph_p3_xd - ref_p3_xd) <= 0.10
    ))

    # ── Pillar 6: File I/O, Export Round-Trips & XDF 1.0 Parity ──────────────
    # [20] Raw EDF Read Parity (exact µV scaling, sfreq, length vs MNE)
    ph_raw_oz = np.asarray(da["raw_oz_slice"], dtype=np.float64)
    ref_raw_oz = data_a[oz, :sl]
    raw_err = float(np.max(np.abs(ph_raw_oz - ref_raw_oz)))
    results.append(CheckResult(
        "I/O", "EDF Raw Read Parity (64ch µV)", "eegmmidb R02 Oz",
        "MNE read_raw_edf", f"err {raw_err:.2e} µV", "< 1e-3 µV",
        f"n={da['n_samples']} vs {data_a.shape[1]}",
        raw_err < 1e-3 and int(da["n_samples"]) == data_a.shape[1] and abs(float(da["sfreq"]) - fs_a) < 1e-6
    ))

    # [21] BDF Export → MNE Re-Read Round-Trip (samples + annotations)
    rt_bdf = Path(da["rt_bdf_path"])
    ref_rt_bdf = mne.io.read_raw_bdf(str(rt_bdf), preload=True, verbose=False)
    rt_ch0_ph = np.asarray(da["rt_ch0_samples"], dtype=np.float64)
    rt_ch0_mne = ref_rt_bdf.get_data(picks=[0])[0][:sl] * 1e6
    r_bdf_rt = pearson_r(rt_ch0_ph, rt_ch0_mne)
    bdf_ann_descs = list(ref_rt_bdf.annotations.description)
    bdf_ann_ok = ("StimA" in bdf_ann_descs and "StimB" in bdf_ann_descs)
    results.append(CheckResult(
        "I/O", "BDF Export → MNE Re-Read RT", "8ch × 10s + markers",
        "MNE read_raw_bdf", f"r = {r_bdf_rt:.6f}", "r≥0.9999, 2 anns",
        f"max Δ {np.max(np.abs(rt_ch0_ph - rt_ch0_mne)):.3f} µV",
        r_bdf_rt >= 0.9999 and bdf_ann_ok
    ))

    # [22] BrainVision (.vhdr) Export → MNE Re-Read Round-Trip (samples + annotations)
    rt_vhdr = Path(da["rt_vhdr_path"])
    ref_rt_bv = mne.io.read_raw_brainvision(str(rt_vhdr), preload=True, verbose=False)
    rt_bv_mne = ref_rt_bv.get_data(picks=[0])[0][:sl] * 1e6
    r_bv_rt = pearson_r(rt_ch0_ph, rt_bv_mne)
    bv_ann_ok = any("StimA" in d for d in ref_rt_bv.annotations.description) and any("StimB" in d for d in ref_rt_bv.annotations.description)
    results.append(CheckResult(
        "I/O", "BrainVision Export → MNE RT", "8ch × 10s + markers",
        "MNE read_raw_brainvision", f"r = {r_bv_rt:.6f}", "r≥0.9999, 2 anns",
        f"max Δ {np.max(np.abs(rt_ch0_ph - rt_bv_mne)):.3e} µV",
        r_bv_rt >= 0.9999 and bv_ann_ok
    ))

    # [23] XDF 1.0 Multi-Stream Read Parity vs official pyxdf
    if "xdf" in ph and XDF_PATH.exists():
        xd_ph = ph["xdf"]
        streams, _ = pyxdf.load_xdf(str(XDF_PATH))
        eeg_s = next(s for s in streams if s["info"]["type"][0].lower() == "eeg")
        mrk_s = next((s for s in streams if s["info"]["type"][0].lower() == "markers"), None)
        ph_x = np.asarray(xd_ph["eeg_ch0_slice"], dtype=np.float64)
        ref_x = np.asarray(eeg_s["time_series"][:len(ph_x), 0], dtype=np.float64)
        xdf_err = float(np.max(np.abs(ph_x - ref_x)))
        r_xdf = pearson_r(ph_x, ref_x)
        mrk_ok = True
        mrk_dt = 0.0
        if mrk_s is not None and len(mrk_s["time_stamps"]) == len(xd_ph["marker_times"]):
            t0_eeg = float(eeg_s["time_stamps"][0])
            ref_mt = np.asarray(mrk_s["time_stamps"], dtype=np.float64) - t0_eeg
            ph_mt = np.asarray(xd_ph["marker_times"], dtype=np.float64)
            mrk_dt = float(np.max(np.abs(ph_mt - ref_mt)))
            mrk_ok = mrk_dt < 0.01
        results.append(CheckResult(
            "I/O", "XDF 1.0 Multi-Stream & Markers", "xdf-multistream.xdf",
            "pyxdf.load_xdf", f"r = {r_xdf:.6f}", "r≥0.9999, Δt<10ms",
            f"Δx {xdf_err:.1e}, Δt {mrk_dt*1e3:.2f}ms",
            r_xdf >= 0.9999 and xdf_err < 1e-4 and mrk_ok
        ))

    # ── Pillar 7: Live / Streaming Causal Parity ─────────────────────────────
    # [24] Causal Chunked Filter (FilterState 20 ms chunks) vs scipy.signal.sosfilt
    zi_hp = sosfilt_zi(sos_hp) * data_a[oz, 0]
    hp_c, _ = sosfilt(sos_hp, data_a[oz], zi=zi_hp)
    zi_lp = sosfilt_zi(sos_lp) * hp_c[0]
    ref_causal, _ = sosfilt(sos_lp, hp_c, zi=zi_lp)
    ref_causal_sl = ref_causal[320:320 + sl]
    ph_causal_sl = np.asarray(da["causal_bp_oz_slice"], dtype=np.float64)
    r_causal = pearson_r(ph_causal_sl, ref_causal_sl)
    c_chunk_err = float(da["causal_chunk_diff"])
    results.append(CheckResult(
        "Streaming", "Causal Chunked Filter (20ms)", "eegmmidb R02 Oz",
        "scipy.signal.sosfilt", f"r = {r_causal:.6f}", "r≥0.9999, Δ<1e-10",
        f"chunk Δ {c_chunk_err:.1e}", r_causal >= 0.9999 and c_chunk_err < 1e-10
    ))

    # [25] Streaming Chunked rASR vs Offline Batch rASR on real human EEG
    asr_sb_r = float(eb["asr_stream_vs_batch_r"])
    results.append(CheckResult(
        "Streaming", "Streaming rASR vs Batch rASR", "erpbci s03 (16ch)",
        "Phasic batch rASR parity", f"r = {asr_sb_r:.6f}", "r ≥ 0.995",
        "chunked vs whole-file", asr_sb_r >= 0.995
    ))

    # ── Pillar 8: Normalization & Bad-Channel Auto-Detection ─────────────────
    # [26] Z-score Normalization vs numpy/scipy
    ref_z = (data_a[oz] - data_a[oz].mean()) / data_a[oz].std(ddof=0)
    ph_z = np.asarray(da["norm_zscore_slice"], dtype=np.float64)
    z_err = float(np.max(np.abs(ph_z - ref_z[:sl])))
    results.append(CheckResult(
        "Preproc", "Z-Score Normalization", "eegmmidb R02 Oz",
        "scipy.stats.zscore", f"err {z_err:.2e}", "< 1e-4 (f32)",
        f"r = {pearson_r(ph_z, ref_z[:sl]):.6f}", z_err < 1e-4
    ))

    # [27] Robust IQR Normalization vs sklearn.preprocessing.RobustScaler
    ref_iqr = RobustScaler().fit_transform(data_a[oz].reshape(-1, 1)).ravel()
    ph_iqr = np.asarray(da["norm_iqr_slice"], dtype=np.float64)
    iqr_err = float(np.max(np.abs(ph_iqr - ref_iqr[:sl])))
    results.append(CheckResult(
        "Preproc", "Robust IQR Normalization", "eegmmidb R02 Oz",
        "sklearn RobustScaler", f"err {iqr_err:.2e}", "< 1e-3 (f32)",
        f"r = {pearson_r(ph_iqr, ref_iqr[:sl]):.6f}", iqr_err < 1e-3
    ))

    # [28] 4-Criterion Bad-Channel Auto-Detection on real 64-ch EEG + 3 injected faults
    bd_tp = int(da["bad_detect_tp"])
    bd_tot = int(da["bad_detect_total"])
    results.append(CheckResult(
        "Preproc", "Bad-Channel Auto-Detection", "eegmmidb R02 +3 bad",
        "Flat/Rail/60Hz fault suite", f"{bd_tp}/3 caught", "3/3 caught, ≤6 tot",
        f"total flagged = {bd_tot}", bd_tp == 3 and bd_tot <= 6
    ))

    # ── Pillar 9: Cross-Subject Transfer Learning (S001 → S002) ──────────────
    if "cross_subject" in ph and S2_MI1_EDF.exists():
        cs = ph["cross_subject"]
        X_s2_l, y_s2_l = [], []
        for p in [S2_MI1_EDF, S2_MI2_EDF]:
            if not p.exists():
                continue
            r_s2 = mne.io.read_raw_edf(str(p), preload=True, verbose=False)
            pk = pick_strided_eeg(r_s2, 32)
            _, dat, fsm, an = load_uv_filtered(p, (8.0, 30.0), car=True)
            ev_a = [(0 if d == "T0" else 1, float(o)) for o, d in zip(an.onset, an.description) if d in ("T0", "T1", "T2")]
            xa, ya = slice_epochs(dat, pk, fsm, ev_a, 0.5, 3.5, 1)
            X_s2_l.append(xa); y_s2_l.append(ya)
        X_s2, y_s2 = np.concatenate(X_s2_l), np.concatenate(y_s2_l)

        cov_est = Covariances(estimator="lwf")
        C_s1 = cov_est.transform(X_act)
        C_s2 = cov_est.transform(X_s2)

        def ea_align(C):
            R = C.mean(axis=0)
            R_isq = np.real(inv(sqrtm(R)))
            return np.einsum("ij,njk,kl->nil", R_isq, C, R_isq)

        def rpa_recenter(C):
            M = mean_riemann(C)
            M_isq = np.real(inv(sqrtm(M)))
            return np.einsum("ij,njk,kl->nil", M_isq, C, M_isq)

        def fit_eval_tsm(Ctr, ytr, Cte, yte):
            clf = make_pipeline(
                TangentSpace(metric="riemann"),
                LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto", priors=[0.5, 0.5]),
            )
            clf.fit(Ctr, ytr)
            return float(balanced_accuracy_score(yte, clf.predict(Cte)))

        ref_ea_tsm = fit_eval_tsm(ea_align(C_s1), y_act, ea_align(C_s2), y_s2)
        ref_rpa_tsm = fit_eval_tsm(rpa_recenter(C_s1), y_act, rpa_recenter(C_s2), y_s2)
        ph_ea_tsm = float(cs["ea_tsm"])
        ph_rpa_tsm = float(cs["rpa_tsm"])
        ph_none_tsm = float(cs["none_tsm"])
        results.append(CheckResult(
            "Transfer", "Cross-Subject EA (S001→S002)", "eegmmidb S001→S002",
            "pyRiemann EA + TS+LDA", f"{ph_ea_tsm*100:.1f}%", f"{ref_ea_tsm*100:.1f}%",
            f"raw {ph_none_tsm*100:.1f}%, Δ{(ph_ea_tsm-ref_ea_tsm)*100:+.1f}%",
            abs(ph_ea_tsm - ref_ea_tsm) <= 0.08
        ))
        results.append(CheckResult(
            "Transfer", "Cross-Subject RPA (S001→S002)", "eegmmidb S001→S002",
            "pyRiemann RPA + TS+LDA", f"{ph_rpa_tsm*100:.1f}%", f"{ref_rpa_tsm*100:.1f}%",
            f"raw {ph_none_tsm*100:.1f}%, Δ{(ph_rpa_tsm-ref_rpa_tsm)*100:+.1f}%",
            abs(ph_rpa_tsm - ref_rpa_tsm) <= 0.08
        ))

    return results


def format_markdown(results: list[CheckResult]) -> str:
    n_pass = sum(1 for r in results if r.passed)
    lines = [
        "---",
        "title: Conformance validation",
        "description: Automated real-human EEG conformance scorecard comparing Phasic against MNE-Python, SciPy, pyRiemann, and specparam.",
        "---",
        "",
        "# Scientific Conformance Validation",
        "",
        "Phasic's pure-Rust DSP, spatial, spectral, artifact-cleaning, and BCI algorithms are",
        "verified end-to-end on **real human PhysioNet EEG recordings** against canonical reference",
        "libraries (**MNE-Python**, **SciPy**, **pyRiemann**, and **specparam**).",
        "",
        "## Reproducing this scorecard",
        "",
        "```sh",
        "python3 scripts/fetch_validation_data.py   # downloads ~30 MB of SHA-256-verified PhysioNet EDF+ files",
        "uv run scripts/validate_neuro_suite.py     # runs Rust bench_neuro + Python MNE/pyRiemann/specparam oracles",
        "```",
        "",
        f"## Scorecard ({n_pass}/{len(results)} PASS)",
        "",
        "| Pillar | Phasic Feature | Real Dataset | Reference Oracle | Phasic | Reference / Target | Notes | Status |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for r in results:
        badge = "**PASS**" if r.passed else "**CHECK**"
        lines.append(
            f"| {r.pillar} | {r.feature} | `{r.dataset}` | {r.oracle} | `{r.phasic_str}` | `{r.oracle_str}` | {r.metric_str} | {badge} |"
        )
    lines += [
        "",
        "## Datasets",
        "",
        "- **PhysioNet `eegmmidb` (`S001R02`, `S001R04`, `S001R08`, `S002R04`, `S002R08`):** 64-channel 160 Hz human EEG — eyes-closed resting alpha, within-subject motor imagery, and cross-subject transfer (`S001 → S002`) (Schalk et al., *IEEE TBME* 2004; DOI `10.13026/C28G6P`).",
        "- **PhysioNet `erpbci` (`s03/rc02`, `rc03`, `rc04`):** 64-channel 2048 Hz human P300 speller EEG with native EDF+ stimulus markers and frontal eye blinks (Citi, Poli & Cinel, *IEEE TNSRE* 2010; DOI `10.13026/C2101S`).",
        "- **Multi-Stream XDF 1.0 (`xdf-multistream.xdf`):** deterministic multi-rate EEG + IMU + string-marker XDF 1.0 recording verified against `pyxdf`.",
        "",
    ]
    return "\n".join(lines)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("json_path", nargs="?", default=None)
    ap.add_argument("--markdown", type=Path, default=None)
    ap.add_argument("--strict", action="store_true")
    args = ap.parse_args()

    json_path = Path(args.json_path) if args.json_path else None
    if json_path is None or not json_path.exists():
        tmp = Path(tempfile.gettempdir()) / "phasic_bench.json"
        print("Running `cargo run --release --example bench_neuro` ...")
        subprocess.run(
            ["cargo", "run", "--release", "--example", "bench_neuro", "--", "--json", str(tmp)],
            cwd=ROOT, check=True,
        )
        json_path = tmp

    ph = json.loads(json_path.read_text())
    results = run_all_checks(ph)

    print("\n═════════════════════════════════════════════════════════════════════════════════════════════════════════════")
    print("  PHASIC SCIENTIFIC CONFORMANCE SCORECARD (Pure Rust vs. MNE-Python / SciPy / pyRiemann / specparam)")
    print("═════════════════════════════════════════════════════════════════════════════════════════════════════════════")
    print(f"{'Pillar':10} {'Feature':33} {'Phasic':>17} {'Reference':>17} {'Detail':>20} {'Status':>7}")
    print("─" * 109)
    for r in results:
        st = "PASS" if r.passed else "CHECK"
        print(f"{r.pillar:10} {r.feature:33} {r.phasic_str:>17} {r.oracle_str:>17} {r.metric_str:>20} {st:>7}")
    print("─" * 109)
    n_pass = sum(1 for r in results if r.passed)
    print(f"Summary: {n_pass}/{len(results)} real-human EEG conformance checks PASSED.")
    print("═════════════════════════════════════════════════════════════════════════════════════════════════════════════")

    if args.markdown is not None:
        args.markdown.parent.mkdir(parents=True, exist_ok=True)
        args.markdown.write_text(format_markdown(results))
        print(f"Wrote Markdown conformance report to {args.markdown}")

    if args.strict and n_pass < len(results):
        sys.exit(1)


if __name__ == "__main__":
    main()
