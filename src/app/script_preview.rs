//! Interactive Python Scripting Workbench preview pane for default (non-`onnx`) builds.
//!
//! Deliberately distinct from `models_preview.rs`: opens directly into a full-height
//! IDE-style split-pane workbench preview showcasing:
//! - `mne_preprocess.py`: real zero-phase bandpass + notch + CAR preprocessing via
//!   `phasic-core::dsp::FilterChain` directly on the user's open recording (or a clearly
//!   labeled sample EEG when no file is open), with side-by-side RAW vs Preprocessed traces.
//! - `universal_brain_latent.py`: Meta Universal Brain 128-D embedding workflow with live
//!   2D PCA / UMAP latent space scatter plot, real-time k-means clustering + silhouette score,
//!   128-D fingerprint strip, and synced state timeline.
//! - `burst_detector.py`: real sliding-window RMS burst detection on the open recording.
//! - `load_and_infer.py` & `predict.py`: custom format loader + warm PEP 723 model backend.

use eframe::egui;
use egui_phosphor::regular as icon;

use crate::dsp::{FilterChain, FilterKind, FilterSpec};
use crate::signal::ChannelKind;
use crate::ui::theme::{self, UiExt as _};

use super::document::Document;
use super::DocId;

pub(crate) const DOWNLOAD_URL: &str = "https://phasicapp.com/download#pro";
pub(crate) const SCRIPT_MANUAL_URL: &str = "https://phasicapp.com/manual/panes/script/";
pub(crate) const BUILD_CMD: &str = "cargo run --release --features onnx";

const LOADER_MODELS: &[&str] = &["None", "BIOT", "CBraMod", "Universal Brain", "SleepFM"];

/// 42 consecutive 8 s windows projected from 128-D Universal Brain embeddings into 2D PCA space,
/// structured across 4 physiological regimes (alpha rest, cognitive beta, drowsy theta, slow-wave).
const PCA_CLOUD: &[(f32, f32)] = &[
    (-0.74,  0.54), (-0.68,  0.62), (-0.61,  0.48), (-0.79,  0.44), (-0.64,  0.58),
    (-0.56,  0.52), (-0.72,  0.39), (-0.59,  0.65), (-0.66,  0.47), (-0.48,  0.40),
    (-0.22,  0.28), ( 0.14,  0.42), ( 0.48,  0.56), ( 0.62,  0.64), ( 0.55,  0.49),
    ( 0.71,  0.58), ( 0.66,  0.44), ( 0.58,  0.70), ( 0.76,  0.52), ( 0.51,  0.61),
    ( 0.64,  0.38), ( 0.44,  0.22), ( 0.24, -0.06), ( 0.46, -0.44), ( 0.58, -0.56),
    ( 0.66, -0.48), ( 0.52, -0.64), ( 0.72, -0.58), ( 0.42, -0.52), ( 0.61, -0.39),
    ( 0.54, -0.70), ( 0.34, -0.46), ( 0.04, -0.42), (-0.36, -0.52), (-0.54, -0.62),
    (-0.62, -0.48), (-0.48, -0.58), (-0.70, -0.54), (-0.58, -0.70), (-0.44, -0.42),
    (-0.66, -0.40), (-0.52, -0.50),
];

/// Companion UMAP-like 2D manifold layout of the same 42 windows with tighter local clusters.
const UMAP_CLOUD: &[(f32, f32)] = &[
    (-0.78,  0.66), (-0.72,  0.74), (-0.66,  0.62), (-0.82,  0.58), (-0.70,  0.69),
    (-0.63,  0.66), (-0.75,  0.56), (-0.68,  0.76), (-0.73,  0.61), (-0.58,  0.52),
    (-0.18,  0.44), ( 0.24,  0.56), ( 0.64,  0.68), ( 0.74,  0.74), ( 0.68,  0.60),
    ( 0.80,  0.66), ( 0.72,  0.56), ( 0.66,  0.78), ( 0.82,  0.62), ( 0.61,  0.70),
    ( 0.70,  0.52), ( 0.54,  0.18), ( 0.36, -0.18), ( 0.58, -0.56), ( 0.68, -0.66),
    ( 0.74, -0.58), ( 0.62, -0.72), ( 0.78, -0.66), ( 0.54, -0.62), ( 0.70, -0.50),
    ( 0.64, -0.76), ( 0.46, -0.56), ( 0.06, -0.54), (-0.52, -0.64), (-0.66, -0.70),
    (-0.72, -0.58), (-0.60, -0.66), (-0.78, -0.64), (-0.68, -0.76), (-0.56, -0.54),
    (-0.74, -0.52), (-0.62, -0.60),
];

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum ScriptVisualKind {
    MnePreprocess,
    UniversalBrainLatent,
    BurstAnnotations,
    CustomLoader,
    PythonModelWorker,
}

pub(crate) struct PreviewScriptSpec {
    pub id:             &'static str,
    pub filename:       &'static str,
    pub output_badge:   &'static str,
    pub deps_badge:     &'static str,
    pub output_caption: &'static str,
    pub code:           &'static str,
    pub kind:           ScriptVisualKind,
}

pub(crate) const PREVIEW_SCRIPTS: &[PreviewScriptSpec] = &[
    PreviewScriptSpec {
        id:             "mne-preprocess",
        filename:       "mne_preprocess.py",
        output_badge:   "MNE-Python · BAKED",
        deps_badge:     "PEP 723 · mne, numpy",
        output_caption: "Runs MNE-Python bandpass, notch, CAR, and outlier bad-channel detection over zero-copy traces, opens a side-by-side BAKED tab, and optionally hands off to a model.",
        code: r#"# /// script
# requires-python = ">=3.10"
# dependencies = ["mne", "numpy"]
# ///
# phasic:param hp_hz float 1.0 min=0.1 max=10.0 label="High-pass (Hz)"
# phasic:param lp_hz float 40.0 min=10.0 max=80.0 label="Low-pass (Hz)"
# phasic:param notch_hz float 50.0 min=0.0 max=60.0 label="Notch (Hz)"
# phasic:param car bool true label="Average reference (CAR)"
# phasic:param run_model model "" label="Run model"
import mne
import numpy as np
import phasic

with phasic.open() as rec:
    sig_uv = rec.numpy().astype(np.float64)
    info = mne.create_info(rec.channel_names, sfreq=rec.sfreq, ch_types="eeg")
    raw = mne.io.RawArray(sig_uv * 1e-6, info, verbose=False)

    hp, lp = float(rec.params["hp_hz"]), float(rec.params["lp_hz"])
    raw.filter(l_freq=hp, h_freq=lp, verbose=False)
    if float(rec.params["notch_hz"]) > 0:
        raw.notch_filter([float(rec.params["notch_hz"])], verbose=False)
    if bool(rec.params["car"]) and rec.n_channels >= 2:
        raw.set_eeg_reference("average", projection=False, verbose=False)

    cleaned = (raw.get_data() * 1e6).astype(np.float32)
    rec.set_derived(cleaned, rec.sfreq, channels=rec.channels, title="MNE Preprocessed")
    if rec.params.get("run_model"):
        rec.run_model(str(rec.params["run_model"]))
"#,
        kind: ScriptVisualKind::MnePreprocess,
    },
    PreviewScriptSpec {
        id:             "universal-brain-latent",
        filename:       "universal_brain_latent.py",
        output_badge:   "128-D Latent Space",
        deps_badge:     "PEP 723 · scikit-learn",
        output_caption: "Clusters Meta Universal Brain 128-D window embeddings in 2D PCA / UMAP latent space, writes soft state probabilities onto Phasic's timeline, and marks state transitions.",
        code: r#"# /// script
# requires-python = ">=3.10"
# dependencies = ["numpy", "scikit-learn"]
# ///
# phasic:param emb_path str "" label="Embeddings .f32 (blank = run model)"
# phasic:param n_clusters int 3 min=2 max=5 label="Latent clusters (k)"
import numpy as np
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score
import phasic

with phasic.open() as rec:
    emb_path = str(rec.params.get("emb_path", "")).strip()
    k = int(rec.params.get("n_clusters", 3))
    if not emb_path:
        rec.run_model("universal-brain-xtiny")
    else:
        X = np.fromfile(emb_path, dtype="<f4").reshape(-1, 128)
        X /= np.linalg.norm(X, axis=1, keepdims=True) + 1e-8
        Z = PCA(n_components=2, random_state=0).fit_transform(X)
        km = KMeans(n_clusters=k, n_init="auto", random_state=0).fit(Z)
        sil = float(silhouette_score(Z, km.labels_))

        dists = np.linalg.norm(Z[:, None, :] - km.cluster_centers_[None, :, :], axis=2)
        probs = np.exp(-dists * 2.5); probs /= probs.sum(axis=1, keepdims=True)
        labels = [f"State {i + 1}" for i in range(k)]
        rec.set_predictions(labels, values=probs.astype("<f4"), kind="Probs",
                            name="Universal Brain States", window_s=8.0, hop_s=4.0)
        rec.add_metric("Silhouette (2D)", f"{sil:.2f}")
"#,
        kind: ScriptVisualKind::UniversalBrainLatent,
    },
    PreviewScriptSpec {
        id:             "burst-detector",
        filename:       "burst_detector.py",
        output_badge:   "Annotations + Seek",
        deps_badge:     "stdlib only",
        output_caption: "Scans sliding windows against baseline RMS, adds undoable annotations directly onto the plot, logs channel metrics, and seeks to the first detected burst.",
        code: r#"# phasic:param channel channel 0 label="Channel"
# phasic:param threshold float 2.2 min=1.0 max=5.0 label="RMS multiplier"
# phasic:param window_s float 1.0 min=0.2 max=4.0 label="Window (s)"
import math
import phasic

with phasic.open() as rec:
    sig = rec.channel(int(rec.params["channel"]))
    rms_all = math.sqrt(sum(v * v for v in sig) / max(1, len(sig)))
    thresh = max(rms_all * float(rec.params["threshold"]), 1e-6)
    win = max(1, int(round(rec.sfreq * float(rec.params["window_s"]))))

    first_onset = None
    for w in range(len(sig) // win):
        seg = sig[w * win : (w + 1) * win]
        w_rms = math.sqrt(sum(v * v for v in seg) / len(seg))
        if w_rms > thresh:
            onset = rec.time_offset_s + (w * win) / rec.sfreq
            first_onset = first_onset or onset
            rec.add_annotation(onset, len(seg) / rec.sfreq, f"burst ({w_rms:.1f})")

    rec.add_metric("Baseline RMS", f"{rms_all:.2f}")
    if first_onset is not None:
        rec.seek(first_onset)
"#,
        kind: ScriptVisualKind::BurstAnnotations,
    },
    PreviewScriptSpec {
        id:             "custom-loader",
        filename:       "load_and_infer.py",
        output_badge:   "Loaded Tab + Model",
        deps_badge:     "Standalone · MNE / SciPy",
        output_caption: "Works with zero files open: loads .mat, .fif, .set, .npy, or HDF5 into a Phasic tab, attaches annotations, and optionally runs an installed ONNX model.",
        code: r#"# phasic:param duration_s float 10.0 min=2.0 max=60.0 label="Duration (s)"
# phasic:param sfreq_hz float 100.0 min=50.0 max=500.0 label="Sample rate (Hz)"
# phasic:param run_model model "universal-brain-xtiny" label="Run model"
import math
import phasic

with phasic.open() as rec:
    # Swap with mne.io.read_raw_fif(...), scipy.io.loadmat(...), or h5py.File(...)
    dur_s, sfreq = float(rec.params["duration_s"]), float(rec.params["sfreq_hz"])
    n = int(round(dur_s * sfreq))
    fp1 = [15.0 * math.sin(2.0 * math.pi * 10.0 * (i / sfreq)) for i in range(n)]
    o1  = [20.0 * math.cos(2.0 * math.pi * 10.0 * (i / sfreq)) for i in range(n)]

    rec.set_derived(
        [fp1, o1], sfreq,
        channels=[{"name": "Fp1", "kind": "Eeg", "unit": "uV"},
                  {"name": "O1",  "kind": "Eeg", "unit": "uV"}],
        title="Loaded EEG (Python)",
    )
    rec.add_annotation(dur_s * 0.4, dur_s * 0.2, "alpha_burst")
    if rec.params.get("run_model"):
        rec.run_model(str(rec.params["run_model"]))
"#,
        kind: ScriptVisualKind::CustomLoader,
    },
    PreviewScriptSpec {
        id:             "python-model-worker",
        filename:       "predict.py",
        output_badge:   "Warm Python Worker",
        deps_badge:     "PEP 723 · PyTorch / sklearn",
        output_caption: "Keeps PyTorch or scikit-learn weights resident in one persistent Python PID across recordings before exporting to ONNX.",
        code: r#"# /// script
# requires-python = ">=3.10"
# dependencies = ["numpy"]
# ///
import numpy as np
import phasic

# Weights stay loaded ONCE when `persistent: true` is set in manifest.json.
def predict_one(rec: phasic.Recording) -> None:
    meta = rec.model or {}
    starts = meta.get("starts", [0])
    win_len = int(meta.get("window_len", rec.n_samples))

    sig = rec.numpy()
    scores = np.zeros((len(starts), 2), dtype="<f4")
    for i, s0 in enumerate(starts):
        window = sig[:, s0 : s0 + win_len]
        energy = float(np.sqrt(np.mean(window * window))) if window.size else 0.0
        scores[i] = [-energy, energy]

    rec.set_predictions(meta.get("labels", ["Rest", "Active"]), values=scores, kind="Logits")

if __name__ == "__main__":
    phasic.serve(predict_one)
"#,
        kind: ScriptVisualKind::PythonModelWorker,
    },
];

/// Zero-decode bridge summary of an open recording for the Python Scripting preview.
#[derive(Clone, Debug)]
pub(crate) struct ScriptRecordingInfo {
    pub name:          String,
    pub sfreq_hz:      f32,
    pub duration_s:    f64,
    pub n_channels:    usize,
    pub n_annotations: usize,
    pub mmap_bytes:    u64,
    pub is_live:       bool,
}

impl ScriptRecordingInfo {
    pub(crate) fn from_document(doc: &Document) -> Option<Self> {
        let src = doc.source.as_ref()?;
        let n_channels = src.channel_names().len();
        let sfreq_hz = src.sfreq();
        let duration_s = src.duration_s();
        let n_samples = if duration_s.is_finite() && sfreq_hz.is_finite() && duration_s > 0.0 && sfreq_hz > 0.0 {
            (duration_s * sfreq_hz as f64).round() as u64
        } else {
            0
        };
        let mmap_bytes = n_samples
            .saturating_mul(n_channels as u64)
            .saturating_mul(4);

        Some(Self {
            name: doc.file_name.clone().unwrap_or_else(|| "Recording".into()),
            sfreq_hz,
            duration_s,
            n_channels,
            n_annotations: doc.edits.annotations.len(),
            mmap_bytes,
            is_live: doc.is_live(),
        })
    }
}

/// Short cached raw signal slice (either decoded once from the open recording or sample EEG).
#[derive(Clone, Debug)]
struct CachedSlice {
    doc_id:          Option<DocId>,
    n_samples_total: usize,
    file_name:       String,
    is_real:         bool,
    sfreq:           f32,
    ch_names:        Vec<String>,
    raw:             Vec<Vec<f32>>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
struct MneCacheKey {
    doc_id:          Option<DocId>,
    n_samples_total: usize,
    hp_bits:         u32,
    lp_bits:         u32,
    notch_hz:        u16,
    car:             bool,
}

#[derive(Clone, Debug)]
struct CachedMneResult {
    key:             MneCacheKey,
    cleaned:         Vec<Vec<f32>>,
    rms_before:      f32,
    rms_after:       f32,
    attenuation_pct: f32,
}

#[derive(Clone, Debug)]
struct BurstHit {
    u0:      f32,
    u1:      f32,
    onset_s: f32,
    ratio:   f32,
}

fn fmt_dur(sec: f64) -> String {
    let s = sec.max(0.0).round() as u64;
    if s >= 3600 {
        format!("{}:{:02}:{:02}", s / 3600, (s % 3600) / 60, s % 60)
    } else {
        format!("{}:{:02}", s / 60, s % 60)
    }
}

fn fmt_bytes(b: u64) -> String {
    const KIB: f64 = 1024.0;
    const MIB: f64 = 1024.0 * 1024.0;
    const GIB: f64 = 1024.0 * 1024.0 * 1024.0;
    let bf = b as f64;
    if bf >= GIB {
        format!("{:.2} GB", bf / GIB)
    } else if bf >= MIB {
        format!("{:.1} MB", bf / MIB)
    } else if bf >= KIB {
        format!("{:.0} KB", bf / KIB)
    } else {
        format!("{b} B")
    }
}

fn rms_f32(xs: &[f32]) -> f32 {
    if xs.is_empty() { return 0.0; }
    let sum_sq: f64 = xs.iter().map(|&v| {
        let f = if v.is_finite() { v as f64 } else { 0.0 };
        f * f
    }).sum();
    (sum_sq / xs.len() as f64).sqrt() as f32
}

/// Deterministic 3-channel 200 Hz 8 s sample EEG with realistic 0.35 Hz drift, 50 Hz mains
/// hum, alpha/beta rhythms, and 4 amplitude bursts (used when no file is open).
fn build_sample_eeg_slice() -> CachedSlice {
    let sfreq = 200.0f32;
    let n = 1600usize;
    let mut raw = vec![vec![0.0f32; n]; 3];
    let tau = std::f32::consts::TAU;
    for i in 0..n {
        let t = i as f32 / sfreq;
        let u = i as f32 / n as f32;
        let drift = 42.0 * (tau * 0.35 * t).sin() + 18.0 * (tau * 0.14 * t + 0.7).cos();
        let mains = 26.0 * (tau * 50.0 * t).sin();
        let burst = 1.0
            + 2.4 * (-((u - 0.18) * 26.0).powi(2)).exp()
            + 3.6 * (-((u - 0.44) * 22.0).powi(2)).exp()
            + 4.4 * (-((u - 0.72) * 24.0).powi(2)).exp()
            + 2.8 * (-((u - 0.88) * 26.0).powi(2)).exp();
        for ch in 0..3 {
            let ph = ch as f32 * 1.4;
            let alpha = (11.0 + ch as f32 * 2.0) * (tau * 10.2 * t + ph).sin();
            let beta = 4.5 * (tau * 21.5 * t + ph * 1.7).cos();
            let emg = 7.0 * (tau * 73.0 * t + ph * 0.9).sin();
            let b = if ch == 0 { burst } else { 1.0 + (burst - 1.0) * 0.45 };
            raw[ch][i] = drift + mains * (0.85 + 0.15 * ch as f32) + (alpha + beta) * b + emg;
        }
    }
    CachedSlice {
        doc_id: None,
        n_samples_total: 0,
        file_name: "Sample EEG".into(),
        is_real: false,
        sfreq,
        ch_names: vec!["Fp1".into(), "Fp2".into(), "O1".into()],
        raw,
    }
}

fn ensure_slice<'a>(view: &'a mut ScriptPreviewView, doc: Option<&Document>) -> &'a CachedSlice {
    if let Some(d) = doc {
        if let Some(src) = d.source.as_ref() {
            let total = src.n_samples();
            if total > 16 {
                let fresh = view.cached_slice.as_ref().is_some_and(|c| {
                    c.is_real && c.doc_id == Some(d.id) && c.n_samples_total == total
                });
                if !fresh {
                    let sfreq = src.sfreq().max(1.0);
                    let n = ((8.0 * sfreq as f64).round() as usize).clamp(64, total.min(4096));
                    let all_raw = src.read_raw(0, n);
                    let names = src.channel_names();
                    let mut picked: Vec<usize> = names
                        .iter()
                        .enumerate()
                        .filter(|(i, _)| {
                            d.ch_meta.get(*i).is_some_and(|m| m.kind == ChannelKind::Eeg)
                        })
                        .map(|(i, _)| i)
                        .take(3)
                        .collect();
                    if picked.is_empty() {
                        picked = (0..all_raw.len().min(3)).collect();
                    }
                    let ch_names: Vec<String> = picked
                        .iter()
                        .map(|&i| names.get(i).cloned().unwrap_or_else(|| format!("Ch{i}")))
                        .collect();
                    let raw: Vec<Vec<f32>> = picked
                        .iter()
                        .filter_map(|&i| all_raw.get(i).cloned())
                        .collect();
                    if !raw.is_empty() && !raw[0].is_empty() {
                        view.cached_slice = Some(CachedSlice {
                            doc_id: Some(d.id),
                            n_samples_total: total,
                            file_name: d.file_name.clone().unwrap_or_else(|| "Recording".into()),
                            is_real: true,
                            sfreq,
                            ch_names,
                            raw,
                        });
                    }
                }
                if let Some(ref slice) = view.cached_slice {
                    return slice;
                }
            }
        }
    }

    let need_sample = view.cached_slice.as_ref().is_none_or(|c| c.is_real);
    if need_sample {
        view.cached_slice = Some(build_sample_eeg_slice());
    }
    view.cached_slice.as_ref().unwrap()
}

/// Apply real zero-phase `phasic-core` bandpass + notch + optional CAR to `slice`.
fn compute_mne_preview(
    slice:    &CachedSlice,
    hp_hz:    f32,
    lp_hz:    f32,
    notch_hz: u16,
    car:      bool,
) -> CachedMneResult {
    let key = MneCacheKey {
        doc_id: slice.doc_id,
        n_samples_total: slice.n_samples_total,
        hp_bits: hp_hz.to_bits(),
        lp_bits: lp_hz.to_bits(),
        notch_hz,
        car,
    };

    let nyq = (slice.sfreq as f64) * 0.5;
    let mut specs: Vec<FilterSpec> = Vec::new();
    if hp_hz > 0.05 && (hp_hz as f64) < nyq * 0.90 {
        specs.push(FilterSpec::new(FilterKind::HighPass { cutoff_hz: hp_hz as f64, order: 4 }));
    }
    if lp_hz > hp_hz + 0.5 && (lp_hz as f64) < nyq * 0.95 {
        specs.push(FilterSpec::new(FilterKind::LowPass { cutoff_hz: lp_hz as f64, order: 4 }));
    }
    if notch_hz > 0 && (notch_hz as f64) < nyq * 0.95 {
        specs.push(FilterSpec::new(FilterKind::Notch { freq_hz: notch_hz as f64, q: 30.0 }));
    }
    let chain = FilterChain::design(&specs, slice.sfreq);

    let mut cleaned: Vec<Vec<f32>> = slice
        .raw
        .iter()
        .map(|ch| {
            let mut buf: Vec<f64> = ch
                .iter()
                .map(|&v| if v.is_finite() { v as f64 } else { 0.0 })
                .collect();
            chain.apply_zero_phase(&mut buf);
            buf.into_iter().map(|v| v as f32).collect()
        })
        .collect();

    if car && cleaned.len() >= 2 {
        let n = cleaned[0].len();
        let inv = 1.0 / cleaned.len() as f32;
        for i in 0..n {
            let mean: f32 = cleaned.iter().map(|c| c[i]).sum::<f32>() * inv;
            for c in &mut cleaned {
                c[i] -= mean;
            }
        }
    }

    let rms_before = slice.raw.iter().map(|c| rms_f32(c)).sum::<f32>() / slice.raw.len().max(1) as f32;
    let rms_after = cleaned.iter().map(|c| rms_f32(c)).sum::<f32>() / cleaned.len().max(1) as f32;
    let attenuation_pct = if rms_before > 1e-6 {
        ((1.0 - rms_after / rms_before) * 100.0).clamp(-99.0, 99.9)
    } else {
        0.0
    };

    CachedMneResult { key, cleaned, rms_before, rms_after, attenuation_pct }
}

/// Real sliding-window RMS burst detector operating on `signal` (channel 0 of the active slice).
fn detect_rms_bursts(signal: &[f32], sfreq: f32, mult: f32, win_s: f32) -> (f32, Vec<BurstHit>) {
    if signal.is_empty() || sfreq <= 0.0 {
        return (0.0, Vec::new());
    }
    // Remove DC mean so real BDF recordings with DC offsets compute true AC RMS.
    let mean = signal.iter().copied().filter(|v| v.is_finite()).sum::<f32>() / signal.len() as f32;
    let centered: Vec<f32> = signal.iter().map(|&v| if v.is_finite() { v - mean } else { 0.0 }).collect();
    let base_rms = rms_f32(&centered);
    let thresh = (base_rms * mult).max(1e-6);
    let win = ((sfreq * win_s).round() as usize).clamp(8, centered.len());
    let n_win = (centered.len() / win).max(1);
    let total = centered.len() as f32;

    let mut hits = Vec::new();
    for w in 0..n_win {
        let i0 = w * win;
        let i1 = ((w + 1) * win).min(centered.len());
        let w_rms = rms_f32(&centered[i0..i1]);
        if w_rms > thresh {
            hits.push(BurstHit {
                u0: i0 as f32 / total,
                u1: i1 as f32 / total,
                onset_s: i0 as f32 / sfreq,
                ratio: if base_rms > 1e-6 { w_rms / base_rms } else { 0.0 },
            });
        }
    }
    (base_rms, hits)
}

/// Deterministic farthest-first 2D k-means + exact Euclidean silhouette score.
pub(crate) fn kmeans_2d(pts: &[(f32, f32)], k: usize) -> (Vec<usize>, Vec<(f32, f32)>, f32) {
    let n = pts.len();
    if n == 0 || k == 0 {
        return (Vec::new(), Vec::new(), 0.0);
    }
    let k = k.min(n);
    let dist2 = |a: (f32, f32), b: (f32, f32)| -> f32 {
        let dx = a.0 - b.0;
        let dy = a.1 - b.1;
        dx * dx + dy * dy
    };

    // Deterministic farthest-first initialization from point 0.
    let mut centroids: Vec<(f32, f32)> = Vec::with_capacity(k);
    centroids.push(pts[0]);
    while centroids.len() < k {
        let mut best_idx = 0usize;
        let mut best_d = -1.0f32;
        for (i, &p) in pts.iter().enumerate() {
            let min_d = centroids.iter().map(|&c| dist2(p, c)).fold(f32::INFINITY, f32::min);
            if min_d > best_d {
                best_d = min_d;
                best_idx = i;
            }
        }
        centroids.push(pts[best_idx]);
    }

    let mut labels = vec![0usize; n];
    for _ in 0..15 {
        let mut changed = false;
        for (i, &p) in pts.iter().enumerate() {
            let mut best_c = 0usize;
            let mut best_d = f32::INFINITY;
            for (c_idx, &c) in centroids.iter().enumerate() {
                let d = dist2(p, c);
                if d < best_d {
                    best_d = d;
                    best_c = c_idx;
                }
            }
            if labels[i] != best_c {
                labels[i] = best_c;
                changed = true;
            }
        }
        let mut sums = vec![(0.0f32, 0.0f32, 0usize); k];
        for (&p, &l) in pts.iter().zip(labels.iter()) {
            sums[l].0 += p.0;
            sums[l].1 += p.1;
            sums[l].2 += 1;
        }
        for (c_idx, (sx, sy, cnt)) in sums.into_iter().enumerate() {
            if cnt > 0 {
                centroids[c_idx] = (sx / cnt as f32, sy / cnt as f32);
            }
        }
        if !changed {
            break;
        }
    }

    // Exact Euclidean silhouette score.
    let mut sil_sum = 0.0f32;
    for i in 0..n {
        let ci = labels[i];
        let mut same_d = 0.0f32;
        let mut same_n = 0usize;
        let mut other_sum = vec![0.0f32; k];
        let mut other_cnt = vec![0usize; k];
        for j in 0..n {
            if i == j { continue; }
            let d = dist2(pts[i], pts[j]).sqrt();
            let cj = labels[j];
            if cj == ci {
                same_d += d;
                same_n += 1;
            } else {
                other_sum[cj] += d;
                other_cnt[cj] += 1;
            }
        }
        let a = if same_n > 0 { same_d / same_n as f32 } else { 0.0 };
        let b = (0..k)
            .filter(|&c| c != ci && other_cnt[c] > 0)
            .map(|c| other_sum[c] / other_cnt[c] as f32)
            .fold(f32::INFINITY, f32::min);
        if b.is_finite() && a.max(b) > 1e-6 {
            sil_sum += (b - a) / a.max(b);
        }
    }
    let sil = if n > k { sil_sum / n as f32 } else { 0.0 };
    (labels, centroids, sil)
}

#[derive(Clone, Debug)]
pub(crate) struct ScriptPreviewView {
    pub doc:              Option<DocId>,
    pub active_idx:       usize,
    pub show_build_cmd:   bool,
    pub copied_cmd_at:    Option<f64>,
    pub copied_code_at:   Option<f64>,
    // Tab 0: MNE preprocessing live controls
    pub mne_hp_hz:        f32,
    pub mne_lp_hz:        f32,
    pub mne_notch_hz:     u16,
    pub mne_car:          bool,
    // Tab 1: Universal Brain latent space live controls
    pub latent_k:         usize,
    pub latent_umap:      bool,
    pub latent_traj:      bool,
    // Tab 2: Burst detector live controls
    pub burst_mult:       f32,
    pub burst_win_s:      f32,
    // Tab 3 & 4: Loader & worker live controls
    pub loader_dur_s:     f32,
    pub loader_sfreq:     f32,
    pub loader_model_idx: usize,
    pub worker_warm:      bool,
    // Cached real/sample signal slice + DSP output
    cached_slice:         Option<CachedSlice>,
    mne_cache:            Option<CachedMneResult>,
}

impl Default for ScriptPreviewView {
    fn default() -> Self {
        Self {
            doc:              None,
            active_idx:       0,
            show_build_cmd:   false,
            copied_cmd_at:    None,
            copied_code_at:   None,
            mne_hp_hz:        1.0,
            mne_lp_hz:        40.0,
            mne_notch_hz:     50,
            mne_car:          true,
            latent_k:         3,
            latent_umap:      false,
            latent_traj:      true,
            burst_mult:       2.2,
            burst_win_s:      1.0,
            loader_dur_s:     10.0,
            loader_sfreq:     100.0,
            loader_model_idx: 3,
            worker_warm:      true,
            cached_slice:     None,
            mne_cache:        None,
        }
    }
}

impl ScriptPreviewView {
    pub(crate) fn new(doc: Option<DocId>) -> Self {
        Self { doc, ..Self::default() }
    }
}

// ── Syntax highlighter & painting helpers ────────────────────────────────────────────────

fn status_dot(ui: &mut egui::Ui, col: egui::Color32) {
    let (rect, _) = ui.allocate_exact_size(egui::vec2(10.0, 14.0), egui::Sense::hover());
    ui.painter().circle_filled(rect.center(), 3.5, col);
}

fn lerp_color(a: egui::Color32, b: egui::Color32, t: f32) -> egui::Color32 {
    let t = t.clamp(0.0, 1.0);
    let mix = |u: u8, v: u8| -> u8 { (u as f32 + (v as f32 - u as f32) * t).round().clamp(0.0, 255.0) as u8 };
    egui::Color32::from_rgba_unmultiplied(mix(a.r(), b.r()), mix(a.g(), b.g()), mix(a.b(), b.b()), mix(a.a(), b.a()))
}

fn paint_corner_tag(p: &egui::Painter, rect: egui::Rect, text: &str, tint: Option<egui::Color32>) {
    let fg = tint.unwrap_or_else(theme::text_muted);
    let font = theme::num_font(9.5);
    let galley = p.layout_no_wrap(text.to_owned(), font, fg);
    let pad = egui::vec2(5.0, 2.0);
    let size = galley.size() + pad * 2.0;
    let tag_rect = egui::Rect::from_min_size(
        egui::pos2(rect.right() - size.x - 6.0, rect.top() + 5.0),
        size,
    );
    let fill = tint.map_or_else(|| theme::panel().gamma_multiply(0.92), |c| c.gamma_multiply(0.14));
    let stroke = tint.map_or_else(theme::border, |c| c.gamma_multiply(0.55));
    p.rect(tag_rect, 2.5, fill, egui::Stroke::new(0.8, stroke));
    p.galley(tag_rect.min + pad, galley, fg);
}

fn is_py_keyword(tok: &str) -> bool {
    matches!(
        tok,
        "import" | "from" | "with" | "as" | "if" | "else" | "elif" | "for" | "in"
            | "def" | "return" | "raise" | "and" | "or" | "not" | "None" | "True" | "False"
    )
}

fn highlight_python_with_gutter(code: &str) -> (String, egui::text::LayoutJob) {
    let mut gutter = String::new();
    let mut job = egui::text::LayoutJob::default();
    let font = theme::num_font(13.0);
    let fmt = |col: egui::Color32| egui::TextFormat {
        font_id: font.clone(),
        color: col,
        ..Default::default()
    };

    for (line_idx, line) in code.lines().enumerate() {
        if line_idx > 0 {
            gutter.push('\n');
            job.append("\n", 0.0, fmt(theme::text_primary()));
        }
        gutter.push_str(&format!("{:>2}", line_idx + 1));

        let trimmed = line.trim_start();
        if trimmed.starts_with("# phasic:param") || trimmed.starts_with("# ///") {
            job.append(line, 0.0, fmt(theme::accent()));
            continue;
        }
        if trimmed.starts_with('#') {
            job.append(line, 0.0, fmt(theme::text_faint()));
            continue;
        }

        let bytes = line.as_bytes();
        let mut i = 0usize;
        while i < bytes.len() {
            let b = bytes[i];
            if b == b'#' {
                job.append(&line[i..], 0.0, fmt(theme::text_faint()));
                break;
            }
            if b == b'"' || b == b'\'' {
                let q = b;
                let start = i;
                i += 1;
                while i < bytes.len() {
                    if bytes[i] == b'\\' && i + 1 < bytes.len() {
                        i += 2;
                        continue;
                    }
                    if bytes[i] == q {
                        i += 1;
                        break;
                    }
                    i += 1;
                }
                job.append(&line[start..i], 0.0, fmt(theme::success()));
                continue;
            }
            if b.is_ascii_alphabetic() || b == b'_' {
                let start = i;
                i += 1;
                while i < bytes.len() && (bytes[i].is_ascii_alphanumeric() || bytes[i] == b'_') {
                    i += 1;
                }
                let tok = &line[start..i];
                let col = if is_py_keyword(tok) {
                    theme::warn()
                } else {
                    theme::text_primary()
                };
                job.append(tok, 0.0, fmt(col));
                continue;
            }
            let start = i;
            let ch_len = line[i..].chars().next().map_or(1, char::len_utf8);
            i += ch_len;
            job.append(&line[start..i], 0.0, fmt(theme::text_primary()));
        }
    }
    (gutter, job)
}

/// Downsample `samples` into `n_pts` points for crisp vector polyline rendering.
fn trace_polyline(
    samples: &[f32],
    x0:      f32,
    w:       f32,
    cy:      f32,
    half_h:  f32,
    scale:   f32,
    y_min:   f32,
    y_max:   f32,
) -> Vec<egui::Pos2> {
    if samples.is_empty() || w <= 2.0 {
        return Vec::new();
    }
    let mean = samples.iter().copied().filter(|v| v.is_finite()).sum::<f32>() / samples.len() as f32;
    let n_pts = ((w * 0.75) as usize).clamp(48, 220).min(samples.len());
    let inv_scale = 1.0 / scale.max(1e-3);
    (0..n_pts)
        .map(|i| {
            let u = i as f32 / (n_pts - 1).max(1) as f32;
            let idx = ((u * (samples.len() - 1) as f32).round() as usize).min(samples.len() - 1);
            let v = if samples[idx].is_finite() { samples[idx] - mean } else { 0.0 };
            let y = (cy - (v * inv_scale) * half_h).clamp(y_min, y_max);
            egui::pos2(x0 + u * w, y)
        })
        .collect()
}

// ── Live interactive plot simulator (real DSP + 2D latent space) ─────────────────────────

fn paint_live_script_output(
    ui:    &mut egui::Ui,
    spec:  &PreviewScriptSpec,
    view:  &ScriptPreviewView,
    slice: &CachedSlice,
    mne:   &CachedMneResult,
) {
    let w = ui.available_width().max(180.0);
    let height = 236.0;
    let (rect, _) = ui.allocate_exact_size(egui::vec2(w, height), egui::Sense::hover());
    let p = ui.painter().with_clip_rect(rect);

    p.rect(
        rect,
        theme::RADIUS_SM,
        theme::surface(),
        egui::Stroke::new(theme::BORDER_W, theme::border()),
    );

    let inner = rect.shrink2(egui::vec2(8.0, 7.0));
    for i in 1..8 {
        let x = inner.left() + inner.width() * (i as f32 / 8.0);
        p.line_segment(
            [egui::pos2(x, inner.top()), egui::pos2(x, inner.bottom())],
            egui::Stroke::new(0.75, theme::grid()),
        );
    }

    match spec.kind {
        ScriptVisualKind::MnePreprocess => {
            // Side-by-side real RAW vs MNE PREPROCESSED traces on a shared amplitude scale.
            let mid_gap = 22.0;
            let pane_w = ((inner.width() - mid_gap) * 0.5).max(60.0);
            let left_r = egui::Rect::from_min_size(inner.min, egui::vec2(pane_w, inner.height()));
            let right_r = egui::Rect::from_min_size(
                egui::pos2(inner.left() + pane_w + mid_gap, inner.top()),
                egui::vec2(pane_w, inner.height()),
            );

            p.rect(left_r, 3.0, theme::panel().gamma_multiply(0.55), egui::Stroke::new(0.8, theme::border()));
            p.rect(right_r, 3.0, theme::accent_weak().gamma_multiply(0.36), egui::Stroke::new(1.0, theme::accent().gamma_multiply(0.65)));

            let ax0 = left_r.right() + 4.0;
            let ax1 = right_r.left() - 4.0;
            let ay = inner.center().y;
            p.line_segment([egui::pos2(ax0, ay), egui::pos2(ax1, ay)], egui::Stroke::new(1.5, theme::accent()));
            p.line_segment([egui::pos2(ax1 - 4.5, ay - 4.0), egui::pos2(ax1, ay)], egui::Stroke::new(1.5, theme::accent()));
            p.line_segment([egui::pos2(ax1 - 4.5, ay + 4.0), egui::pos2(ax1, ay)], egui::Stroke::new(1.5, theme::accent()));

            p.text(
                egui::pos2(left_r.left() + 6.0, left_r.top() + 4.0),
                egui::Align2::LEFT_TOP,
                "RAW INPUT",
                theme::num_font(8.5),
                theme::text_faint(),
            );
            p.text(
                egui::pos2(right_r.left() + 6.0, right_r.top() + 4.0),
                egui::Align2::LEFT_TOP,
                if right_r.width() >= 255.0 { "MNE PREPROCESSED" } else { "PREPROCESSED" },
                theme::num_font(8.5),
                theme::accent(),
            );

            let n_ch = slice.raw.len().min(mne.cleaned.len()).clamp(1, 3);
            let plot_top = left_r.top() + 22.0;
            let plot_h = (left_r.bottom() - plot_top - 6.0).max(40.0);
            let slot_h = plot_h / n_ch as f32;
            let half_h = (slot_h * 0.42).max(10.0);
            let lbl_w = 34.0;

            for ch in 0..n_ch {
                let cy = plot_top + slot_h * (ch as f32 + 0.5);
                let y0 = plot_top + slot_h * ch as f32 + 2.0;
                let y1 = plot_top + slot_h * (ch + 1) as f32 - 2.0;
                let ch_lbl = slice.ch_names.get(ch).map(String::as_str).unwrap_or("Ch");

                // Shared robust scale from raw channel so noise/drift attenuation is visually true.
                let mean_r = slice.raw[ch].iter().copied().filter(|v| v.is_finite()).sum::<f32>()
                    / slice.raw[ch].len().max(1) as f32;
                let rms_r = rms_f32(&slice.raw[ch].iter().map(|&v| v - mean_r).collect::<Vec<_>>());
                let scale = (rms_r * 2.6).max(1.0);

                p.text(
                    egui::pos2(left_r.left() + 5.0, cy),
                    egui::Align2::LEFT_CENTER,
                    ch_lbl,
                    theme::num_font(8.5),
                    theme::text_faint(),
                );
                let lpts = trace_polyline(
                    &slice.raw[ch],
                    left_r.left() + lbl_w,
                    (left_r.width() - lbl_w - 6.0).max(20.0),
                    cy,
                    half_h,
                    scale,
                    y0,
                    y1,
                );
                p.add(egui::Shape::line(lpts, egui::Stroke::new(1.05, theme::text_muted().gamma_multiply(0.80))));

                p.text(
                    egui::pos2(right_r.left() + 5.0, cy),
                    egui::Align2::LEFT_CENTER,
                    ch_lbl,
                    theme::num_font(8.5),
                    theme::text_faint(),
                );
                let rpts = trace_polyline(
                    &mne.cleaned[ch],
                    right_r.left() + lbl_w,
                    (right_r.width() - lbl_w - 6.0).max(20.0),
                    cy,
                    half_h,
                    scale,
                    y0,
                    y1,
                );
                let col = if ch == 0 { theme::trace() } else { theme::categorical(ch) };
                p.add(egui::Shape::line(rpts, egui::Stroke::new(1.3, col)));
            }

            if slice.is_real {
                let tag = if right_r.width() >= 255.0 {
                    format!("LIVE FILE · {}", slice.file_name)
                } else {
                    "LIVE FILE".to_string()
                };
                paint_corner_tag(&p, rect, &tag, Some(theme::success()));
            } else {
                let tag = if right_r.width() >= 255.0 {
                    "Sample EEG · open a file"
                } else {
                    "Sample EEG"
                };
                paint_corner_tag(&p, rect, tag, None);
            }
        }

        ScriptVisualKind::UniversalBrainLatent => {
            // Left 56%: 2D Latent Space Scatter Plot; Right 44%: 128-D fingerprint + State Timeline.
            let pts = if view.latent_umap { UMAP_CLOUD } else { PCA_CLOUD };
            let (labels, centroids, _sil) = kmeans_2d(pts, view.latent_k);

            let gap = 10.0;
            let scatter_w = ((inner.width() - gap) * 0.56).max(110.0);
            let scatter_r = egui::Rect::from_min_size(inner.min, egui::vec2(scatter_w, inner.height()));
            let right_r = egui::Rect::from_min_max(
                egui::pos2(scatter_r.right() + gap, inner.top()),
                inner.max,
            );

            // Scatter frame & axes.
            p.rect(scatter_r, 3.0, theme::panel().gamma_multiply(0.50), egui::Stroke::new(0.8, theme::border()));
            let pad_s = scatter_r.shrink2(egui::vec2(14.0, 16.0));
            let cx = pad_s.center().x;
            let cy = pad_s.center().y;
            p.line_segment([egui::pos2(pad_s.left(), cy), egui::pos2(pad_s.right(), cy)], egui::Stroke::new(0.75, theme::baseline()));
            p.line_segment([egui::pos2(cx, pad_s.top()), egui::pos2(cx, pad_s.bottom())], egui::Stroke::new(0.75, theme::baseline()));
            p.text(
                egui::pos2(scatter_r.left() + 5.0, scatter_r.top() + 3.0),
                egui::Align2::LEFT_TOP,
                if view.latent_umap { "UMAP 2" } else { "PC 2" },
                theme::num_font(8.5),
                theme::text_faint(),
            );
            p.text(
                egui::pos2(scatter_r.right() - 5.0, scatter_r.bottom() - 3.0),
                egui::Align2::RIGHT_BOTTOM,
                if view.latent_umap { "UMAP 1" } else { "PC 1" },
                theme::num_font(8.5),
                theme::text_faint(),
            );

            let map_pt = |pt: (f32, f32)| -> egui::Pos2 {
                egui::pos2(
                    cx + pt.0.clamp(-1.0, 1.0) * (pad_s.width() * 0.48),
                    cy - pt.1.clamp(-1.0, 1.0) * (pad_s.height() * 0.48),
                )
            };

            // Cluster halo circles around centroids.
            for (c_idx, &cent) in centroids.iter().enumerate() {
                let c_pos = map_pt(cent);
                let col = theme::categorical(c_idx);
                p.circle_filled(c_pos, 26.0, col.gamma_multiply(0.10));
            }

            // Optional temporal trajectory line connecting consecutive windows.
            if view.latent_traj {
                let traj: Vec<egui::Pos2> = pts.iter().map(|&pt| map_pt(pt)).collect();
                p.add(egui::Shape::line(traj, egui::Stroke::new(0.9, theme::border_strong().gamma_multiply(0.55))));
            }

            // Scatter points colored by discovered cluster.
            for (i, &pt) in pts.iter().enumerate() {
                let pos = map_pt(pt);
                let col = theme::categorical(labels[i]);
                p.circle_filled(pos, 3.2, col.gamma_multiply(0.92));
            }

            // Bold ringed centroids labeled S1..Sk.
            for (c_idx, &cent) in centroids.iter().enumerate() {
                let c_pos = map_pt(cent);
                let col = theme::categorical(c_idx);
                p.circle_filled(c_pos, 6.5, theme::surface());
                p.circle_stroke(c_pos, 6.5, egui::Stroke::new(1.8, col));
                p.text(c_pos, egui::Align2::CENTER_CENTER, format!("{}", c_idx + 1), theme::num_font(8.5), col);
            }

            // Right top: 128-D Embedding Fingerprint Heatmap (21 cols x 7 rows).
            let hm_top = right_r.top() + 24.0;
            let hm_h = (right_r.height() * 0.50).max(52.0);
            let hm_r = egui::Rect::from_min_size(
                egui::pos2(right_r.left(), hm_top),
                egui::vec2(right_r.width(), hm_h),
            );
            p.text(
                egui::pos2(right_r.left(), right_r.top() + 8.0),
                egui::Align2::LEFT_TOP,
                "128-D EMBEDDINGS",
                theme::num_font(8.5),
                theme::text_faint(),
            );
            let cols = 21usize;
            let rows = 7usize;
            let cgap = 1.4;
            let cw = ((hm_r.width() - cgap * (cols as f32 - 1.0)) / cols as f32).max(1.5);
            let ch = ((hm_r.height() - cgap * (rows as f32 - 1.0)) / rows as f32).max(1.5);
            let c_lo = theme::accent_weak();
            let c_mid = theme::trace();
            let c_hi = theme::warn();
            for c in 0..cols {
                let win_i = (c * pts.len() / cols).min(pts.len() - 1);
                let regime = labels[win_i] as f32 * 1.45;
                for r in 0..rows {
                    let v = r as f32 / rows as f32;
                    let val = (0.5 + 0.34 * (v * 5.0 + regime).sin() + 0.16 * (c as f32 * 0.7 - v * 2.5 + regime).cos()).clamp(0.0, 1.0);
                    let col = if val < 0.55 {
                        lerp_color(c_lo, c_mid, val / 0.55)
                    } else {
                        lerp_color(c_mid, c_hi, (val - 0.55) / 0.45)
                    };
                    let cell = egui::Rect::from_min_size(
                        egui::pos2(hm_r.left() + c as f32 * (cw + cgap), hm_r.top() + r as f32 * (ch + cgap)),
                        egui::vec2(cw, ch),
                    );
                    p.rect_filled(cell, 1.0, col.gamma_multiply(0.86));
                }
            }

            // Right bottom: Synced State Timeline (42 colored state blocks).
            let tl_lbl_y = hm_r.bottom() + 10.0;
            p.text(
                egui::pos2(right_r.left(), tl_lbl_y),
                egui::Align2::LEFT_TOP,
                "DISCOVERED STATE TIMELINE",
                theme::num_font(8.5),
                theme::text_faint(),
            );
            let tl_r = egui::Rect::from_min_max(
                egui::pos2(right_r.left(), tl_lbl_y + 13.0),
                egui::pos2(right_r.right(), (tl_lbl_y + 39.0).min(right_r.bottom() - 2.0)),
            );
            let bw = tl_r.width() / labels.len().max(1) as f32;
            for (i, &lbl) in labels.iter().enumerate() {
                let br = egui::Rect::from_min_max(
                    egui::pos2(tl_r.left() + i as f32 * bw, tl_r.top()),
                    egui::pos2(tl_r.left() + (i + 1) as f32 * bw + 0.4, tl_r.bottom()),
                );
                p.rect_filled(br, 0.0, theme::categorical(lbl).gamma_multiply(0.85));
            }
            p.rect_stroke(tl_r, 2.0, egui::Stroke::new(0.8, theme::border()));

            let proj = if view.latent_umap { "UMAP 2D" } else { "PCA 2D" };
            paint_corner_tag(&p, rect, &format!("Example · 128-D → {proj}"), None);
        }

        ScriptVisualKind::BurstAnnotations => {
            let sig0 = slice.raw.first().map(Vec::as_slice).unwrap_or(&[]);
            let (_base_rms, hits) = detect_rms_bursts(sig0, slice.sfreq, view.burst_mult, view.burst_win_s);

            let mut first_seek_x: Option<f32> = None;
            for hit in &hits {
                let x0 = inner.left() + inner.width() * hit.u0;
                let x1 = inner.left() + inner.width() * hit.u1;
                if first_seek_x.is_none() {
                    first_seek_x = Some(x0);
                }
                let col = if hit.ratio >= view.burst_mult * 1.25 { theme::warn() } else { theme::accent() };
                let band = egui::Rect::from_min_max(egui::pos2(x0, inner.top()), egui::pos2(x1, inner.bottom()));
                p.rect_filled(band, 2.0, col.gamma_multiply(0.15));
                p.line_segment([egui::pos2(x0, inner.top() + 1.0), egui::pos2(x1, inner.top() + 1.0)], egui::Stroke::new(2.2, col));
                let lbl_y = if hit.u0 > 0.70 { inner.bottom() - 12.0 } else { inner.top() + 4.0 };
                if x1 - x0 >= 22.0 {
                    p.text(egui::pos2(x0 + 3.0, lbl_y), egui::Align2::LEFT_TOP, format!("{:.1}×", hit.ratio), theme::num_font(8.5), col);
                }
            }
            if let Some(sx) = first_seek_x {
                p.line_segment([egui::pos2(sx, inner.top()), egui::pos2(sx, inner.bottom())], egui::Stroke::new(1.5, theme::accent()));
                p.text(egui::pos2(sx + 3.0, inner.bottom() - 12.0), egui::Align2::LEFT_TOP, "seek", theme::num_font(8.5), theme::accent());
            }

            let n_ch = slice.raw.len().clamp(1, 2);
            let slot_h = inner.height() / n_ch as f32;
            for ch in 0..n_ch {
                let cy = inner.top() + slot_h * (ch as f32 + 0.5);
                let mean = slice.raw[ch].iter().copied().filter(|v| v.is_finite()).sum::<f32>() / slice.raw[ch].len().max(1) as f32;
                let rms = rms_f32(&slice.raw[ch].iter().map(|&v| v - mean).collect::<Vec<_>>());
                let pts = trace_polyline(
                    &slice.raw[ch],
                    inner.left() + 30.0,
                    (inner.width() - 34.0).max(40.0),
                    cy,
                    slot_h * 0.40,
                    (rms * 3.0).max(1.0),
                    inner.top() + 4.0,
                    inner.bottom() - 4.0,
                );
                let ch_lbl = slice.ch_names.get(ch).map(String::as_str).unwrap_or("Ch0");
                p.text(egui::pos2(inner.left() + 2.0, cy), egui::Align2::LEFT_CENTER, ch_lbl, theme::num_font(8.5), theme::text_faint());
                let col = if ch == 0 { theme::trace() } else { theme::categorical(1).gamma_multiply(0.75) };
                p.add(egui::Shape::line(pts, egui::Stroke::new(1.25, col)));
            }

            let src_tag = if slice.is_real { "LIVE FILE" } else { "Sample EEG" };
            let tag = format!("{} burst{} · {src_tag}", hits.len(), if hits.len() == 1 { "" } else { "s" });
            paint_corner_tag(&p, rect, &tag, slice.is_real.then_some(theme::success()));
        }

        ScriptVisualKind::CustomLoader => {
            let pill_w = 46.0;
            let labels = ["MAT", "FIF", "NPY", "H5"];
            let slot_h = inner.height() / labels.len() as f32;
            let ph = (slot_h - 6.0).clamp(16.0, 26.0);
            for (i, lbl) in labels.iter().enumerate() {
                let cy = inner.top() + slot_h * (i as f32 + 0.5);
                let pr = egui::Rect::from_min_size(egui::pos2(inner.left() + 2.0, cy - ph * 0.5), egui::vec2(pill_w, ph));
                let tint = theme::categorical(i);
                p.rect(pr, 3.0, tint.gamma_multiply(0.14), egui::Stroke::new(0.9, tint.gamma_multiply(0.65)));
                p.text(pr.center(), egui::Align2::CENTER_CENTER, *lbl, theme::num_font(9.5), tint);
            }

            let ax0 = inner.left() + pill_w + 10.0;
            let ax1 = ax0 + 16.0;
            let ay = inner.center().y;
            p.line_segment([egui::pos2(ax0, ay), egui::pos2(ax1, ay)], egui::Stroke::new(1.4, theme::border_strong()));
            p.line_segment([egui::pos2(ax1 - 4.5, ay - 4.0), egui::pos2(ax1, ay)], egui::Stroke::new(1.4, theme::border_strong()));
            p.line_segment([egui::pos2(ax1 - 4.5, ay + 4.0), egui::pos2(ax1, ay)], egui::Stroke::new(1.4, theme::border_strong()));

            let wave_left = ax1 + 8.0;
            let wave_w = (inner.right() - wave_left).max(40.0);
            let bout = egui::Rect::from_min_max(
                egui::pos2(wave_left + wave_w * 0.40, inner.top() + 4.0),
                egui::pos2(wave_left + wave_w * 0.60, inner.bottom() - 4.0),
            );
            p.rect_filled(bout, 2.0, theme::success().gamma_multiply(0.14));
            p.text(egui::pos2(bout.left() + 4.0, inner.top() + 6.0), egui::Align2::LEFT_TOP, "alpha_burst", theme::num_font(8.5), theme::success());

            let cycles = (16.0 + view.loader_dur_s * 0.85).clamp(18.0, 68.0);
            let steps = 100usize;
            for ch in 0..2 {
                let cy = inner.top() + inner.height() * (0.36 + ch as f32 * 0.32);
                let pts: Vec<egui::Pos2> = (0..=steps)
                    .map(|i| {
                        let u = i as f32 / steps as f32;
                        let gain = if (0.40..=0.60).contains(&u) { 1.85 } else { 0.80 };
                        let y = cy + (u * cycles + ch as f32 * 1.6).sin() * (inner.height() * 0.08 * gain);
                        egui::pos2(wave_left + u * wave_w, y.clamp(inner.top() + 6.0, inner.bottom() - 6.0))
                    })
                    .collect();
                p.add(egui::Shape::line(pts, egui::Stroke::new(1.3, theme::trace().gamma_multiply(0.88))));
            }

            if view.loader_model_idx > 0 {
                let m = LOADER_MODELS.get(view.loader_model_idx).copied().unwrap_or("Model");
                let badge_txt = format!("→ Auto-run {m}");
                let g = p.layout_no_wrap(badge_txt, theme::num_font(9.5), theme::success());
                let sz = g.size() + egui::vec2(10.0, 4.0);
                let br = egui::Rect::from_min_size(egui::pos2(inner.right() - sz.x - 4.0, inner.bottom() - sz.y - 3.0), sz);
                p.rect(br, 3.0, theme::success().gamma_multiply(0.16), egui::Stroke::new(0.9, theme::success().gamma_multiply(0.6)));
                p.galley(br.min + egui::vec2(5.0, 2.0), g, theme::success());
            }
            paint_corner_tag(&p, rect, &format!("{:.0} s @ {:.0} Hz", view.loader_dur_s, view.loader_sfreq), None);
        }

        ScriptVisualKind::PythonModelWorker => {
            let node_w = (inner.height() * 0.72).min(inner.width() * 0.30);
            let center = egui::pos2(inner.left() + node_w * 0.5, inner.center().y);
            let rad = (node_w * 0.34).clamp(18.0, 30.0);

            let node_col = if view.worker_warm { theme::accent() } else { theme::warn() };
            p.circle_filled(center, rad, node_col.gamma_multiply(0.16));
            p.circle_stroke(center, rad, egui::Stroke::new(1.5, node_col));
            if view.worker_warm {
                p.circle_stroke(center, rad + 5.0, egui::Stroke::new(0.9, theme::accent().gamma_multiply(0.4)));
            }
            p.text(egui::pos2(center.x, center.y - 5.0), egui::Align2::CENTER_CENTER, if view.worker_warm { "WARM PID" } else { "COLD" }, theme::num_font(9.0), node_col);
            p.text(egui::pos2(center.x, center.y + 7.0), egui::Align2::CENTER_CENTER, if view.worker_warm { "~12 ms" } else { "~1.4 s" }, theme::num_font(8.5), theme::text_muted());

            let bar_left = inner.left() + node_w + 16.0;
            let lbl_w = 54.0;
            let track_left = bar_left + lbl_w;
            let track_w = (inner.right() - track_left - 6.0).max(40.0);
            let rows: [(&str, f32, usize); 4] = if view.worker_warm {
                [("Startup", 0.08, 0), ("Win 1", 0.82, 1), ("Win 2", 0.36, 2), ("Win 3", 0.64, 3)]
            } else {
                [("Respawn", 0.92, 2), ("Win 1", 0.82, 1), ("Win 2", 0.36, 0), ("Win 3", 0.64, 3)]
            };
            let slot_h = (inner.height() - 20.0) / rows.len() as f32;
            let bh = (slot_h * 0.52).clamp(10.0, 18.0);
            for (i, (lbl, val, cat_i)) in rows.iter().enumerate() {
                let cy = inner.top() + 18.0 + slot_h * (i as f32 + 0.5);
                p.line_segment([egui::pos2(center.x + rad + 5.0, center.y), egui::pos2(bar_left - 4.0, cy)], egui::Stroke::new(0.9, theme::border_strong().gamma_multiply(0.65)));
                p.text(egui::pos2(bar_left, cy), egui::Align2::LEFT_CENTER, *lbl, theme::num_font(9.0), theme::text_muted());
                let track = egui::Rect::from_min_size(egui::pos2(track_left, cy - bh * 0.5), egui::vec2(track_w, bh));
                p.rect_filled(track, 2.5, theme::accent_weak().gamma_multiply(0.7));
                let col = if i == 0 && !view.worker_warm { theme::warn() } else { theme::categorical(*cat_i) };
                let fill = egui::Rect::from_min_size(track.min, egui::vec2((track_w * val).max(4.0), bh));
                p.rect_filled(fill, 2.5, col.gamma_multiply(0.88));
            }
            paint_corner_tag(&p, rect, if view.worker_warm { "persistent: true" } else { "persistent: false" }, None);
        }
    }
}

// ── Left pane: IDE file tabs + live # phasic:param controls + full-height editor ─────────

fn render_editor_pane(
    ui:         &mut egui::Ui,
    spec:       &PreviewScriptSpec,
    view:       &mut ScriptPreviewView,
    target_h:   f32,
    now:        f64,
    interacted: &mut bool,
) {
    let copied_code = view.copied_code_at.is_some_and(|t| now - t < 2.5);

    egui::Frame::none()
        .fill(theme::panel())
        .stroke(egui::Stroke::new(theme::BORDER_W, theme::border()))
        .rounding(theme::RADIUS)
        .inner_margin(egui::Margin::symmetric(14.0, 12.0))
        .show(ui, |ui| {
            ui.set_width(ui.available_width());
            ui.set_min_height((target_h - 24.0).max(360.0));

            // 1. File tab strip
            ui.horizontal_wrapped(|ui| {
                ui.spacing_mut().item_spacing = egui::vec2(5.0, 5.0);
                for (idx, s) in PREVIEW_SCRIPTS.iter().enumerate() {
                    let active = view.active_idx == idx;
                    let btn = egui::Button::new(
                        egui::RichText::new(s.filename)
                            .font(theme::num_font(12.0))
                            .color(if active { theme::text_primary() } else { theme::text_muted() }),
                    )
                    .fill(if active { theme::surface() } else { egui::Color32::TRANSPARENT })
                    .stroke(egui::Stroke::new(
                        theme::BORDER_W,
                        if active { theme::accent() } else { theme::border() },
                    ))
                    .rounding(theme::RADIUS_SM)
                    .min_size(egui::vec2(0.0, 26.0));
                    if ui.add(btn).clicked() {
                        view.active_idx = idx;
                        *interacted = true;
                    }
                }
            });

            ui.add_space(8.0);

            // 2. Live interactive `# phasic:param` control strip
            egui::Frame::none()
                .fill(theme::surface())
                .stroke(egui::Stroke::new(theme::BORDER_W, theme::border()))
                .rounding(theme::RADIUS_SM)
                .inner_margin(egui::Margin::symmetric(10.0, 8.0))
                .show(ui, |ui| {
                    ui.set_width(ui.available_width());
                    ui.horizontal(|ui| {
                        ui.label(
                            egui::RichText::new("INTERACTIVE # phasic:param CONTROLS")
                                .size(theme::text::MICRO)
                                .strong()
                                .color(theme::accent()),
                        );
                        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                            ui.label(
                                egui::RichText::new("Adjust to update preview →")
                                    .size(theme::text::MICRO)
                                    .color(theme::text_faint()),
                            );
                        });
                    });
                    ui.add_space(5.0);

                    match spec.kind {
                        ScriptVisualKind::MnePreprocess => {
                            ui.horizontal_wrapped(|ui| {
                                ui.spacing_mut().item_spacing = egui::vec2(10.0, 6.0);
                                ui.label(egui::RichText::new("High-pass").size(theme::text::SMALL).color(theme::text_muted()));
                                if ui.add(egui::Slider::new(&mut view.mne_hp_hz, 0.1..=10.0).fixed_decimals(1).suffix(" Hz")).changed() {
                                    *interacted = true;
                                }
                                ui.label(egui::RichText::new("Low-pass").size(theme::text::SMALL).color(theme::text_muted()));
                                if ui.add(egui::Slider::new(&mut view.mne_lp_hz, 10.0..=80.0).fixed_decimals(0).suffix(" Hz")).changed() {
                                    *interacted = true;
                                }
                            });
                            ui.add_space(4.0);
                            ui.horizontal_wrapped(|ui| {
                                ui.spacing_mut().item_spacing = egui::vec2(8.0, 4.0);
                                ui.label(egui::RichText::new("Notch:").size(theme::text::SMALL).color(theme::text_muted()));
                                for (lbl, hz) in [("Off", 0u16), ("50 Hz", 50), ("60 Hz", 60)] {
                                    if ui.selectable_label(view.mne_notch_hz == hz, lbl).clicked() {
                                        view.mne_notch_hz = hz;
                                        *interacted = true;
                                    }
                                }
                                ui.add_space(6.0);
                                if ui.checkbox(&mut view.mne_car, "Average reference (CAR)").changed() {
                                    *interacted = true;
                                }
                            });
                        }
                        ScriptVisualKind::UniversalBrainLatent => {
                            ui.horizontal_wrapped(|ui| {
                                ui.spacing_mut().item_spacing = egui::vec2(8.0, 6.0);
                                ui.label(egui::RichText::new("Clusters (k):").size(theme::text::SMALL).color(theme::text_muted()));
                                for k in 2..=5usize {
                                    if ui.selectable_label(view.latent_k == k, format!("{k}")).clicked() {
                                        view.latent_k = k;
                                        *interacted = true;
                                    }
                                }
                                ui.add_space(6.0);
                                ui.label(egui::RichText::new("Projection:").size(theme::text::SMALL).color(theme::text_muted()));
                                if ui.selectable_label(!view.latent_umap, "PCA 2D").clicked() {
                                    view.latent_umap = false;
                                    *interacted = true;
                                }
                                if ui.selectable_label(view.latent_umap, "UMAP 2D").clicked() {
                                    view.latent_umap = true;
                                    *interacted = true;
                                }
                                ui.add_space(4.0);
                                if ui.checkbox(&mut view.latent_traj, "Time path").changed() {
                                    *interacted = true;
                                }
                            });
                        }
                        ScriptVisualKind::BurstAnnotations => {
                            ui.horizontal_wrapped(|ui| {
                                ui.spacing_mut().item_spacing = egui::vec2(10.0, 6.0);
                                ui.label(egui::RichText::new("RMS multiplier").size(theme::text::SMALL).color(theme::text_muted()));
                                if ui.add(egui::Slider::new(&mut view.burst_mult, 1.0..=5.0).fixed_decimals(1).suffix("×")).changed() {
                                    *interacted = true;
                                }
                                ui.label(egui::RichText::new("Window").size(theme::text::SMALL).color(theme::text_muted()));
                                if ui.add(egui::Slider::new(&mut view.burst_win_s, 0.2..=4.0).fixed_decimals(1).suffix(" s")).changed() {
                                    *interacted = true;
                                }
                            });
                        }
                        ScriptVisualKind::CustomLoader => {
                            ui.horizontal_wrapped(|ui| {
                                ui.spacing_mut().item_spacing = egui::vec2(10.0, 6.0);
                                ui.label(egui::RichText::new("Duration").size(theme::text::SMALL).color(theme::text_muted()));
                                if ui.add(egui::Slider::new(&mut view.loader_dur_s, 2.0..=60.0).fixed_decimals(0).suffix(" s")).changed() {
                                    *interacted = true;
                                }
                                ui.label(egui::RichText::new("Rate").size(theme::text::SMALL).color(theme::text_muted()));
                                if ui.add(egui::Slider::new(&mut view.loader_sfreq, 50.0..=500.0).fixed_decimals(0).suffix(" Hz")).changed() {
                                    *interacted = true;
                                }
                            });
                            ui.add_space(4.0);
                            ui.horizontal_wrapped(|ui| {
                                ui.spacing_mut().item_spacing = egui::vec2(6.0, 4.0);
                                ui.label(egui::RichText::new("Run model:").size(theme::text::SMALL).color(theme::text_muted()));
                                for (i, lbl) in LOADER_MODELS.iter().enumerate() {
                                    if ui.selectable_label(view.loader_model_idx == i, *lbl).clicked() {
                                        view.loader_model_idx = i;
                                        *interacted = true;
                                    }
                                }
                            });
                        }
                        ScriptVisualKind::PythonModelWorker => {
                            ui.horizontal_wrapped(|ui| {
                                ui.spacing_mut().item_spacing = egui::vec2(8.0, 6.0);
                                ui.label(egui::RichText::new("Worker mode:").size(theme::text::SMALL).color(theme::text_muted()));
                                if ui.selectable_label(view.worker_warm, "persistent: true (Warm PID)").clicked() {
                                    view.worker_warm = true;
                                    *interacted = true;
                                }
                                if ui.selectable_label(!view.worker_warm, "persistent: false (Cold spawn)").clicked() {
                                    view.worker_warm = false;
                                    *interacted = true;
                                }
                            });
                        }
                    }
                });

            ui.add_space(8.0);

            // 3. Editor micro-header (filename + Copy script)
            ui.horizontal(|ui| {
                ui.label(
                    egui::RichText::new(format!("{}  {}  ·  {}", icon::FILE_CODE, spec.filename, spec.deps_badge))
                        .size(theme::text::MICRO)
                        .color(theme::text_muted()),
                );
                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    let lbl = if copied_code {
                        format!("{}  Copied", icon::CHECK)
                    } else {
                        format!("{}  Copy script", icon::COPY)
                    };
                    if ui.small_button(lbl).clicked() {
                        ui.ctx().output_mut(|o| o.copied_text = spec.code.to_string());
                        view.copied_code_at = Some(now);
                        *interacted = true;
                    }
                });
            });

            ui.add_space(4.0);

            // 4. Full-height line-numbered, syntax-highlighted code surface
            let (gutter, code_job) = highlight_python_with_gutter(spec.code);
            let code_h = (ui.available_height() - 18.0).max(280.0);
            egui::Frame::none()
                .fill(theme::surface())
                .stroke(egui::Stroke::new(theme::BORDER_W, theme::border()))
                .rounding(theme::RADIUS_SM)
                .inner_margin(egui::Margin::symmetric(10.0, 9.0))
                .show(ui, |ui| {
                    ui.set_width(ui.available_width());
                    egui::ScrollArea::both()
                        .id_salt(ui.id().with(("sp_editor_scroll", spec.id)))
                        .auto_shrink([false, false])
                        .min_scrolled_height(code_h)
                        .max_height(code_h)
                        .show(ui, |ui| {
                            ui.set_min_height(code_h);
                            ui.horizontal_top(|ui| {
                                ui.spacing_mut().item_spacing.x = 10.0;
                                let g_resp = ui.label(
                                    egui::RichText::new(gutter)
                                        .font(theme::num_font(13.0))
                                        .color(theme::text_faint()),
                                );
                                let div_x = g_resp.rect.right() + 5.0;
                                ui.painter().line_segment(
                                    [
                                        egui::pos2(div_x, g_resp.rect.top()),
                                        egui::pos2(div_x, g_resp.rect.bottom().max(g_resp.rect.top() + code_h - 8.0)),
                                    ],
                                    egui::Stroke::new(theme::BORDER_W, theme::border()),
                                );
                                ui.add_space(2.0);
                                ui.add(egui::Label::new(code_job).selectable(true));
                            });
                        });
                });
        });
}

// ── Right pane: Live output simulator + metrics drawer + bridge specs + Pro strip ────────

fn metric_pill(ui: &mut egui::Ui, label: &str, value: &str) {
    egui::Frame::none()
        .fill(theme::surface())
        .stroke(egui::Stroke::new(theme::BORDER_W, theme::border()))
        .rounding(theme::RADIUS_SM)
        .inner_margin(egui::Margin::symmetric(8.0, 5.0))
        .show(ui, |ui| {
            ui.label(egui::RichText::new(label).size(theme::text::MICRO).color(theme::text_faint()));
            ui.label(
                egui::RichText::new(value)
                    .font(theme::num_font(theme::text::SMALL))
                    .strong()
                    .color(theme::text_primary()),
            );
        });
}

fn render_simulator_pane(
    ui:         &mut egui::Ui,
    spec:       &PreviewScriptSpec,
    view:       &mut ScriptPreviewView,
    rec:        Option<&ScriptRecordingInfo>,
    slice:      &CachedSlice,
    mne:        &CachedMneResult,
    now:        f64,
    interacted: &mut bool,
) {
    let copied_cmd = view.copied_cmd_at.is_some_and(|t| now - t < 2.5);

    // 1. Live Output Visual Card
    theme::card(ui, |ui| {
        ui.set_width(ui.available_width());
        ui.horizontal(|ui| {
            let hdr = match spec.kind {
                ScriptVisualKind::MnePreprocess if slice.is_real => "LIVE PREPROCESSING PREVIEW  ·  YOUR RECORDING",
                ScriptVisualKind::MnePreprocess                  => "PREPROCESSING PREVIEW  ·  SAMPLE EEG",
                ScriptVisualKind::UniversalBrainLatent           => "LATENT SPACE PREVIEW  ·  UNIVERSAL BRAIN 128-D",
                ScriptVisualKind::BurstAnnotations if slice.is_real => "LIVE BURST PREVIEW  ·  YOUR RECORDING",
                _                                                => "LIVE OUTPUT PREVIEW",
            };
            ui.label(
                egui::RichText::new(hdr)
                    .size(theme::text::MICRO)
                    .strong()
                    .color(theme::text_faint()),
            );
            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                theme::chip_badge(ui, spec.output_badge, theme::accent());
            });
        });
        ui.add_space(5.0);
        paint_live_script_output(ui, spec, view, slice, mne);
        ui.add_space(5.0);
        ui.add(
            egui::Label::new(
                egui::RichText::new(spec.output_caption)
                    .size(theme::text::SMALL)
                    .color(theme::text_muted()),
            )
            .wrap(),
        );
    });

    ui.add_space(10.0);

    // 2. Output Console & Live Metrics Drawer
    theme::card(ui, |ui| {
        ui.set_width(ui.available_width());
        ui.label(
            egui::RichText::new("OUTPUT METRICS  ·  LIVE COMPUTATION")
                .size(theme::text::MICRO)
                .strong()
                .color(theme::text_faint()),
        );
        ui.add_space(5.0);

        match spec.kind {
            ScriptVisualKind::MnePreprocess => {
                let notch_lbl = if view.mne_notch_hz == 0 { "off".into() } else { format!("{} Hz", view.mne_notch_hz) };
                ui.label(
                    egui::RichText::new(format!(
                        "{}  Filtered {} ch ({:.1}–{:.0} Hz · notch {notch_lbl}{}) on {}",
                        icon::CHECK_CIRCLE,
                        slice.raw.len(),
                        view.mne_hp_hz,
                        view.mne_lp_hz,
                        if view.mne_car { " · CAR" } else { "" },
                        slice.file_name,
                    ))
                    .size(theme::text::SMALL)
                    .color(theme::success()),
                );
                ui.add_space(5.0);
                ui.horizontal_wrapped(|ui| {
                    ui.spacing_mut().item_spacing = egui::vec2(6.0, 6.0);
                    metric_pill(ui, "RMS before", &format!("{:.1} uV", mne.rms_before));
                    metric_pill(ui, "RMS after", &format!("{:.1} uV", mne.rms_after));
                    metric_pill(ui, "Noise reduced", &format!("{:.0}%", mne.attenuation_pct.max(0.0)));
                    metric_pill(ui, "Source", if slice.is_real { "Real file" } else { "Sample EEG" });
                });
            }
            ScriptVisualKind::UniversalBrainLatent => {
                let pts = if view.latent_umap { UMAP_CLOUD } else { PCA_CLOUD };
                let (labels, _, sil) = kmeans_2d(pts, view.latent_k);
                let transitions = labels.windows(2).filter(|w| w[0] != w[1]).count();
                let mut counts = vec![0usize; view.latent_k];
                for &l in &labels {
                    if l < counts.len() { counts[l] += 1; }
                }
                let (dom_idx, &dom_n) = counts.iter().enumerate().max_by_key(|(_, &c)| c).unwrap_or((0, &0));
                let dom_pct = (dom_n * 100) / labels.len().max(1);
                ui.label(
                    egui::RichText::new(format!(
                        "{}  Clustered {} × 128-D windows into {} latent states (silhouette {sil:.2})",
                        icon::CHECK_CIRCLE, pts.len(), view.latent_k
                    ))
                    .size(theme::text::SMALL)
                    .color(theme::success()),
                );
                ui.add_space(5.0);
                ui.horizontal_wrapped(|ui| {
                    ui.spacing_mut().item_spacing = egui::vec2(6.0, 6.0);
                    metric_pill(ui, "Clusters (k)", &view.latent_k.to_string());
                    metric_pill(ui, "Silhouette", &format!("{sil:.2}"));
                    metric_pill(ui, "Dominant state", &format!("S{} ({dom_pct}%)", dom_idx + 1));
                    metric_pill(ui, "Transitions", &transitions.to_string());
                });
                if let Some(r) = rec {
                    let n_win = if r.duration_s >= 8.0 {
                        (((r.duration_s - 8.0) / 4.0).floor() as usize) + 1
                    } else {
                        0
                    };
                    ui.add_space(5.0);
                    ui.label(
                        egui::RichText::new(format!(
                            "Your open file ({}) → {n_win} windows × 128-D embeddings in Phasic Pro",
                            r.name
                        ))
                        .size(theme::text::MICRO)
                        .color(theme::accent()),
                    );
                }
            }
            ScriptVisualKind::BurstAnnotations => {
                let sig0 = slice.raw.first().map(Vec::as_slice).unwrap_or(&[]);
                let (base_rms, hits) = detect_rms_bursts(sig0, slice.sfreq, view.burst_mult, view.burst_win_s);
                let first_s = hits.first().map(|h| format!("{:.1} s", h.onset_s)).unwrap_or_else(|| "—".into());
                let ch0 = slice.ch_names.first().map(String::as_str).unwrap_or("Ch0");
                ui.label(
                    egui::RichText::new(format!(
                        "{}  Detected {} burst window(s) on {ch0} above {:.1}× baseline RMS ({})",
                        icon::CHECK_CIRCLE, hits.len(), view.burst_mult, slice.file_name
                    ))
                    .size(theme::text::SMALL)
                    .color(if !hits.is_empty() { theme::success() } else { theme::text_muted() }),
                );
                ui.add_space(5.0);
                ui.horizontal_wrapped(|ui| {
                    ui.spacing_mut().item_spacing = egui::vec2(6.0, 6.0);
                    metric_pill(ui, "Bursts detected", &hits.len().to_string());
                    metric_pill(ui, "Baseline RMS", &format!("{base_rms:.1} uV"));
                    metric_pill(ui, "Window", &format!("{:.1} s", view.burst_win_s));
                    metric_pill(ui, "First seek", &first_s);
                });
            }
            ScriptVisualKind::CustomLoader => {
                let n_samples = (view.loader_dur_s * view.loader_sfreq).round() as u64;
                let bytes = n_samples.saturating_mul(2).saturating_mul(4);
                let model_lbl = LOADER_MODELS.get(view.loader_model_idx).copied().unwrap_or("None");
                ui.label(
                    egui::RichText::new(format!(
                        "{}  Loaded 2 EEG channels ({:.0} s @ {:.0} Hz) + 1 annotation",
                        icon::CHECK_CIRCLE, view.loader_dur_s, view.loader_sfreq
                    ))
                    .size(theme::text::SMALL)
                    .color(theme::success()),
                );
                ui.add_space(5.0);
                ui.horizontal_wrapped(|ui| {
                    ui.spacing_mut().item_spacing = egui::vec2(6.0, 6.0);
                    metric_pill(ui, "Samples / ch", &n_samples.to_string());
                    metric_pill(ui, "Payload", &fmt_bytes(bytes));
                    metric_pill(ui, "Hand-off", model_lbl);
                });
            }
            ScriptVisualKind::PythonModelWorker => {
                ui.label(
                    egui::RichText::new(if view.worker_warm {
                        format!("{}  Warm worker ready (single Python PID reused across recordings)", icon::CHECK_CIRCLE)
                    } else {
                        format!("{}  Cold subprocess mode (re-imports Python & weights on every file)", icon::INFO)
                    })
                    .size(theme::text::SMALL)
                    .color(if view.worker_warm { theme::success() } else { theme::warn() }),
                );
                ui.add_space(5.0);
                ui.horizontal_wrapped(|ui| {
                    ui.spacing_mut().item_spacing = egui::vec2(6.0, 6.0);
                    metric_pill(ui, "Mode", if view.worker_warm { "Warm PID" } else { "Cold spawn" });
                    metric_pill(ui, "Overhead", if view.worker_warm { "~12 ms / file" } else { "~1.4 s / file" });
                    metric_pill(ui, "Deps", "PEP 723 (uv)");
                });
            }
        }

        if let Some(r) = rec {
            ui.add_space(6.0);
            let live_tag = if r.is_live { " · live" } else { "" };
            ui.horizontal_wrapped(|ui| {
                status_dot(ui, theme::success());
                ui.label(
                    egui::RichText::new(format!(
                        "Open file bridge: {} · {} ch · {:.0} Hz · {} · ~{} f32 mmap · {} ann(s){live_tag}",
                        r.name, r.n_channels, r.sfreq_hz, fmt_dur(r.duration_s), fmt_bytes(r.mmap_bytes), r.n_annotations,
                    ))
                    .size(theme::text::MICRO)
                    .color(theme::text_muted()),
                );
            });
        }
    });

    ui.add_space(10.0);

    // 3. Compact 2x2 Workbench Capabilities Strip
    egui::Frame::none()
        .fill(theme::panel())
        .stroke(egui::Stroke::new(theme::BORDER_W, theme::border()))
        .rounding(theme::RADIUS)
        .inner_margin(egui::Margin::symmetric(12.0, 9.0))
        .show(ui, |ui| {
            ui.set_width(ui.available_width());
            egui::Grid::new(ui.id().with("sp_caps_grid"))
                .num_columns(2)
                .spacing([14.0, 6.0])
                .show(ui, |ui| {
                    for (k, v) in [
                        ("Zero-copy mmap",     "Row-major float32 IPC; zero embedded CPython"),
                        ("phasic.py + .pyi",   "Auto-injected SDK + PEP 484 stubs for VS Code / Pyright"),
                        ("uv · venv · conda",  "PEP 723 inline deps (mne, torch, sklearn) or lab env"),
                        ("SHA-256 trust",      "Explicit consent before any script runs; 100% offline"),
                    ] {
                        ui.label(egui::RichText::new(k).font(theme::num_font(theme::text::MICRO)).strong().color(theme::text_primary()));
                        ui.add(egui::Label::new(egui::RichText::new(v).size(theme::text::MICRO).color(theme::text_muted())).wrap());
                        ui.end_row();
                    }
                });
        });

    ui.add_space(10.0);

    // 4. Compact Phasic Pro Unlock Footer Strip
    egui::Frame::none()
        .fill(theme::accent_weak().gamma_multiply(0.55))
        .stroke(egui::Stroke::new(theme::BORDER_W, theme::accent().gamma_multiply(0.45)))
        .rounding(theme::RADIUS)
        .inner_margin(egui::Margin::symmetric(12.0, 10.0))
        .show(ui, |ui| {
            ui.set_width(ui.available_width());
            ui.horizontal_wrapped(|ui| {
                ui.label(
                    egui::RichText::new(format!("{}  Run live in Phasic Pro", icon::SHIELD_CHECK))
                        .size(theme::text::SMALL)
                        .strong()
                        .color(theme::text_primary()),
                );
                ui.label(
                    egui::RichText::new("— or build free from Apache-2.0 source (--features onnx)")
                        .size(theme::text::SMALL)
                        .color(theme::text_muted()),
                );
            });
            ui.add_space(6.0);
            ui.horizontal_wrapped(|ui| {
                ui.spacing_mut().item_spacing = egui::vec2(8.0, 6.0);
                if ui
                    .primary_button(format!("{}  Get Phasic Pro", icon::DOWNLOAD_SIMPLE))
                    .on_hover_text(DOWNLOAD_URL)
                    .clicked()
                {
                    ui.ctx().output_mut(|o| o.open_url = Some(egui::OpenUrl::new_tab(DOWNLOAD_URL)));
                    *interacted = true;
                }
                let copy_lbl = if copied_cmd {
                    format!("{}  Copied cargo command", icon::CHECK)
                } else {
                    format!("{}  Copy cargo command", icon::COPY)
                };
                if ui
                    .add(egui::Button::new(copy_lbl).min_size(egui::vec2(0.0, theme::CONTROL_H)))
                    .on_hover_text(BUILD_CMD)
                    .clicked()
                {
                    ui.ctx().output_mut(|o| o.copied_text = BUILD_CMD.to_string());
                    view.copied_cmd_at = Some(now);
                    *interacted = true;
                }
                if ui
                    .link(egui::RichText::new(format!("{}  Script manual", icon::BOOK_OPEN)).size(theme::text::SMALL))
                    .clicked()
                {
                    ui.ctx().output_mut(|o| o.open_url = Some(egui::OpenUrl::new_tab(SCRIPT_MANUAL_URL)));
                    *interacted = true;
                }
            });

            if view.show_build_cmd {
                ui.add_space(6.0);
                egui::Frame::none()
                    .fill(theme::surface())
                    .stroke(egui::Stroke::new(theme::BORDER_W, theme::border()))
                    .rounding(theme::RADIUS_SM)
                    .inner_margin(egui::Margin::symmetric(8.0, 5.0))
                    .show(ui, |ui| {
                        ui.set_width(ui.available_width());
                        ui.label(
                            egui::RichText::new(BUILD_CMD)
                                .font(theme::num_font(theme::text::MICRO))
                                .color(theme::text_primary()),
                        );
                    });
            }
        });
}

// ── Main entry point ─────────────────────────────────────────────────────────────────────

pub(crate) fn render(
    ui:        &mut egui::Ui,
    view:      &mut ScriptPreviewView,
    documents: &[Document],
) -> bool {
    let target_doc = view
        .doc
        .and_then(|id| documents.iter().find(|d| d.id == id))
        .or_else(|| documents.first());
    let rec = target_doc.and_then(ScriptRecordingInfo::from_document);

    // Ensure cached real/sample signal slice & MNE DSP cache are fresh.
    let slice = ensure_slice(view, target_doc).clone();
    let mne_key = MneCacheKey {
        doc_id: slice.doc_id,
        n_samples_total: slice.n_samples_total,
        hp_bits: view.mne_hp_hz.to_bits(),
        lp_bits: view.mne_lp_hz.to_bits(),
        notch_hz: view.mne_notch_hz,
        car: view.mne_car,
    };
    if view.mne_cache.as_ref().is_none_or(|c| c.key != mne_key) {
        view.mne_cache = Some(compute_mne_preview(
            &slice,
            view.mne_hp_hz,
            view.mne_lp_hz,
            view.mne_notch_hz,
            view.mne_car,
        ));
    }
    let mne = view.mne_cache.as_ref().unwrap().clone();

    let now = ui.input(|i| i.time);
    let mut interacted = false;
    let spec = &PREVIEW_SCRIPTS[view.active_idx.min(PREVIEW_SCRIPTS.len() - 1)];

    // ── Top Workbench Bar ────────────────────────────────────────────────────────────────
    theme::pane_bar_wrapped(ui, |ui| {
        let bar_w = ui.available_width();
        ui.label(
            egui::RichText::new(format!("{}  Script Workbench", icon::CODE))
                .size(theme::text::BODY)
                .strong()
                .color(theme::text_primary()),
        );
        theme::chip_badge(ui, "PHASIC PRO", theme::accent());

        if bar_w >= 500.0 {
            theme::bar_divider(ui);
            if let Some(r) = &rec {
                ui.horizontal(|ui| {
                    ui.spacing_mut().item_spacing.x = 5.0;
                    status_dot(ui, theme::success());
                    ui.add(
                        egui::Label::new(
                            egui::RichText::new(format!(
                                "{} · {} ch · {:.0} Hz · ~{} f32 mmap",
                                r.name, r.n_channels, r.sfreq_hz, fmt_bytes(r.mmap_bytes)
                            ))
                            .size(theme::text::SMALL)
                            .color(theme::text_muted()),
                        )
                        .truncate(),
                    );
                });
            } else {
                ui.label(
                    egui::RichText::new("Interactive preview · phasic-script/v1")
                        .size(theme::text::SMALL)
                        .color(theme::text_muted()),
                );
            }
        }

        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
            ui.spacing_mut().item_spacing.x = 6.0;
            if ui
                .primary_button(format!("{}  Get Phasic Pro", icon::DOWNLOAD_SIMPLE))
                .on_hover_text(DOWNLOAD_URL)
                .clicked()
            {
                ui.ctx().output_mut(|o| o.open_url = Some(egui::OpenUrl::new_tab(DOWNLOAD_URL)));
                interacted = true;
            }
            if bar_w >= 640.0
                && ui
                    .add(
                        egui::Button::new(format!("{}  Build Free", icon::TERMINAL_WINDOW))
                            .min_size(egui::vec2(0.0, theme::CONTROL_H)),
                    )
                    .on_hover_text("Toggle Apache-2.0 source build command")
                    .clicked()
            {
                view.show_build_cmd = !view.show_build_cmd;
                interacted = true;
            }
        });
    });

    // ── Full-Height Split-Pane Workbench Body ────────────────────────────────────────────
    let avail = ui.available_size();
    let wide = avail.x >= 820.0;
    if wide {
        let inner_w = (avail.x - 28.0).max(760.0);
        let inner_h = (avail.y - 24.0).max(460.0);
        let gap = 14.0;
        let left_w = ((inner_w - gap) * 0.56).clamp(420.0, (inner_w - gap - 340.0).max(420.0));
        let right_w = (inner_w - gap - left_w).max(340.0);
        egui::Frame::none()
            .inner_margin(egui::Margin::symmetric(14.0, 12.0))
            .show(ui, |ui| {
                ui.horizontal_top(|ui| {
                    ui.spacing_mut().item_spacing.x = gap;
                    ui.allocate_ui_with_layout(
                        egui::vec2(left_w, inner_h),
                        egui::Layout::top_down(egui::Align::LEFT),
                        |ui| {
                            render_editor_pane(ui, spec, view, inner_h, now, &mut interacted);
                        },
                    );
                    ui.allocate_ui_with_layout(
                        egui::vec2(right_w, inner_h),
                        egui::Layout::top_down(egui::Align::LEFT),
                        |ui| {
                            egui::ScrollArea::vertical()
                                .id_salt(ui.id().with("sp_right_scroll"))
                                .auto_shrink([false, false])
                                .show(ui, |ui| {
                                    render_simulator_pane(ui, spec, view, rec.as_ref(), &slice, &mne, now, &mut interacted);
                                });
                        },
                    );
                });
            });
    } else {
        egui::ScrollArea::vertical()
            .id_salt(ui.id().with("script_preview_wb_scroll"))
            .auto_shrink([false, false])
            .show(ui, |ui| {
                egui::Frame::none()
                    .inner_margin(egui::Margin::symmetric(14.0, 12.0))
                    .show(ui, |ui| {
                        render_editor_pane(ui, spec, view, 500.0, now, &mut interacted);
                        ui.add_space(12.0);
                        render_simulator_pane(ui, spec, view, rec.as_ref(), &slice, &mne, now, &mut interacted);
                    });
            });
    }

    interacted
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn kmeans_2d_partitions_and_scores_cleanly() {
        let (labels, centroids, sil) = kmeans_2d(PCA_CLOUD, 3);
        assert_eq!(labels.len(), PCA_CLOUD.len());
        assert_eq!(centroids.len(), 3);
        assert!(labels.iter().all(|&l| l < 3));
        assert!(sil > 0.35, "expected clear cluster separation, got silhouette={sil}");
    }

    #[test]
    fn mne_filter_attenuates_drift_and_mains_noise() {
        let slice = build_sample_eeg_slice();
        let res = compute_mne_preview(&slice, 1.0, 40.0, 50, true);
        assert_eq!(res.cleaned.len(), slice.raw.len());
        assert!(res.rms_before > 0.0 && res.rms_after.is_finite());
        assert!(res.rms_after < res.rms_before, "expected filtering to reduce drift/mains RMS");
    }

    #[test]
    fn burst_detector_runs_on_signal_slice() {
        let slice = build_sample_eeg_slice();
        let (_, hits_lo) = detect_rms_bursts(&slice.raw[0], slice.sfreq, 1.1, 0.8);
        let (_, hits_mid) = detect_rms_bursts(&slice.raw[0], slice.sfreq, 2.0, 0.8);
        let (_, hits_hi) = detect_rms_bursts(&slice.raw[0], slice.sfreq, 4.5, 0.8);
        assert!(hits_lo.len() >= hits_mid.len());
        assert!(hits_mid.len() >= hits_hi.len());
    }

    #[test]
    fn paint_all_tabs_and_render_workbench_without_panic() {
        let ctx = egui::Context::default();
        theme::install_fonts(&ctx);
        let mut view = ScriptPreviewView::new(None);

        for width in [1100.0f32, 520.0f32] {
            let mut raw = egui::RawInput::default();
            raw.screen_rect = Some(egui::Rect::from_min_size(egui::pos2(0.0, 0.0), egui::vec2(width, 800.0)));
            let _ = ctx.run(raw, |ctx| {
                egui::CentralPanel::default().show(ctx, |ui| {
                    for idx in 0..PREVIEW_SCRIPTS.len() {
                        view.active_idx = idx;
                        render(ui, &mut view, &[]);
                    }
                });
            });
        }
    }
}
