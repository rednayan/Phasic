//! Phasic Full Conformance & Real-Human EEG Benchmark Suite (`bench_neuro`).
//!
//! Exercises **all 16 core neuroscience, DSP, cleaning, and BCI algorithms** in
//! Phasic on real open-access human PhysioNet EDF+ recordings (fetched via
//! `python3 scripts/fetch_validation_data.py`), prints a human-readable summary,
//! and writes structured arrays/metrics to JSON (`--json <path>`) for
//! sample-by-sample conformance verification against **MNE-Python, SciPy,
//! `pyRiemann`, and `specparam`** in `scripts/validate_neuro_suite.py`.
//!
//! Usage:
//!   cargo run --release --example bench_neuro
//!   cargo run --release --example bench_neuro -- --json /tmp/phasic_bench.json

use std::path::{Path, PathBuf};
use std::time::Instant;

use phasic::asr::{
    calibrate_with_metric, clean_streaming, process as asr_process, AsrMetric, AsrParams,
};
use phasic::bci::{
    binomial_p_value, cross_validate, BciAlignKind, BciDecoder, BciDecoderKind, Echt, EchtConfig,
    EuclideanAligner, RiemannProcrustes,
};
use phasic::dsp::autoreject::{autoreject, AutorejectConfig};
use phasic::dsp::multitaper::{multitaper_segmented, MultitaperWeighting};
use phasic::dsp::normalize::{self, Normalize};
use phasic::dsp::resample;
use phasic::dsp::specparam::{self, AperiodicMode, SpecParamConfig};
use phasic::dsp::spectrum::welch;
use phasic::dsp::superlet::{superlet_transform, SuperletConfig};
use phasic::dsp::zapline::{zapline_clean, ZapLineConfig};
use phasic::dsp::{epoch, FilterChain, FilterKind, FilterSpec};
use phasic::ica::fastica::{fit as fastica_fit, IcaOpts};
use phasic::interp::detect::{detect as detect_bad, suggested_bad, DetectInput};
use phasic::interp::{positions_for, InterpSpec};
use phasic::io::bdf::BdfReader;
use phasic::io::writer as io_writer;
use phasic::io::xdf as io_xdf;
use phasic::io::{Annotation, ExportChannel, ExportData, SignalSource};
use phasic::linalg::cov_lwf;
use phasic::montage::MontageSpec;
use phasic::signal::{ChannelKind, ChannelMeta};

fn clean_ch_name(name: &str) -> String {
    name.trim().trim_end_matches('.').to_string()
}

fn find_channel(names: &[String], candidates: &[&str]) -> Option<usize> {
    for &cand in candidates {
        if let Some(idx) = names.iter().position(|n| n.eq_ignore_ascii_case(cand)) {
            return Some(idx);
        }
    }
    None
}

/// True when source channel `i` is scalp EEG, honouring the EDF/BDF file's
/// resolved channel metadata (`resolve_file` with physical `"µV"` unit!).
fn eeg_mask(src: &BdfReader, names: &[String]) -> Vec<bool> {
    if let Some(meta) = src.channel_meta() {
        if meta.len() == names.len() {
            return meta.iter().map(|m| m.kind == ChannelKind::Eeg).collect();
        }
    }
    names.iter()
        .map(|nm| ChannelMeta::resolve_file(nm, "uV").kind == ChannelKind::Eeg)
        .collect()
}

fn load_and_filter(
    src: &BdfReader,
    specs: &[FilterSpec],
    car: bool,
) -> (Vec<String>, Vec<bool>, Vec<Vec<f64>>, f64) {
    let fs = src.sfreq() as f64;
    let n = src.n_samples();
    let names: Vec<String> = src.channel_names().iter().map(|s| clean_ch_name(s)).collect();
    let is_eeg = eeg_mask(src, &names);
    let raw = src.read_raw(0, n);
    let mut data: Vec<Vec<f64>> = raw
        .into_iter()
        .map(|ch| ch.into_iter().map(|v| v as f64).collect())
        .collect();

    if car {
        let eeg_idx: Vec<usize> = is_eeg.iter().enumerate()
            .filter(|&(_, &ok)| ok)
            .map(|(i, _)| i)
            .collect();
        if eeg_idx.len() >= 2 {
            let inv = 1.0 / eeg_idx.len() as f64;
            let mut mean = vec![0.0f64; n];
            for &ci in &eeg_idx {
                for (m, &v) in mean.iter_mut().zip(&data[ci]) {
                    *m += v;
                }
            }
            for m in &mut mean { *m *= inv; }
            for &ci in &eeg_idx {
                for (v, &m) in data[ci].iter_mut().zip(&mean) {
                    *v -= m;
                }
            }
        }
    }

    if !specs.is_empty() {
        let chain = FilterChain::design(specs, fs as f32);
        for ch in &mut data {
            chain.apply_zero_phase(ch);
        }
    }
    (names, is_eeg, data, fs)
}

fn pick_eeg_channels(is_eeg: &[bool], max_ch: usize) -> Vec<usize> {
    let eeg: Vec<usize> = is_eeg.iter().enumerate()
        .filter(|&(_, &ok)| ok)
        .map(|(i, _)| i)
        .collect();
    let pool = if eeg.len() >= 2 { eeg } else { (0..is_eeg.len()).collect() };
    if pool.len() <= max_ch {
        pool
    } else {
        (0..max_ch).map(|k| pool[k * pool.len() / max_ch]).collect()
    }
}

fn slice_epochs(
    data: &[Vec<f64>],
    picked: &[usize],
    fs: f64,
    events: &[(usize, f64)],
    pre_s: f64,
    post_s: f64,
    decim: usize,
) -> (Vec<Vec<Vec<f64>>>, Vec<usize>) {
    let n_samp = data[0].len();
    let step = decim.max(1);
    let len_raw = ((post_s - pre_s) * fs).round() as usize;
    let mut trials = Vec::new();
    let mut labels = Vec::new();
    for &(cls, onset) in events {
        let i0_f = ((onset + pre_s) * fs).round();
        if i0_f < 0.0 { continue; }
        let i0 = i0_f as usize;
        let i1 = i0 + len_raw;
        if i1 > n_samp { continue; }
        let ep: Vec<Vec<f64>> = picked.iter().map(|&ci| {
            let row = &data[ci][i0..i1];
            if step == 1 {
                row.to_vec()
            } else {
                row.iter().step_by(step).copied().collect()
            }
        }).collect();
        trials.push(ep);
        labels.push(cls);
    }
    (trials, labels)
}

/// Extract Target vs Standard flash events from a PhysioNet `erpbci` recording's
/// native EDF+ annotations (reading `#Tgt<CHAR>_...` automatically!).
fn erpbci_target_events(src: &BdfReader) -> Vec<(usize, f64)> {
    let anns = src.annotations();
    let tgt_char = anns.iter()
        .find_map(|a| a.text.strip_prefix("#Tgt").and_then(|rest| rest.chars().next()))
        .unwrap_or('I');
    anns.iter().filter_map(|a| {
        let txt = a.text.trim();
        if txt.is_empty() || txt.starts_with('#') { return None; }
        let cls = if txt.contains(tgt_char) { 1 } else { 0 };
        Some((cls, a.onset_s))
    }).collect()
}

fn pearson_r(a: &[f64], b: &[f64]) -> f64 {
    let n = a.len().min(b.len());
    if n < 2 { return 0.0; }
    let ma = a[..n].iter().sum::<f64>() / n as f64;
    let mb = b[..n].iter().sum::<f64>() / n as f64;
    let mut num = 0.0;
    let mut da = 0.0;
    let mut db = 0.0;
    for i in 0..n {
        let xa = a[i] - ma;
        let xb = b[i] - mb;
        num += xa * xb;
        da += xa * xa;
        db += xb * xb;
    }
    let den = (da * db).sqrt();
    if den > 1e-18 { num / den } else { 0.0 }
}

fn variance(x: &[f64]) -> f64 {
    if x.len() < 2 { return 0.0; }
    let m = x.iter().sum::<f64>() / x.len() as f64;
    x.iter().map(|&v| (v - m) * (v - m)).sum::<f64>() / x.len() as f64
}

fn main() -> anyhow::Result<()> {
    let mut json_out: Option<PathBuf> = None;
    let mut args = std::env::args().skip(1);
    while let Some(a) = args.next() {
        if a == "--json" {
            json_out = args.next().map(PathBuf::from);
        }
    }

    let root = Path::new(env!("CARGO_MANIFEST_DIR"));
    let p300_runs = [
        root.join("test_files/real-p300/sub-03/eeg/sub-03_task-P300_eeg.edf"),
        root.join("test_files/validation/erpbci_s03_rc03.edf"),
        root.join("test_files/validation/erpbci_s03_rc04.edf"),
    ];
    let alpha_edf = root.join("test_files/validation/eegmmidb_S001R02_alpha.edf");
    let mi1_edf   = root.join("test_files/validation/eegmmidb_S001R04_mi.edf");
    let mi2_edf   = root.join("test_files/validation/eegmmidb_S001R08_mi2.edf");
    let s2_mi1    = root.join("test_files/validation/eegmmidb_S002R04_mi.edf");
    let s2_mi2    = root.join("test_files/validation/eegmmidb_S002R08_mi2.edf");
    let xdf_path  = root.join("test_files/xdf-multistream.xdf");

    let mut report = serde_json::Map::new();

    println!("════════════════════════════════════════════════════════════════════════════════");
    println!("  Phasic 16-Feature Real-Human EEG Conformance & Benchmark Suite (Pure Rust)");
    println!("════════════════════════════════════════════════════════════════════════════════");

    // ═══════════════════════════════════════════════════════════════════════════
    // PILLARS 1–3 & 5a: eegmmidb S001R02 (64ch 160 Hz Real Human Eyes-Closed EEG)
    //   [1] Band-pass filter   [2] Notch 60 Hz     [4] CAR Montage
    //   [5] CSD Laplacian      [6] Bad-ch Spline   [7] Welch PSD
    //   [8] Multitaper DPSS    [9] FOOOF/specparam [10] Adaptive Superlets
    //   [11] ZapLine-plus      [15] ecHT Phase Tracker
    // ═══════════════════════════════════════════════════════════════════════════
    if alpha_edf.exists() {
        let src = BdfReader::open(&alpha_edf)?;
        let (names, is_eeg, data, fs) = load_and_filter(&src, &[], false);
        let oz = find_channel(&names, &["Oz", "O1", "O2", "POz"]).unwrap_or(0);
        let cz = find_channel(&names, &["Cz", "C3", "C4"]).unwrap_or(0);
        let oz_name = &names[oz];
        let cz_name = &names[cz];

        // [1] Zero-phase Band-pass (1–40 Hz, order 4) on Oz
        let bp_chain = FilterChain::design(
            &[FilterSpec { kind: FilterKind::BandPass { low_hz: 1.0, high_hz: 40.0, order: 4 }, enabled: true }],
            fs as f32,
        );
        let mut bp_oz = data[oz].clone();
        let t0 = Instant::now();
        bp_chain.apply_zero_phase(&mut bp_oz);
        let bp_ms = t0.elapsed().as_secs_f64() * 1000.0;

        // [2] Zero-phase Biquad Notch (60 Hz, Q = 30) on Oz
        let notch_chain = FilterChain::design(
            &[FilterSpec { kind: FilterKind::Notch { freq_hz: 60.0, q: 30.0 }, enabled: true }],
            fs as f32,
        );
        let mut notch_oz = data[oz].clone();
        let t0 = Instant::now();
        notch_chain.apply_zero_phase(&mut notch_oz);
        let notch_ms = t0.elapsed().as_secs_f64() * 1000.0;

        // [4] Common Average Reference (CAR) on all 64 EEG channels
        let car_plan = MontageSpec::Average.compile_full(&names, Some(&is_eeg), None);
        let slice_len = 800.min(data[0].len()); // 5.0 s slice for exact sample-wise oracle diff
        let car_oz: Vec<f64> = (0..slice_len).map(|t| {
            car_plan[oz].terms.iter().map(|&(i, w)| (w as f64) * data[i][t]).sum()
        }).collect();

        // [5] Surface Laplacian / CSD (Perrin 1989) on all 64 EEG channels
        let positions = positions_for(&names, None);
        let csd_spec = MontageSpec::Csd {
            lambda: 1e-5, stiffness: 4, n_legendre: 50, head_radius: 0.085,
        };
        let t0 = Instant::now();
        let csd_plan = csd_spec.compile_full(&names, Some(&is_eeg), Some(&positions));
        let csd_ms = t0.elapsed().as_secs_f64() * 1000.0;
        let csd_oz: Vec<f64> = (0..slice_len).map(|t| {
            csd_plan[oz].terms.iter().map(|&(i, w)| (w as f64) * data[i][t]).sum()
        }).collect();
        let mut max_ref_diff = 0.0f64;
        for (ci, row) in csd_plan.iter().enumerate() {
            if !is_eeg[ci] || positions[ci].is_none() { continue; }
            let mut v0 = 0.0f64;
            let mut v1 = 0.0f64;
            for &(src_i, w) in &row.terms {
                v0 += (w as f64) * data[src_i][200];
                v1 += (w as f64) * (data[src_i][200] + 100.0);
            }
            max_ref_diff = max_ref_diff.max((v0 - v1).abs());
        }

        // [6] Bad-channel Spherical-Spline Interpolation: mask Cz, reconstruct from 63 others
        let interp_plan = InterpSpec { bad: vec![cz] }.compile(&names, &positions);
        let interp_cz: Vec<f64> = (0..slice_len).map(|t| {
            interp_plan[cz].terms.iter().map(|&(i, w)| (w as f64) * data[i][t]).sum()
        }).collect();
        let interp_vs_true_r = pearson_r(&interp_cz, &data[cz][..slice_len]);

        // [7] Welch PSD (2 s Hann, 50% overlap) on Oz
        let t0 = Instant::now();
        let w_psd = welch(&data[oz], fs, (2.0 * fs) as usize, fs as usize);
        let welch_ms = t0.elapsed().as_secs_f64() * 1000.0;

        // [8] Multitaper DPSS PSD (4 s windows, NW=3.0, adaptive) on Oz
        let seg_len = (4.0 * fs) as usize;
        let t0 = Instant::now();
        let mt_psd = multitaper_segmented(
            &data[oz], fs, seg_len, seg_len / 2, 3.0, MultitaperWeighting::Adaptive,
        );
        let mt_ms = t0.elapsed().as_secs_f64() * 1000.0;
        let (alpha_f, alpha_p) = mt_psd.freqs.iter().zip(&mt_psd.psd)
            .filter(|&(&f, _)| (7.0..=14.0).contains(&f))
            .max_by(|a, b| a.1.total_cmp(b.1))
            .map(|(&f, &p)| (f, p))
            .unwrap_or((0.0, 0.0));

        // [9] FOOOF / specparam (1–45 Hz, Fixed) on Oz Multitaper PSD
        let cfg = SpecParamConfig {
            freq_range: (1.0, 45.0),
            aperiodic_mode: AperiodicMode::Fixed,
            ..Default::default()
        };
        let t0 = Instant::now();
        let fit = specparam::fit(&mt_psd, &cfg).expect("specparam fit");
        let fooof_ms = t0.elapsed().as_secs_f64() * 1000.0;
        let top_peak = fit.peaks.iter()
            .filter(|p| (7.0..=14.0).contains(&p.cf_hz))
            .max_by(|a, b| a.pw_log10.total_cmp(&b.pw_log10))
            .or_else(|| fit.peaks.first());

        // [10] Adaptive Fractional Superlets on 10 s of Oz (4–30 Hz, 1 Hz grid)
        //      Output layout is time-major: `out[t * n_freqs + fi]`.
        let sl_len = (10.0 * fs) as usize;
        let sl_freqs: Vec<f64> = (4..=30).map(|f| f as f64).collect();
        let n_sl_f = sl_freqs.len();
        let t0 = Instant::now();
        let sl_grid = superlet_transform(&data[oz][..sl_len], fs, &sl_freqs, &SuperletConfig::default());
        let sl_ms = t0.elapsed().as_secs_f64() * 1000.0;
        // Mean 8–12 Hz alpha power envelope over time (indices 4..=8 in 4..=30 Hz).
        let mut sl_alpha_env = vec![0.0f64; sl_len];
        for t in 0..sl_len {
            let base = t * n_sl_f;
            let mut sum = 0.0;
            for fi in 4..=8 {
                sum += sl_grid[base + fi];
            }
            sl_alpha_env[t] = sum / 5.0;
        }
        // Downsample 4× to keep JSON tiny (400 pts over 10 s).
        let sl_alpha_env_ds: Vec<f64> = sl_alpha_env.iter().step_by(4).copied().collect();

        // [11] ZapLine-plus: inject realistic spatially structured 60 Hz mains (50 µV) into real
        //      16-ch EEG, verify ≥25 dB line suppression AND <0.3 dB alpha preservation!
        let zl_ch = pick_eeg_channels(&is_eeg, 16);
        let zl_len = (20.0 * fs) as usize;
        let mut zl_in: Vec<Vec<f64>> = zl_ch.iter().enumerate().map(|(k, &ci)| {
            let gain = 50.0 + 4.0 * (k as f64); // realistic unshielded 60 Hz hum
            (0..zl_len).map(|t| {
                let phase = 2.0 * std::f64::consts::PI * 60.0 * (t as f64) / fs;
                data[ci][t] + gain * phase.sin()
            }).collect()
        }).collect();
        let pre_p60 = welch(&zl_in[0], fs, 320, 160).band_power(59.0, 61.0);
        let pre_pal = welch(&zl_in[0], fs, 320, 160).band_power(8.0, 12.5);
        let t0 = Instant::now();
        let (zl_out, zl_rep) = zapline_clean(&zl_in, fs, &ZapLineConfig {
            line_hz: 60.0, n_remove: None, chunk_s: None, ..Default::default()
        });
        let zl_ms = t0.elapsed().as_secs_f64() * 1000.0;
        let post_p60 = welch(&zl_out[0], fs, 320, 160).band_power(59.0, 61.0);
        let post_pal = welch(&zl_out[0], fs, 320, 160).band_power(8.0, 12.5);
        let zl_line_drop_db = 10.0 * (pre_p60.max(1e-12) / post_p60.max(1e-12)).log10();
        let zl_alpha_shift_db = (10.0 * (post_pal.max(1e-12) / pre_pal.max(1e-12)).log10()).abs();
        zl_in.clear();

        // [15] ecHT causal phase & envelope on Oz (8–12.5 Hz) over interior 5 s slice
        let mut echt = Echt::new(fs, EchtConfig {
            win_len: 256, low_hz: 8.0, high_hz: 12.5, order: 2,
        }).expect("echt");
        let echt_start = 480usize; // 3.0 s into recording (well inside interior)
        let echt_end   = 1280usize; // 8.0 s
        let mut echt_amp = Vec::with_capacity(echt_end - echt_start);
        let mut echt_phase = Vec::with_capacity(echt_end - echt_start);
        let t0 = Instant::now();
        for end in echt_start..echt_end {
            let s = echt.process_window(&data[oz][end - 256..end]).expect("echt sample");
            echt_amp.push(s.amplitude);
            echt_phase.push(s.phase_rad);
        }
        let echt_ms = t0.elapsed().as_secs_f64() * 1000.0;

        // [24] Causal chunked streaming filter (FilterState in ~20 ms / 3-sample chunks)
        let mut causal_whole = data[oz].clone();
        let mut st_whole = bp_chain.stream_state();
        st_whole.process(&bp_chain, &mut causal_whole);
        let mut causal_chunked = data[oz].clone();
        let mut st_chunk = bp_chain.stream_state();
        for chunk in causal_chunked.chunks_mut(3) {
            st_chunk.process(&bp_chain, chunk);
        }
        let causal_chunk_diff = causal_whole.iter().zip(&causal_chunked)
            .map(|(&a, &b)| (a - b).abs())
            .fold(0.0f64, f64::max);

        // [26 & 27] Normalization: Z-score & Robust IQR on Oz (unclamped for exact SciPy/sklearn parity)
        let mut z_oz: Vec<f32> = data[oz].iter().map(|&v| v as f32).collect();
        normalize::apply(&mut z_oz, Normalize::ZScore, f32::INFINITY);
        let mut iqr_oz: Vec<f32> = data[oz].iter().map(|&v| v as f32).collect();
        normalize::apply(&mut iqr_oz, Normalize::Robust, f32::INFINITY);

        // [28] 4-Criterion Bad-Channel Auto-Detection on real 64-ch EEG + 3 injected faults
        let c3 = find_channel(&names, &["C3"]).unwrap_or(1);
        let f4 = find_channel(&names, &["F4"]).unwrap_or(2);
        let p3 = find_channel(&names, &["P3"]).unwrap_or(3);
        let det_len = (20.0 * fs) as usize;
        let mut det_data: Vec<Vec<f64>> = data.iter().map(|ch| {
            let mut v = ch[..det_len].to_vec();
            bp_chain.apply_zero_phase(&mut v);
            v
        }).collect();
        // Inject 3 textbook hardware faults on C3 (flat), F4 (railed/popping), P3 (heavy 60 Hz hum)
        for v in &mut det_data[c3] { *v = 0.0; }
        for (t, v) in det_data[f4].iter_mut().enumerate() {
            *v += 5000.0 * ((t as f64) * 0.17).sin();
        }
        for (t, v) in det_data[p3].iter_mut().enumerate() {
            let ph = 2.0 * std::f64::consts::PI * 60.0 * (t as f64) / fs;
            *v += 600.0 * ph.sin();
        }
        let det_metrics = detect_bad(&DetectInput {
            names: &names,
            data: &det_data,
            fs,
            positions: &positions,
            line_hz: 60.0,
            eligible: Some(&is_eeg),
            window_lens: &[],
        });
        let bad_found = suggested_bad(&det_metrics);
        let injected = [c3, f4, p3];
        let tp_bad = injected.iter().filter(|&&i| bad_found.contains(&i)).count();

        // [21 & 22] Export Round-Trip: write 8 real filtered channels + annotations to BDF & BrainVision (.vhdr)
        let exp_ch_idx = pick_eeg_channels(&is_eeg, 8);
        let exp_len = (10.0 * fs) as usize;
        let exp_channels: Vec<ExportChannel> = exp_ch_idx.iter().map(|&ci| {
            let mut ch_f = data[ci][..exp_len].to_vec();
            bp_chain.apply_zero_phase(&mut ch_f);
            ExportChannel {
                name: names[ci].clone(),
                unit: "uV".to_string(),
                kind: ChannelKind::Eeg,
                samples: ch_f.into_iter().map(|v| v as f32).collect(),
                bdf: None,
            }
        }).collect();
        let exp_data = ExportData {
            channels: exp_channels,
            sfreq: fs as f32,
            samples_per_record: fs as usize,
            record_duration_s: 1.0,
            start: None,
            n_samples: exp_len,
        };
        let exp_anns = vec![
            Annotation { onset_s: 2.0, duration_s: 0.5, text: "StimA".into() },
            Annotation { onset_s: 6.5, duration_s: 0.0, text: "StimB".into() },
        ];
        let rt_bdf = std::env::temp_dir().join("phasic_conformance_rt.bdf");
        let rt_vhdr = std::env::temp_dir().join("phasic_conformance_rt.vhdr");
        io_writer::write(&rt_bdf, &exp_data, &exp_anns)?;
        io_writer::write(&rt_vhdr, &exp_data, &exp_anns)?;

        println!("  [21] BDF Export RT     : wrote {} (8 ch × 10 s + 2 markers)", rt_bdf.display());
        println!("  [22] BrainVision RT    : wrote {} (8 ch × 10 s + 2 markers)", rt_vhdr.display());
        println!("  [24] Causal Chunked BP : max(chunked − whole) = {causal_chunk_diff:.2e}");
        println!("  [28] Bad-Ch AutoDetect : caught {tp_bad}/3 injected faults (total flagged = {})", bad_found.len());

        println!("\n[Pillar 1–3 & 5a] Real Human Eyes-Closed Alpha — eegmmidb S001R02 ({} ch @ {:.0} Hz)", names.len(), fs);
        println!("  [1]  Band-pass 1–40 Hz : {bp_ms:.1} ms");
        println!("  [2]  Notch 60 Hz Q=30  : {notch_ms:.1} ms");
        println!("  [4]  CAR Montage       : 64 ch");
        println!("  [5]  CSD Laplacian     : ref-invariance err = {max_ref_diff:.2e} [{csd_ms:.1} ms]");
        println!("  [6]  Spline Interp ({cz_name}): recon vs real {cz_name} r = {interp_vs_true_r:.4}");
        println!("  [7]  Welch PSD ({oz_name})   : {} bins [{welch_ms:.1} ms]", w_psd.freqs.len());
        println!("  [8]  Multitaper ({oz_name})  : peak = {alpha_f:.2} Hz (P = {alpha_p:.1} µV²/Hz) [{mt_ms:.1} ms]");
        if let Some(pk) = top_peak {
            println!(
                "  [9]  FOOOF/specparam   : χ = {:.3}, R² = {:.4}, α = {:.2} Hz (+{:.1} dB) [{fooof_ms:.1} ms]",
                fit.aperiodic.exponent, fit.r_squared, pk.cf_hz, pk.pw_db()
            );
        }
        println!("  [10] Superlets (ASLT)  : 27 freqs × 10 s [{sl_ms:.1} ms]");
        println!(
            "  [11] ZapLine-plus 60Hz : -{zl_line_drop_db:.1} dB line drop ({:?} comp removed), α shift = {zl_alpha_shift_db:.3} dB [{zl_ms:.1} ms]",
            zl_rep.removed_components
        );
        println!("  [15] ecHT (8–12.5 Hz)  : 800 causal steps [{echt_ms:.1} ms]");

        report.insert("dsp_alpha".into(), serde_json::json!({
            "oz_name": oz_name,
            "cz_name": cz_name,
            "ch_names": names,
            "ch_pos3": positions,
            "sfreq": fs,
            "n_samples": data[0].len(),
            "slice_len": slice_len,
            "raw_oz_slice": &data[oz][..slice_len],
            "bp_oz_slice": &bp_oz[320..320 + slice_len],
            "causal_bp_oz_slice": &causal_chunked[320..320 + slice_len],
            "causal_chunk_diff": causal_chunk_diff,
            "notch_oz_slice": &notch_oz[320..320 + slice_len],
            "car_oz_slice": car_oz,
            "csd_oz_slice": csd_oz,
            "csd_ref_invariance_err": max_ref_diff,
            "interp_cz_slice": interp_cz,
            "interp_vs_true_r": interp_vs_true_r,
            "welch_freqs": w_psd.freqs,
            "welch_psd": w_psd.psd,
            "mt_freqs": mt_psd.freqs,
            "mt_psd": mt_psd.psd,
            "multitaper_alpha_peak_hz": alpha_f,
            "fooof_exponent": fit.aperiodic.exponent,
            "fooof_offset": fit.aperiodic.offset,
            "fooof_r2": fit.r_squared,
            "fooof_alpha_cf_hz": top_peak.map(|p| p.cf_hz),
            "superlet_alpha_env_ds": sl_alpha_env_ds,
            "zapline_drop_db": zl_line_drop_db,
            "zapline_alpha_shift_db": zl_alpha_shift_db,
            "zapline_removed": zl_rep.removed_components,
            "echt_start": echt_start,
            "echt_end": echt_end,
            "echt_amp": echt_amp,
            "echt_phase": echt_phase,
            "norm_zscore_slice": &z_oz[..slice_len],
            "norm_iqr_slice": &iqr_oz[..slice_len],
            "bad_detect_tp": tp_bad,
            "bad_detect_total": bad_found.len(),
            "rt_bdf_path": rt_bdf.to_string_lossy(),
            "rt_vhdr_path": rt_vhdr.to_string_lossy(),
            "rt_ch0_samples": &exp_data.channels[0].samples[..slice_len],
        }));
    }

    // ═══════════════════════════════════════════════════════════════════════════
    // PILLAR 1c, 4 & 5b: PhysioNet erpbci s03 (3 runs: rc02, rc03, rc04, 64ch 2048 Hz)
    //   [3]  Polyphase Resampling (2048 → 256 Hz)
    //   [12] FastICA (isolates real human eye blinks on Fp1/AF7!)
    //   [13] ASR & Riemannian rASR (real EEG + injected high-amplitude burst)
    //   [14] ERP Averaging + GFP + Autoreject (real P300 + single-ch pop repair)
    //   [16a] P300 Oddball BCI: MDM, TSM+LDA, xDAWN+RG (60 Target / 300 Standard)
    // ═══════════════════════════════════════════════════════════════════════════
    if p300_runs[0].exists() {
        let src0 = BdfReader::open(&p300_runs[0])?;
        let (names0, is_eeg0, raw0, fs0) = load_and_filter(&src0, &[], false);
        let fp1 = find_channel(&names0, &["Fp1", "AF7", "Fpz"]).unwrap_or(0);
        let oz0 = find_channel(&names0, &["Oz", "O1", "O2", "Pz"]).unwrap_or(0);

        // [3] Polyphase Kaiser Resampling: 2048 Hz → 256 Hz on 5 s of Oz
        let rs_in_len = (5.0 * fs0) as usize;
        let t0 = Instant::now();
        let rs_out = resample(&raw0[oz0][..rs_in_len], fs0, 256.0);
        let rs_ms = t0.elapsed().as_secs_f64() * 1000.0;

        // [12] FastICA on 16 channels (0.5–40 Hz CAR, downsampled 8× to 256 Hz) of rc02
        //      rc02 has prominent real human frontal eye blinks on Fp1/AF7!
        let ica_specs = [FilterSpec {
            kind: FilterKind::BandPass { low_hz: 1.0, high_hz: 40.0, order: 4 },
            enabled: true,
        }];
        let (_, _, filt_ica, _) = load_and_filter(&src0, &ica_specs, true);
        let mut ica_ch = pick_eeg_channels(&is_eeg0, 16);
        if !ica_ch.contains(&fp1) { ica_ch[0] = fp1; }
        if !ica_ch.contains(&oz0) { ica_ch[1] = oz0; }
        let fp1_pos = ica_ch.iter().position(|&c| c == fp1).unwrap();
        let oz0_pos = ica_ch.iter().position(|&c| c == oz0).unwrap();
        let ica_data: Vec<Vec<f64>> = ica_ch.iter()
            .map(|&ci| filt_ica[ci].iter().step_by(8).copied().collect())
            .collect();
        let t0 = Instant::now();
        let ica_fit = fastica_fit(&ica_data, IcaOpts::default()).expect("fastica fit");
        let ica_ms = t0.elapsed().as_secs_f64() * 1000.0;
        let n_t_ica = ica_data[0].len();
        let n_c_ica = ica_data.len();
        // Find IC most correlated with Fp1 (frontal eye-blink component)
        let mut best_ic = 0usize;
        let mut best_r = 0.0f64;
        let mut acts = vec![vec![0.0f64; n_t_ica]; n_c_ica];
        for ic in 0..n_c_ica {
            for c in 0..n_c_ica {
                let w = ica_fit.unmixing[ic][c];
                for t in 0..n_t_ica {
                    acts[ic][t] += w * ica_data[c][t];
                }
            }
            let r = pearson_r(&acts[ic], &ica_data[fp1_pos]).abs();
            if r > best_r {
                best_r = r;
                best_ic = ic;
            }
        }
        // Project out the blink IC: X_clean = X − a_best · s_best
        let fp1_clean: Vec<f64> = (0..n_t_ica)
            .map(|t| ica_data[fp1_pos][t] - ica_fit.mixing[fp1_pos][best_ic] * acts[best_ic][t])
            .collect();
        let oz_clean: Vec<f64> = (0..n_t_ica)
            .map(|t| ica_data[oz0_pos][t] - ica_fit.mixing[oz0_pos][best_ic] * acts[best_ic][t])
            .collect();
        let ica_fp1_var_red = 1.0 - variance(&fp1_clean) / variance(&ica_data[fp1_pos]).max(1e-12);
        let ica_oz_keep_r = pearson_r(&oz_clean, &ica_data[oz0_pos]);

        // [13] ASR & Riemannian rASR on real 16-ch EEG (256 Hz) with realistic 120 µV artifact burst
        let fs_asr = 256.0;
        let asr_base = ica_data.clone(); // 31 s @ 256 Hz = ~7936 samples
        let cal_end = (12.0 * fs_asr) as usize;
        let burst_a = (18.0 * fs_asr) as usize;
        let burst_b = (21.0 * fs_asr) as usize;
        let mut asr_corrupt = asr_base.clone();
        for c in 0..4 {
            for t in burst_a..burst_b {
                let s = (2.0 * std::f64::consts::PI * 11.0 * (t as f64) / fs_asr).sin();
                asr_corrupt[c][t] += 140.0 * s;
            }
        }
        let cal_slice: Vec<Vec<f64>> = asr_base.iter().map(|ch| ch[..cal_end].to_vec()).collect();
        let t0 = Instant::now();
        let st_euc = calibrate_with_metric(&cal_slice, fs_asr, 15.0, AsrMetric::Euclidean).expect("asr euc");
        let cl_euc = asr_process(&st_euc, &asr_corrupt, fs_asr, AsrParams::default());
        let euc_ms = t0.elapsed().as_secs_f64() * 1000.0;

        let t0 = Instant::now();
        let st_rie = calibrate_with_metric(&cal_slice, fs_asr, 15.0, AsrMetric::Riemannian).expect("asr rie");
        let cl_rie = asr_process(&st_rie, &asr_corrupt, fs_asr, AsrParams::default());
        let rie_ms = t0.elapsed().as_secs_f64() * 1000.0;

        let raw_burst_v = variance(&asr_corrupt[0][burst_a..burst_b]);
        let euc_burst_drop = 1.0 - variance(&cl_euc[0][burst_a..burst_b]) / raw_burst_v.max(1e-12);
        let rie_burst_drop = 1.0 - variance(&cl_rie[0][burst_a..burst_b]) / raw_burst_v.max(1e-12);
        let euc_clean_r = pearson_r(&cl_euc[0][256..cal_end - 256], &asr_corrupt[0][256..cal_end - 256]);
        let rie_clean_r = pearson_r(&cl_rie[0][256..cal_end - 256], &asr_corrupt[0][256..cal_end - 256]);

        // [25] Streaming chunked ASR (`clean_streaming`) vs offline batch `asr::process` parity
        let n_asr_ch = asr_corrupt.len();
        let n_asr_t  = asr_corrupt[0].len();
        let cl_stream = clean_streaming(
            &st_rie, n_asr_ch, n_asr_t, fs_asr, AsrParams::default(),
            |i0, i1| asr_corrupt.iter().map(|ch| ch[i0..i1].iter().map(|&v| v as f32).collect()).collect(),
            None,
        );
        let cl_stream_0: Vec<f64> = cl_stream[0].iter().map(|&v| v as f64).collect();
        let asr_stream_vs_batch_r = pearson_r(&cl_stream_0, &cl_rie[0]);
        println!("  [25] Streaming rASR    : chunked vs batch r = {asr_stream_vs_batch_r:.6}");

        // [14] Multi-run P300 Epochs (rc02 + rc03 + rc04 → 60 Target / 300 Standard)
        let p300_specs = [FilterSpec {
            kind: FilterKind::BandPass { low_hz: 0.5, high_hz: 15.0, order: 4 },
            enabled: true,
        }];
        let mut p3_trials: Vec<Vec<Vec<f64>>> = Vec::new();
        let mut p3_labels: Vec<usize> = Vec::new();
        let mut p3_rc02_tgt: Vec<Vec<Vec<f64>>> = Vec::new();
        let mut picked_p3 = Vec::new();
        let mut names_p3 = Vec::new();
        for (ri, path) in p300_runs.iter().enumerate() {
            if !path.exists() { continue; }
            let s = BdfReader::open(path)?;
            let evs = erpbci_target_events(&s);
            let (nms, is_eeg_r, dat, fs_r) = load_and_filter(&s, &p300_specs, true);
            if picked_p3.is_empty() {
                picked_p3 = pick_eeg_channels(&is_eeg_r, 32);
                names_p3 = nms;
            }
            let (tr, lb) = slice_epochs(&dat, &picked_p3, fs_r, &evs, 0.0, 0.8, 16);
            if ri == 0 {
                for (e, &y) in tr.iter().zip(&lb) {
                    if y == 1 { p3_rc02_tgt.push(e.clone()); }
                }
            }
            p3_trials.extend(tr);
            p3_labels.extend(lb);
        }

        let picked_names_p3: Vec<String> = picked_p3.iter().map(|&i| names_p3[i].clone()).collect();
        let pz_pos = find_channel(&picked_names_p3, &["Pz", "CPz", "Cz", "P1"]).unwrap_or(0);
        let n_t_p3 = p3_trials[0][0].len();
        let dt_p3 = 16.0 / fs0;
        let times_p3: Vec<f64> = (0..n_t_p3).map(|k| k as f64 * dt_p3).collect();
        let base_end = (0.1 / dt_p3).round() as usize;

        let erp_rc02 = epoch::average(times_p3.clone(), &picked_names_p3, &p3_rc02_tgt, Some((0, base_end.max(1))));
        let gfp_rc02 = erp_rc02.gfp();

        // Autoreject check on real rc02 Target epochs + 2 single-channel electrode pops + 1 full-cap burst
        let pos_p3 = positions_for(&picked_names_p3, None);
        let mut ar_epochs = p3_rc02_tgt.clone();
        if ar_epochs.len() >= 10 {
            for t in 10..40 { ar_epochs[0][pz_pos][t] += 300.0; } // single-ch pop
            for t in 10..40 { ar_epochs[1][pz_pos][t] -= 280.0; } // single-ch pop
            for c in 0..ar_epochs[2].len() {
                for t in 0..n_t_p3 { ar_epochs[2][c][t] += 400.0 * ((t as f64) * 0.4).sin(); }
            }
        }
        let ar_res = autoreject(&ar_epochs, &pos_p3, &AutorejectConfig::default());
        let erp_dirty = epoch::average(times_p3.clone(), &picked_names_p3, &ar_epochs, Some((0, base_end.max(1))));
        let erp_ar = epoch::average(times_p3.clone(), &picked_names_p3, &ar_res.epochs, Some((0, base_end.max(1))));
        let dirty_rmse = (erp_dirty.channels[pz_pos].mean.iter()
            .zip(&erp_rc02.channels[pz_pos].mean)
            .map(|(&a, &b)| (a - b).powi(2)).sum::<f64>() / n_t_p3 as f64).sqrt();
        let ar_rmse = (erp_ar.channels[pz_pos].mean.iter()
            .zip(&erp_rc02.channels[pz_pos].mean)
            .map(|(&a, &b)| (a - b).powi(2)).sum::<f64>() / n_t_p3 as f64).sqrt();

        let n_tgt = p3_labels.iter().filter(|&&y| y == 1).count();
        let n_std = p3_labels.iter().filter(|&&y| y == 0).count();

        println!("\n[Pillar 1c, 4 & 5b] Real Human P300 — PhysioNet erpbci s03 (3 runs: {n_tgt} Target / {n_std} Standard)");
        println!("  [3]  Resample 2048→256 : {} → {} samples [{rs_ms:.1} ms]", rs_in_len, rs_out.len());
        println!("  [12] FastICA (16 ch)   : blink IC#{best_ic} |r(Fp1)| = {best_r:.3}, Fp1 var -{:.1}%, Oz kept r = {ica_oz_keep_r:.3} [{ica_ms:.1} ms]", ica_fp1_var_red * 100.0);
        println!("  [13] ASR Euclidean     : burst var -{:.1}%, clean r = {euc_clean_r:.4} [{euc_ms:.1} ms]", euc_burst_drop * 100.0);
        println!("  [13] rASR Riemannian   : burst var -{:.1}%, clean r = {rie_clean_r:.4} [{rie_ms:.1} ms]", rie_burst_drop * 100.0);
        println!("  [14] ERP + Autoreject  : repaired={}, rejected={}, Pz RMSE {:.2} → {:.2} µV", ar_res.repaired_epochs, ar_res.dropped_indices.len(), dirty_rmse, ar_rmse);

        let mut p3_bci_json = serde_json::Map::new();
        for (tag, dec, aln) in [
            ("mdm_none",   BciDecoderKind::Mdm,             BciAlignKind::None),
            ("tsm_none",   BciDecoderKind::TangentSpaceLda, BciAlignKind::None),
            ("xdawn_none", BciDecoderKind::XdawnRiemann,    BciAlignKind::None),
            ("xdawn_ea",   BciDecoderKind::XdawnRiemann,    BciAlignKind::Euclidean),
        ] {
            let t0 = Instant::now();
            if let Some(cv) = cross_validate(&p3_trials, &p3_labels, dec, aln, 5) {
                let ms = t0.elapsed().as_secs_f64() * 1000.0;
                let tgt_rec = cv.confusion[1][1] as f64 / n_tgt.max(1) as f64;
                let std_sp  = cv.confusion[0][0] as f64 / n_std.max(1) as f64;
                println!(
                    "  [16] P300 {tag:11}  : acc = {:5.1}%  bal = {:5.1}%  (Tgt {:4.1}%, Std {:4.1}%) [{ms:.0} ms]",
                    cv.accuracy * 100.0, cv.balanced_accuracy * 100.0, tgt_rec * 100.0, std_sp * 100.0
                );
                p3_bci_json.insert(tag.into(), serde_json::json!({
                    "accuracy": cv.accuracy,
                    "balanced_accuracy": cv.balanced_accuracy,
                    "target_recall": tgt_rec,
                    "standard_specificity": std_sp,
                    "ms": ms,
                }));
            }
        }

        report.insert("erpbci".into(), serde_json::json!({
            "oz_name": names0[oz0],
            "pz_name": picked_names_p3[pz_pos],
            "resample_out": rs_out,
            "ica_ch_names": ica_ch.iter().map(|&ci| names0[ci].clone()).collect::<Vec<_>>(),
            "ica_fp1_clean": &fp1_clean[..2048.min(fp1_clean.len())],
            "ica_blink_r": best_r,
            "ica_fp1_var_red": ica_fp1_var_red,
            "ica_oz_keep_r": ica_oz_keep_r,
            "asr_euc_burst_drop": euc_burst_drop,
            "asr_euc_clean_r": euc_clean_r,
            "asr_rie_burst_drop": rie_burst_drop,
            "asr_rie_clean_r": rie_clean_r,
            "asr_stream_vs_batch_r": asr_stream_vs_batch_r,
            "erp_rc02_pz": erp_rc02.channels[pz_pos].mean,
            "erp_rc02_gfp": gfp_rc02,
            "autoreject_repaired": ar_res.repaired_epochs,
            "autoreject_rejected": ar_res.dropped_indices.len(),
            "autoreject_dirty_rmse": dirty_rmse,
            "autoreject_clean_rmse": ar_rmse,
            "n_target": n_tgt,
            "n_standard": n_std,
            "bci": p3_bci_json,
        }));
    }

    // ═══════════════════════════════════════════════════════════════════════════
    // PILLAR 5c: Real Human Motor Imagery (eegmmidb S001R04 + R08, 64ch 160 Hz)
    //   [16b] MDM, TSM+LDA (None / EA / RPA)
    // ═══════════════════════════════════════════════════════════════════════════
    if mi1_edf.exists() {
        let mut all_trials_act = Vec::new();
        let mut all_labels_act = Vec::new();
        let mut all_trials_lr  = Vec::new();
        let mut all_labels_lr  = Vec::new();

        let mi_specs = [FilterSpec {
            kind: FilterKind::BandPass { low_hz: 8.0, high_hz: 30.0, order: 4 },
            enabled: true,
        }];
        let mut mi_paths = vec![mi1_edf];
        if mi2_edf.exists() { mi_paths.push(mi2_edf); }

        for p in &mi_paths {
            let src = BdfReader::open(p)?;
            let anns = src.annotations();
            let (_names, is_eeg_m, data, fs) = load_and_filter(&src, &mi_specs, true);
            let picked = pick_eeg_channels(&is_eeg_m, 32);

            let ev_act: Vec<(usize, f64)> = anns.iter().filter_map(|a| {
                match a.text.trim() {
                    "T0" => Some((0, a.onset_s)),
                    "T1" | "T2" => Some((1, a.onset_s)),
                    _ => None,
                }
            }).collect();
            let (ta, la) = slice_epochs(&data, &picked, fs, &ev_act, 0.5, 3.5, 1);
            all_trials_act.extend(ta);
            all_labels_act.extend(la);

            let ev_lr: Vec<(usize, f64)> = anns.iter().filter_map(|a| {
                match a.text.trim() {
                    "T1" => Some((0, a.onset_s)),
                    "T2" => Some((1, a.onset_s)),
                    _ => None,
                }
            }).collect();
            let (tl, ll) = slice_epochs(&data, &picked, fs, &ev_lr, 0.5, 3.5, 1);
            all_trials_lr.extend(tl);
            all_labels_lr.extend(ll);
        }

        println!(
            "\n[Pillar 5c] Real Human Motor Imagery — eegmmidb S001R04+R08 (Rest/MI n={}, L/R n={})",
            all_trials_act.len(), all_trials_lr.len()
        );
        let mut mi_json = serde_json::Map::new();
        for (task_name, trials, labels) in [
            ("rest_vs_mi", &all_trials_act, &all_labels_act),
            ("left_vs_right", &all_trials_lr, &all_labels_lr),
        ] {
            for (tag, dec, aln) in [
                ("mdm_none", BciDecoderKind::Mdm,             BciAlignKind::None),
                ("tsm_none", BciDecoderKind::TangentSpaceLda, BciAlignKind::None),
                ("tsm_ea",   BciDecoderKind::TangentSpaceLda, BciAlignKind::Euclidean),
                ("tsm_rpa",  BciDecoderKind::TangentSpaceLda, BciAlignKind::RiemannProcrustes),
            ] {
                let t0 = Instant::now();
                if let Some(cv) = cross_validate(trials, labels, dec, aln, 5) {
                    let ms = t0.elapsed().as_secs_f64() * 1000.0;
                    let k_ok = (cv.accuracy * cv.n_trials as f64).round() as usize;
                    let pval = binomial_p_value(k_ok, cv.n_trials, 0.5);
                    println!(
                        "  [16] {task_name:14} {tag:9} : acc = {:5.1}%  bal = {:5.1}%  (p = {pval:.4}) [{ms:.0} ms]",
                        cv.accuracy * 100.0, cv.balanced_accuracy * 100.0
                    );
                    mi_json.insert(format!("{task_name}_{tag}"), serde_json::json!({
                        "accuracy": cv.accuracy,
                        "balanced_accuracy": cv.balanced_accuracy,
                        "p_value": pval,
                        "n_trials": cv.n_trials,
                        "ms": ms,
                    }));
                }
            }
        }
        report.insert("motor_imagery".into(), serde_json::Value::Object(mi_json));

        // [29] Cross-Subject Transfer Learning (Train on S001 → Test on S002): None vs EA vs RPA!
        if s2_mi1.exists() {
            let mut s2_trials_act = Vec::new();
            let mut s2_labels_act = Vec::new();
            let mut s2_paths = vec![s2_mi1];
            if s2_mi2.exists() { s2_paths.push(s2_mi2); }
            for p in &s2_paths {
                let src = BdfReader::open(p)?;
                let anns = src.annotations();
                let (_names, is_eeg_m, data, fs) = load_and_filter(&src, &mi_specs, true);
                let picked = pick_eeg_channels(&is_eeg_m, 32);
                let ev_act: Vec<(usize, f64)> = anns.iter().filter_map(|a| {
                    match a.text.trim() {
                        "T0" => Some((0, a.onset_s)),
                        "T1" | "T2" => Some((1, a.onset_s)),
                        _ => None,
                    }
                }).collect();
                let (ta, la) = slice_epochs(&data, &picked, fs, &ev_act, 0.5, 3.5, 1);
                s2_trials_act.extend(ta);
                s2_labels_act.extend(la);
            }
            let src_covs: Vec<_> = all_trials_act.iter().filter_map(|tr| cov_lwf(tr)).collect();
            let tgt_covs: Vec<_> = s2_trials_act.iter().filter_map(|tr| cov_lwf(tr)).collect();
            let dim = src_covs[0].rows;

            let eval_transfer = |tr_c: &[phasic::linalg::Matrix], te_c: &[phasic::linalg::Matrix], dec: BciDecoderKind| -> f64 {
                let Some(m) = BciDecoder::fit(dec, tr_c, &all_labels_act) else { return 0.5; };
                let mut ok0 = 0usize; let mut tot0 = 0usize;
                let mut ok1 = 0usize; let mut tot1 = 0usize;
                for (c, &y) in te_c.iter().zip(&s2_labels_act) {
                    let pred = m.predict(c).unwrap_or(0);
                    if y == 0 { tot0 += 1; if pred == 0 { ok0 += 1; } }
                    else      { tot1 += 1; if pred == 1 { ok1 += 1; } }
                }
                0.5 * (ok0 as f64 / tot0.max(1) as f64 + ok1 as f64 / tot1.max(1) as f64)
            };

            // None (raw transfer)
            let xfer_none_mdm = eval_transfer(&src_covs, &tgt_covs, BciDecoderKind::Mdm);
            let xfer_none_tsm = eval_transfer(&src_covs, &tgt_covs, BciDecoderKind::TangentSpaceLda);

            // EA (unsupervised per-subject whitening — zero target labels!)
            let mut ea_s = EuclideanAligner::new(dim, None);
            for c in &src_covs { let _ = ea_s.update_cov(c); }
            let mut ea_t = EuclideanAligner::new(dim, None);
            for c in &tgt_covs { let _ = ea_t.update_cov(c); }
            let src_ea: Vec<_> = src_covs.iter().filter_map(|c| ea_s.align_cov(c)).collect();
            let tgt_ea: Vec<_> = tgt_covs.iter().filter_map(|c| ea_t.align_cov(c)).collect();
            let xfer_ea_mdm = eval_transfer(&src_ea, &tgt_ea, BciDecoderKind::Mdm);
            let xfer_ea_tsm = eval_transfer(&src_ea, &tgt_ea, BciDecoderKind::TangentSpaceLda);

            // RPA (unsupervised per-subject recentering + dispersion normalization)
            let rpa_s = RiemannProcrustes::fit(&src_covs, true).expect("rpa src");
            let rpa_t = RiemannProcrustes::fit(&tgt_covs, true).expect("rpa tgt");
            let src_rpa: Vec<_> = src_covs.iter().filter_map(|c| rpa_s.transform(c)).collect();
            let tgt_rpa: Vec<_> = tgt_covs.iter().filter_map(|c| rpa_t.transform(c)).collect();
            let xfer_rpa_mdm = eval_transfer(&src_rpa, &tgt_rpa, BciDecoderKind::Mdm);
            let xfer_rpa_tsm = eval_transfer(&src_rpa, &tgt_rpa, BciDecoderKind::TangentSpaceLda);

            println!("\n[29] Cross-Subject Transfer (Train S001 → Test S002, n={})", s2_labels_act.len());
            println!("    MDM  : None = {:5.1}%  |  EA = {:5.1}%  |  RPA = {:5.1}%",
                xfer_none_mdm * 100.0, xfer_ea_mdm * 100.0, xfer_rpa_mdm * 100.0);
            println!("    TSM  : None = {:5.1}%  |  EA = {:5.1}%  |  RPA = {:5.1}%",
                xfer_none_tsm * 100.0, xfer_ea_tsm * 100.0, xfer_rpa_tsm * 100.0);

            report.insert("cross_subject".into(), serde_json::json!({
                "n_target": s2_labels_act.len(),
                "none_mdm": xfer_none_mdm,
                "none_tsm": xfer_none_tsm,
                "ea_mdm": xfer_ea_mdm,
                "ea_tsm": xfer_ea_tsm,
                "rpa_mdm": xfer_rpa_mdm,
                "rpa_tsm": xfer_rpa_tsm,
            }));
        }
    }

    // [23] XDF 1.0 Multi-Stream Read Parity (samples + marker timestamps vs pyxdf)
    if xdf_path.exists() {
        let infos = io_xdf::scan(&xdf_path)?;
        let wanted: Vec<_> = infos.iter().map(|s| s.id).collect();
        let xdf_file = io_xdf::read(&xdf_path, &wanted)?;
        if let Some(eeg_st) = xdf_file.streams.iter().find(|s| s.stream_type().eq_ignore_ascii_case("EEG"))
            .or_else(|| xdf_file.streams.first())
        {
            let n_take = 512.min(eeg_st.n_samples());
            let ch_raw = eeg_st.read_raw(0, n_take);
            let marker_times: Vec<f64> = xdf_file.markers.iter()
                .map(|m| m.onset_s - eeg_st.time_origin_s())
                .collect();
            let marker_texts: Vec<String> = xdf_file.markers.iter().map(|m| m.text.clone()).collect();
            println!(
                "\n[23] XDF 1.0 Multi-Stream — {} ({} signal streams, {} markers, EEG ch0 n={})",
                xdf_path.display(), xdf_file.streams.len(), xdf_file.markers.len(), eeg_st.n_samples()
            );
            report.insert("xdf".into(), serde_json::json!({
                "n_signal_streams": xdf_file.streams.len(),
                "eeg_sfreq": eeg_st.sfreq(),
                "eeg_n_samples": eeg_st.n_samples(),
                "eeg_ch0_slice": &ch_raw[0],
                "marker_times": marker_times,
                "marker_texts": marker_texts,
            }));
        }
    }

    println!("════════════════════════════════════════════════════════════════════════════════");
    if let Some(out_path) = json_out {
        std::fs::write(&out_path, serde_json::to_string_pretty(&report)?)?;
        println!("Wrote conformance JSON to {}", out_path.display());
    }
    Ok(())
}
