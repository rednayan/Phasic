//! Fixture generator — synthetic recordings that exercise every corner of the app.
//!
//! Each fixture is deterministic (no RNG) so re-running produces byte-identical files.
//! See `examples/README.md` for what each one contains, what to expect on open, and how
//! to test it.
//!
//!   cargo run --example gen_fixtures -- list            # list fixtures
//!   cargo run --example gen_fixtures -- all [dir]       # generate all (default ./fixtures)
//!   cargo run --example gen_fixtures -- <name> [dir]    # generate one
//!
//! Most fixtures are BDF (written through the app's own `io::writer`); the PSG fixture is
//! a hand-written EDF (heterogeneous per-channel rates the uniform writer can't express),
//! and `xdf-multistream` uses the app's XDF spooler.

use std::f64::consts::PI;
use std::path::{Path, PathBuf};
use g_signals::io::{writer, Annotation, BdfEncoding, ExportChannel, ExportData};
use g_signals::signal::{ChannelKind as K, ChannelMeta};

// ────────────────────────────────────────────────────────────────────────────────
// Signal generators — all return a physical value at time `t` (seconds).
// ────────────────────────────────────────────────────────────────────────────────
mod sig {
    use super::PI;

    /// Cheap deterministic pseudo-noise in [-1, 1] (a hash of `t`, `seed`).
    pub fn noise(t: f64, seed: f64) -> f64 {
        let x = (t * 133.71 + seed * 71.31).sin() * 43758.5453;
        (x - x.floor()) * 2.0 - 1.0
    }
    /// Broadband EEG-ish background (~±30 µV), smoothed pseudo-noise.
    pub fn eeg_bg(t: f64, seed: f64) -> f64 {
        let mut v = 0.0;
        for k in 0..8 { v += noise(t + k as f64 * 0.0031, seed); }
        v / 8.0 * 30.0
    }
    /// Alpha rhythm: a ~10 Hz oscillation, spindling (amplitude waxes and wanes).
    pub fn alpha(t: f64, amp: f64) -> f64 {
        let env = 0.5 + 0.5 * (2.0 * PI * 0.1 * t).sin().max(0.0);
        amp * env * (2.0 * PI * 10.0 * t).sin()
    }
    /// Sleep spindle: a 13 Hz burst for ~0.8 s every ~6 s.
    pub fn spindle(t: f64) -> f64 {
        let phase = t % 6.0;
        if phase < 0.8 { 15.0 * (2.0 * PI * 13.0 * t).sin() * (PI * phase / 0.8).sin() } else { 0.0 }
    }
    /// Eye-blink EOG deflection (~±300 µV), a slow bump every ~5 s.
    pub fn blink(t: f64) -> f64 {
        let phase = (t % 5.0) - 0.5;
        -300.0 * (-(phase * 6.0).powi(2)).exp()
    }
    /// ECG in mV: a sharp R-peak each heartbeat (~72 bpm) over slow baseline wander.
    pub fn ecg(t: f64) -> f64 {
        let beat = (t * 1.2).fract();
        let r = (-((beat - 0.5) * 22.0).powi(2)).exp();
        let s = -0.15 * (-((beat - 0.56) * 40.0).powi(2)).exp();
        1.1 * r + s + 0.03 * (2.0 * PI * 0.2 * t).sin()
    }
    /// EMG: high-frequency muscle activity, bursting on for 2 s every 8 s.
    pub fn emg(t: f64, seed: f64) -> f64 {
        let on = (t % 8.0) < 2.0;
        let hf = noise(t * 40.0, seed) * 60.0;   // broadband, µV
        if on { hf } else { hf * 0.05 }
    }
    /// Mains hum at `hz` (50 or 60), amplitude µV.
    pub fn line(t: f64, hz: f64, amp: f64) -> f64 { amp * (2.0 * PI * hz * t).sin() }
    /// Respiratory effort / airflow (a.u.), a slow ~0.25 Hz breathing sine.
    pub fn resp(t: f64, phase: f64) -> f64 { 0.85 * (2.0 * PI * 0.25 * t + phase).sin() }
    /// SpO2 (%): rides ~96 %, with a periodic desaturation toward ~88 %.
    pub fn spo2(t: f64) -> f64 {
        let dip = (-(((t % 40.0) - 20.0) * 0.6).powi(2)).exp();
        96.5 + (2.0 * PI * 0.01 * t).sin() - 8.0 * dip
    }
    /// Snore (a.u.): 30 Hz bursts during the first 3 s of each 10 s block.
    pub fn snore(t: f64) -> f64 {
        if (t % 10.0) < 3.0 { 0.6 * (2.0 * PI * 30.0 * t).sin() } else { 0.0 }
    }
    /// Body-position code (supine/left/right/prone), changing every 30 s.
    pub fn position(t: f64) -> f64 { ((t / 30.0) as i64 % 4) as f64 }
    /// Core temperature (°C), a slow drift around 36.8.
    pub fn temp(t: f64) -> f64 { 36.8 + 0.25 * (2.0 * PI * t / 600.0).sin() }
    /// Accelerometer axis (g): gravity + slow motion + a little noise.
    pub fn accel(t: f64, axis: usize) -> f64 {
        let base = [0.02, -0.03, 0.98][axis % 3];
        base + 0.15 * (2.0 * PI * 0.3 * t + axis as f64).sin() + 0.02 * noise(t * 8.0, axis as f64)
    }
    /// Gyroscope axis (°/s): slow rotation + noise.
    pub fn gyro(t: f64, axis: usize) -> f64 {
        120.0 * (2.0 * PI * 0.2 * t + axis as f64 * 1.7).sin() + 5.0 * noise(t * 9.0, axis as f64 + 10.0)
    }
    /// Magnetometer axis (µT): near-earth-field with slow variation.
    pub fn mag(t: f64, axis: usize) -> f64 {
        [22.0, -8.0, 41.0][axis % 3] + 3.0 * (2.0 * PI * 0.15 * t + axis as f64).sin()
    }
    /// Quaternion component (w,x,y,z), a normalised slow rotation about a tilted axis.
    pub fn quat(t: f64, comp: usize) -> f64 {
        let a = 2.0 * PI * 0.1 * t;                 // rotation angle
        let (s, c) = ((a * 0.5).sin(), (a * 0.5).cos());
        let axis = [0.0, 0.6, 0.8];                 // unit-ish tilt
        [c, s * axis[0], s * axis[1], s * axis[2]][comp.min(3)]
    }
}

// ────────────────────────────────────────────────────────────────────────────────
// BDF builder — most fixtures write through the app's own writer (uniform rate).
// ────────────────────────────────────────────────────────────────────────────────

/// One channel spec: name, physical unit, kind, physical range, and a generator.
struct Ch {
    name: String,
    unit: String,
    kind: K,
    pmin: f64,
    pmax: f64,
    gen:  Box<dyn Fn(f64) -> f64>,
}
fn ch(name: &str, unit: &str, kind: K, pmin: f64, pmax: f64, gen: impl Fn(f64) -> f64 + 'static) -> Ch {
    Ch { name: name.into(), unit: unit.into(), kind, pmin, pmax, gen: Box::new(gen) }
}
/// An EEG electrode (µV): background + posterior-weighted alpha + optional frontal blink.
fn eeg(name: &str, seed: f64, alpha_amp: f64, blink: bool) -> Ch {
    ch(name, "uV", K::Eeg, -500.0, 500.0, move |t| {
        let mut v = sig::eeg_bg(t, seed) + sig::alpha(t, alpha_amp);
        if blink { v += 0.3 * sig::blink(t); }
        v
    })
}

/// Write a uniform-rate BDF through the app's writer.  `dur_s` should be a whole number
/// of seconds so every 1-second record is full.
fn write_bdf(path: &Path, sfreq: f32, dur_s: usize, chans: Vec<Ch>, anns: &[Annotation], start: &str) {
    let n = sfreq as usize * dur_s;
    let dig = (-8_388_608, 8_388_607);
    let channels: Vec<ExportChannel> = chans.into_iter().map(|c| {
        let samples: Vec<f32> = (0..n).map(|i| (c.gen)(i as f64 / sfreq as f64) as f32).collect();
        ExportChannel {
            name: c.name, unit: c.unit, kind: c.kind, samples,
            bdf: Some(BdfEncoding { phys_min: c.pmin, phys_max: c.pmax, dig_min: dig.0, dig_max: dig.1 }),
        }
    }).collect();
    let data = ExportData {
        channels, sfreq, samples_per_record: sfreq as usize, record_duration_s: 1.0,
        start: Some(start.into()), n_samples: n,
    };
    writer::write(path, &data, anns).expect("write bdf");
}

// ────────────────────────────────────────────────────────────────────────────────
// EDF builder — hand-written, for the heterogeneous-rate PSG fixture only.
// ────────────────────────────────────────────────────────────────────────────────
mod edf {
    struct Sig<'a> { label: &'a str, unit: &'a str, rate: usize, pmin: f64, pmax: f64, gen: &'a dyn Fn(f64) -> f64 }

    fn field(buf: &mut Vec<u8>, s: &str, w: usize) {
        let b = s.as_bytes();
        let n = b.len().min(w);
        buf.extend_from_slice(&b[..n]);
        buf.extend(std::iter::repeat_n(b' ', w - n));
    }
    fn encode(v: f64, pmin: f64, pmax: f64) -> i16 {
        let f = ((v - pmin) / (pmax - pmin)).clamp(0.0, 1.0);
        (-32768.0 + f * 65535.0).round().clamp(-32768.0, 32767.0) as i16
    }
    fn fmt(v: f64) -> String { let s = format!("{v}"); if s.len() <= 8 { s } else { format!("{v:.3}") } }

    /// The PSG fixture: 8 channels at 3 different rates in one file, deliberately with
    /// **no EEG** — the case that used to be unrepresentable in an EEG-only viewer.
    pub fn write_psg(path: &std::path::Path, dur_s: usize) {
        use super::sig;
        let sigs = [
            Sig { label: "ECG",       unit: "mV", rate: 256, pmin: -4.0,  pmax: 4.0,   gen: &|t| sig::ecg(t) },
            Sig { label: "Airflow",   unit: "",   rate: 32,  pmin: -1.0,  pmax: 1.0,   gen: &|t| sig::resp(t, 0.0) },
            Sig { label: "Thorax",    unit: "",   rate: 32,  pmin: -1.0,  pmax: 1.0,   gen: &|t| sig::resp(t, 0.2) },
            Sig { label: "Abdomen",   unit: "",   rate: 32,  pmin: -1.0,  pmax: 1.0,   gen: &|t| sig::resp(t, 0.5) },
            Sig { label: "Snore",     unit: "",   rate: 32,  pmin: -1.0,  pmax: 1.0,   gen: &|t| sig::snore(t) },
            Sig { label: "SpO2",      unit: "%",  rate: 1,   pmin: 70.0,  pmax: 100.0, gen: &|t| sig::spo2(t) },
            Sig { label: "Position",  unit: "",   rate: 1,   pmin: 0.0,   pmax: 7.0,   gen: &|t| sig::position(t) },
            Sig { label: "Body Temp", unit: "°C", rate: 1,   pmin: 30.0,  pmax: 42.0,  gen: &|t| sig::temp(t) },
        ];
        write_edf(path, dur_s, "synthetic no-EEG PSG", &sigs);
    }

    /// A **complete** clinical PSG montage — the positive case for sleep-staging models,
    /// which need EEG/EOG/EMG (`psg-no-eeg` is the negative one: a model asking for EEG
    /// must refuse it).  Channel names follow the `EEG C3-M2` convention real PSG files
    /// use, so name-based channel matching is exercised for real.
    pub fn write_psg_full(path: &std::path::Path, dur_s: usize) {
        use super::sig;
        let sigs = [
            // BAS — EEG derivations + EOG.  Sleep architecture: alpha, spindles, blinks.
            Sig { label: "EEG F3-M2",  unit: "uV", rate: 256, pmin: -375.0, pmax: 375.0, gen: &|t| sig::eeg_bg(t, 1.0) + sig::alpha(t, 20.0) },
            Sig { label: "EEG C3-M2",  unit: "uV", rate: 256, pmin: -375.0, pmax: 375.0, gen: &|t| sig::eeg_bg(t, 2.0) + sig::spindle(t) },
            Sig { label: "EEG C4-M1",  unit: "uV", rate: 256, pmin: -375.0, pmax: 375.0, gen: &|t| sig::eeg_bg(t, 3.0) + sig::spindle(t) },
            Sig { label: "EEG O1-M2",  unit: "uV", rate: 256, pmin: -375.0, pmax: 375.0, gen: &|t| sig::eeg_bg(t, 4.0) + sig::alpha(t, 40.0) },
            Sig { label: "EOG E1-M2",  unit: "uV", rate: 256, pmin: -375.0, pmax: 375.0, gen: &|t| sig::eeg_bg(t, 5.0) + sig::blink(t) },
            Sig { label: "EOG E2-M1",  unit: "uV", rate: 256, pmin: -375.0, pmax: 375.0, gen: &|t| sig::eeg_bg(t, 6.0) - sig::blink(t) },
            // EMG — chin + legs.
            Sig { label: "EMG Chin",   unit: "uV", rate: 256, pmin: -375.0, pmax: 375.0, gen: &|t| sig::emg(t, 7.0) },
            Sig { label: "EMG LAT",    unit: "uV", rate: 256, pmin: -375.0, pmax: 375.0, gen: &|t| sig::emg(t, 8.0) },
            // EKG.
            Sig { label: "ECG",        unit: "mV", rate: 256, pmin: -4.0,   pmax: 4.0,   gen: &|t| sig::ecg(t) },
            // RESP — effort, airflow, oximetry.
            Sig { label: "Airflow",    unit: "",   rate: 32,  pmin: -1.0,   pmax: 1.0,   gen: &|t| sig::resp(t, 0.0) },
            Sig { label: "Thorax",     unit: "",   rate: 32,  pmin: -1.0,   pmax: 1.0,   gen: &|t| sig::resp(t, 0.2) },
            Sig { label: "Abdomen",    unit: "",   rate: 32,  pmin: -1.0,   pmax: 1.0,   gen: &|t| sig::resp(t, 0.5) },
            Sig { label: "Snore",      unit: "",   rate: 32,  pmin: -1.0,   pmax: 1.0,   gen: &|t| sig::snore(t) },
            Sig { label: "SpO2",       unit: "%",  rate: 1,   pmin: 70.0,   pmax: 100.0, gen: &|t| sig::spo2(t) },
            Sig { label: "Position",   unit: "",   rate: 1,   pmin: 0.0,    pmax: 7.0,   gen: &|t| sig::position(t) },
        ];
        write_edf(path, dur_s, "synthetic full PSG (EEG/EOG/EMG/ECG/resp)", &sigs);
    }

    /// Write an EDF with any set of signals, each at its own rate.  Record duration is
    /// fixed at 1 s, so a signal's `rate` is exactly its samples-per-record — the standard
    /// way EDF carries heterogeneous rates in one file.
    fn write_edf(path: &std::path::Path, dur_s: usize, desc: &str, sigs: &[Sig]) {
        let ns = sigs.len();
        let mut buf = Vec::new();
        field(&mut buf, "0", 8);
        field(&mut buf, "X X X synthetic-PSG", 80);
        field(&mut buf, &format!("Startdate 01-JAN-2024 {desc}"), 80);
        field(&mut buf, "01.01.24", 8);
        field(&mut buf, "22.00.00", 8);
        field(&mut buf, &format!("{}", 256 * (ns + 1)), 8);
        field(&mut buf, "", 44);
        field(&mut buf, &format!("{dur_s}"), 8);
        field(&mut buf, "1", 8);
        field(&mut buf, &format!("{ns}"), 4);
        for s in sigs { field(&mut buf, s.label, 16); }
        for _ in sigs { field(&mut buf, "", 80); }
        for s in sigs { field(&mut buf, s.unit, 8); }
        for s in sigs { field(&mut buf, &fmt(s.pmin), 8); }
        for s in sigs { field(&mut buf, &fmt(s.pmax), 8); }
        for _ in sigs { field(&mut buf, "-32768", 8); }
        for _ in sigs { field(&mut buf, "32767", 8); }
        for _ in sigs { field(&mut buf, "", 80); }
        for s in sigs { field(&mut buf, &format!("{}", s.rate), 8); }
        for _ in sigs { field(&mut buf, "", 32); }
        for r in 0..dur_s {
            for s in sigs {
                for j in 0..s.rate {
                    let t = r as f64 + j as f64 / s.rate as f64;
                    buf.extend_from_slice(&encode((s.gen)(t), s.pmin, s.pmax).to_le_bytes());
                }
            }
        }
        std::fs::write(path, &buf).expect("write edf");
    }
}

// ────────────────────────────────────────────────────────────────────────────────
// Fixtures — each writes into `dir` and returns the paths it wrote.
// ────────────────────────────────────────────────────────────────────────────────

const START: &str = "2024-01-01 22:00:00";
/// A 19-channel 10-20 montage (the classic clinical set).
const M19: [&str; 19] = ["Fp1","Fp2","F7","F3","Fz","F4","F8","T7","C3","Cz","C4","T8","P7","P3","Pz","P4","P8","O1","O2"];

fn eeg_standard(dir: &Path) -> Vec<PathBuf> {
    let chans = M19.iter().enumerate().map(|(i, n)| {
        // Posterior channels carry stronger alpha; frontals get the blink.
        let post = if n.starts_with(['O', 'P']) { 40.0 } else { 8.0 };
        let front = n.starts_with("Fp");
        eeg(n, i as f64, post, front)
    }).collect();
    let p = dir.join("eeg-standard.bdf");
    write_bdf(&p, 256.0, 60, chans, &[], START);
    vec![p]
}

fn eeg_hd(dir: &Path) -> Vec<PathBuf> {
    // A 64-channel 10-10 layout (extended 10-20) so topomaps have dense coverage.
    const M64: [&str; 64] = [
        "Fp1","Fpz","Fp2","AF7","AF3","AFz","AF4","AF8","F7","F5","F3","F1","Fz","F2","F4","F6","F8",
        "FT7","FC5","FC3","FC1","FCz","FC2","FC4","FC6","FT8","T7","C5","C3","C1","Cz","C2","C4","C6","T8",
        "TP7","CP5","CP3","CP1","CPz","CP2","CP4","CP6","TP8","P7","P5","P3","P1","Pz","P2","P4","P6","P8",
        "PO7","PO3","POz","PO4","PO8","O1","Oz","O2","Iz","F9","F10"];
    let chans = M64.iter().enumerate().map(|(i, n)| {
        let post = if n.starts_with(['O','P']) || n.starts_with("PO") { 35.0 } else { 7.0 };
        eeg(n, i as f64, post, n.starts_with("Fp"))
    }).collect();
    let p = dir.join("eeg-hd.bdf");
    write_bdf(&p, 512.0, 30, chans, &[], START);
    vec![p]
}

fn eeg_events(dir: &Path) -> Vec<PathBuf> {
    // Sleep-style hypnogram annotations every 30 s.
    let stages = ["Sleep stage W","Sleep stage N1","Sleep stage N2","Sleep stage N3","Sleep stage N2","Sleep stage REM"];
    let anns: Vec<Annotation> = (0..8).map(|k| Annotation {
        onset_s: (k * 30) as f64, duration_s: 30.0, text: stages[k % stages.len()].into(),
    }).collect();
    let chans = M19.iter().enumerate().map(|(i, n)| {
        let post = if n.starts_with(['O','P']) { 30.0 } else { 8.0 };
        // Spindles on central channels give N2 something to show.
        let central = *n == "Cz" || *n == "C3" || *n == "C4";
        ch(n, "uV", K::Eeg, -500.0, 500.0, move |t| {
            sig::eeg_bg(t, i as f64) + sig::alpha(t, post) + if central { sig::spindle(t) } else { 0.0 }
        })
    }).collect();
    let p = dir.join("eeg-events.bdf");
    write_bdf(&p, 256.0, 240, chans, &anns, START);
    vec![p]
}

fn mixed_clinical(dir: &Path) -> Vec<PathBuf> {
    let mut chans = vec![
        eeg("F3", 1.0, 8.0, false), eeg("C3", 2.0, 12.0, false), eeg("O1", 3.0, 40.0, false),
        eeg("F4", 4.0, 8.0, false), eeg("C4", 5.0, 12.0, false), eeg("O2", 6.0, 40.0, false),
    ];
    chans.push(ch("EOG-L", "uV", K::Eog, -600.0, 600.0, |t| sig::eeg_bg(t, 20.0) + sig::blink(t)));
    chans.push(ch("EOG-R", "uV", K::Eog, -600.0, 600.0, |t| sig::eeg_bg(t, 21.0) + sig::blink(t + 0.02)));
    chans.push(ch("ECG", "mV", K::Ecg, -4.0, 4.0, sig::ecg));
    chans.push(ch("EMG-Chin", "uV", K::Emg, -500.0, 500.0, |t| sig::emg(t, 30.0)));
    chans.push(ch("EMG-Leg", "uV", K::Emg, -500.0, 500.0, |t| sig::emg(t + 1.0, 31.0)));
    chans.push(ch("Thorax", "", K::Resp, -1.0, 1.0, |t| sig::resp(t, 0.0)));
    chans.push(ch("Abdomen", "", K::Resp, -1.0, 1.0, |t| sig::resp(t, 0.4)));
    let p = dir.join("mixed-clinical.bdf");
    write_bdf(&p, 256.0, 60, chans, &[], START);
    vec![p]
}

fn imu_motion(dir: &Path) -> Vec<PathBuf> {
    let mut chans = Vec::new();
    for (i, ax) in ["x","y","z"].iter().enumerate() {
        chans.push(ch(&format!("acc_{ax}"), "g", K::Accel, -16.0, 16.0, move |t| sig::accel(t, i)));
    }
    for (i, ax) in ["x","y","z"].iter().enumerate() {
        chans.push(ch(&format!("gyro_{ax}"), "dps", K::Gyro, -2000.0, 2000.0, move |t| sig::gyro(t, i)));
    }
    for (i, ax) in ["x","y","z"].iter().enumerate() {
        chans.push(ch(&format!("mag_{ax}"), "uT", K::Mag, -100.0, 100.0, move |t| sig::mag(t, i)));
    }
    for (i, c) in ["w","x","y","z"].iter().enumerate() {
        chans.push(ch(&format!("quat_{c}"), "", K::Quat, -1.0, 1.0, move |t| sig::quat(t, i)));
    }
    let p = dir.join("imu-motion.bdf");
    write_bdf(&p, 104.0, 60, chans, &[], START);
    vec![p]
}

fn units_zoo(dir: &Path) -> Vec<PathBuf> {
    let chans = vec![
        ch("EEG-uV", "uV", K::Eeg,  -200.0, 200.0, |t| sig::alpha(t, 40.0) + sig::eeg_bg(t, 1.0)),
        ch("ECG-mV", "mV", K::Ecg,  -4.0,   4.0,   sig::ecg),
        ch("Battery-V", "V", K::Misc, 3.0,  4.3,   |t| 3.9 + 0.3 * (2.0 * PI * 0.02 * t).sin()),
        ch("SpO2-%", "%", K::Spo2,   70.0,  100.0, sig::spo2),
        ch("Temp-C", "°C", K::Temp,  30.0,  42.0,  sig::temp),
        ch("Accel-g", "g", K::Accel, -16.0, 16.0,  |t| sig::accel(t, 0)),
        ch("Gyro-dps", "dps", K::Gyro, -2000.0, 2000.0, |t| sig::gyro(t, 0)),
    ];
    let p = dir.join("units-zoo.bdf");
    write_bdf(&p, 100.0, 60, chans, &[], START);
    vec![p]
}

fn rhythms(dir: &Path) -> Vec<PathBuf> {
    // Eyes-closed alpha for 0–30 s, eyes-open (alpha suppressed) 30–60 s.
    let chans = ["Pz","O1","O2","Cz"].iter().enumerate().map(|(i, n)| {
        let post = if n.starts_with('O') || *n == "Pz" { 45.0 } else { 10.0 };
        ch(n, "uV", K::Eeg, -300.0, 300.0, move |t| {
            let eyes_closed = t < 30.0;
            let a = if eyes_closed { sig::alpha(t, post) } else { sig::alpha(t, post * 0.15) };
            sig::eeg_bg(t, i as f64) + a + sig::spindle(t) * 0.4
        })
    }).collect();
    let anns = vec![
        Annotation { onset_s: 0.0,  duration_s: 30.0, text: "eyes closed".into() },
        Annotation { onset_s: 30.0, duration_s: 30.0, text: "eyes open".into() },
    ];
    let p = dir.join("rhythms.bdf");
    write_bdf(&p, 256.0, 60, chans, &anns, START);
    vec![p]
}

fn erp_paradigm(dir: &Path) -> Vec<PathBuf> {
    // ~1 stimulus/second for 100 s; a P300-like evoked bump on central/parietal channels.
    let events: Vec<f64> = (0..100).map(|k| 0.5 + k as f64 * 1.0).collect();
    let anns: Vec<Annotation> = events.iter().enumerate()
        .map(|(k, &e)| Annotation { onset_s: e, duration_s: 0.0,
            text: if k % 5 == 0 { "target".into() } else { "standard".into() } }).collect();
    let ev = events.clone();
    let chans = ["Fz","Cz","Pz","Oz","C3","C4","P3","P4"].iter().enumerate().map(|(i, n)| {
        let ev = ev.clone();
        // Amplitude of the evoked response peaks parietally (Pz).
        let amp = match *n { "Pz" => 25.0, "Cz" => 18.0, "P3" | "P4" => 15.0, _ => 6.0 };
        let seed = i as f64;
        ch(n, "uV", K::Eeg, -300.0, 300.0, move |t| sig::eeg_bg(t, seed) + {
            let r: f64 = ev.iter().map(|&e| { let d = t - e;
                if d > 0.0 && d < 0.8 { amp * (-((d - 0.3) * 8.0).powi(2)).exp() } else { 0.0 } }).sum();
            r
        })
    }).collect();
    let p = dir.join("erp-paradigm.bdf");
    write_bdf(&p, 256.0, 101, chans, &anns, START);
    vec![p]
}

fn artifacts(dir: &Path) -> Vec<PathBuf> {
    let chans = vec![
        ch("Fp1", "uV", K::Eeg, -600.0, 600.0, |t| sig::eeg_bg(t, 1.0) + sig::blink(t) + sig::line(t, 50.0, 8.0)),
        ch("Fp2", "uV", K::Eeg, -600.0, 600.0, |t| sig::eeg_bg(t, 2.0) + sig::blink(t + 0.01) + sig::line(t, 50.0, 8.0)),
        ch("F7",  "uV", K::Eeg, -600.0, 600.0, |t| sig::eeg_bg(t, 3.0) + sig::emg(t, 5.0) + sig::line(t, 50.0, 8.0)),
        ch("T7",  "uV", K::Eeg, -600.0, 600.0, |t| sig::eeg_bg(t, 4.0) + sig::emg(t + 3.0, 6.0)),
        // An electrode "pop": a big step every ~12 s.
        ch("C3",  "uV", K::Eeg, -800.0, 800.0, |t| sig::eeg_bg(t, 5.0) + if (t % 12.0) < 0.05 { 600.0 } else { 0.0 }),
        ch("Cz",  "uV", K::Eeg, -300.0, 300.0, |t| sig::eeg_bg(t, 6.0) + sig::alpha(t, 20.0)),
        ch("O1",  "uV", K::Eeg, -300.0, 300.0, |t| sig::eeg_bg(t, 7.0) + sig::alpha(t, 45.0) + sig::line(t, 50.0, 8.0)),
        ch("O2",  "uV", K::Eeg, -300.0, 300.0, |t| sig::eeg_bg(t, 8.0) + sig::alpha(t, 45.0) + sig::line(t, 50.0, 8.0)),
    ];
    let p = dir.join("artifacts.bdf");
    write_bdf(&p, 256.0, 60, chans, &[], START);
    vec![p]
}

fn bad_channels(dir: &Path) -> Vec<PathBuf> {
    let chans = M19.iter().enumerate().map(|(i, n)| {
        match i {
            3  => ch(n, "uV", K::Eeg, -500.0, 500.0, |_| 0.0),                                  // flat / dead
            7  => ch(n, "uV", K::Eeg, -500.0, 500.0, |t| if (t * 3.0).sin() > 0.0 { 480.0 } else { -480.0 }), // railed
            11 => ch(n, "uV", K::Eeg, -900.0, 900.0, move |t| 400.0 * sig::noise(t * 50.0, 11.0)), // very noisy
            _  => { let post = if n.starts_with(['O','P']) { 40.0 } else { 8.0 }; eeg(n, i as f64, post, n.starts_with("Fp")) }
        }
    }).collect();
    let p = dir.join("bad-channels.bdf");
    write_bdf(&p, 256.0, 60, chans, &[], START);
    vec![p]
}

fn nonstandard_names(dir: &Path) -> Vec<PathBuf> {
    // Cryptic labels that match no 10-20 position — inference falls back to EEG (µV) but
    // topomap/positions can't place them.
    let names = ["Ch1","Ch2","X7","node_a","node_b","sensor-03","aux","ref-diff"];
    let chans = names.iter().enumerate()
        .map(|(i, n)| eeg(n, i as f64, 20.0, false)).collect();
    let p = dir.join("nonstandard-names.bdf");
    write_bdf(&p, 256.0, 30, chans, &[], START);
    vec![p]
}

fn resample_rates(dir: &Path) -> Vec<PathBuf> {
    // The same 10 Hz-alpha signal captured at three source rates, for the resample step.
    [250u32, 500, 1000].iter().map(|&hz| {
        let chans = ["Pz","O1","O2"].iter().enumerate()
            .map(|(i, n)| ch(n, "uV", K::Eeg, -300.0, 300.0, move |t| sig::alpha(t, 45.0) + sig::eeg_bg(t, i as f64))).collect();
        let p = dir.join(format!("resample-{hz}hz.bdf"));
        write_bdf(&p, hz as f32, 20, chans, &[], START);
        p
    }).collect()
}

fn degenerate(dir: &Path) -> Vec<PathBuf> {
    let mut out = Vec::new();
    // Single channel.
    let p = dir.join("degenerate-single-channel.bdf");
    write_bdf(&p, 256.0, 10, vec![eeg("Cz", 0.0, 40.0, false)], &[], START); out.push(p);
    // A flat (zero-variance) channel alongside a normal one.
    let p = dir.join("degenerate-flat.bdf");
    write_bdf(&p, 256.0, 10, vec![ch("Flat","uV",K::Eeg,-100.0,100.0,|_| 0.0), eeg("O1",1.0,40.0,false)], &[], START); out.push(p);
    // One-second (single-record) recording.
    let p = dir.join("degenerate-short.bdf");
    write_bdf(&p, 256.0, 1, vec![eeg("Fz",0.0,10.0,true), eeg("Pz",1.0,40.0,false)], &[], START); out.push(p);
    out
}

fn large_long(dir: &Path) -> Vec<PathBuf> {
    // 64 ch @ 512 Hz.  Default 10 minutes (~150 MB); bump the last arg for a full hour.
    const MINUTES: usize = 10;
    let chans = (0..64).map(|i| eeg(&format!("E{:02}", i + 1), i as f64, if i % 4 == 0 { 40.0 } else { 8.0 }, i < 4)).collect();
    let p = dir.join("large-long.bdf");
    write_bdf(&p, 512.0, MINUTES * 60, chans, &[], START);
    vec![p]
}

fn psg_no_eeg(dir: &Path) -> Vec<PathBuf> {
    let p = dir.join("psg-no-eeg.edf");
    edf::write_psg(&p, 120);
    vec![p]
}

fn psg_full(dir: &Path) -> Vec<PathBuf> {
    let p = dir.join("psg-full.edf");
    // 10 min: long enough for two of SleepFM's 5-minute windows, so a sleep-staging
    // contract has something to score rather than being refused as too short.
    edf::write_psg_full(&p, 600);
    vec![p]
}

fn xdf_multistream(dir: &Path) -> Vec<PathBuf> {
    use g_signals::io::xdf::write::XdfSpooler;
    let p = dir.join("xdf-multistream.xdf");
    let mut sp = XdfSpooler::create(&p).expect("create xdf");
    let meta = |name: &str, kind: K, unit: &str| ChannelMeta {
        name: name.into(), kind, unit: unit.into(), unit_declared: !unit.is_empty(),
        group: kind.group().into(),
    };
    // Stream 1: 8-channel EEG at 256 Hz.
    let eeg_meta: Vec<ChannelMeta> = ["Fz","Cz","Pz","Oz","C3","C4","O1","O2"].iter()
        .map(|n| meta(n, K::Eeg, "µV")).collect();
    sp.add_stream(1, "SyntheticEEG", "EEG", 256.0, &eeg_meta).unwrap();
    // Stream 2: 6-axis IMU at 52 Hz.
    let imu_meta: Vec<ChannelMeta> = ["acc_x","acc_y","acc_z","gyro_x","gyro_y","gyro_z"].iter().enumerate()
        .map(|(i, n)| meta(n, if i < 3 { K::Accel } else { K::Gyro }, if i < 3 { "g" } else { "dps" })).collect();
    sp.add_stream(2, "SyntheticIMU", "IMU", 52.0, &imu_meta).unwrap();
    // Stream 3: a marker stream.
    sp.add_marker_stream(3, "Markers").unwrap();

    let dur = 30.0;
    // Push EEG (256 Hz).
    push_regular(&mut sp, 1, 256.0, dur, 8, |t, c| {
        (sig::eeg_bg(t, c as f64) + sig::alpha(t, if c >= 6 { 40.0 } else { 8.0 })) as f32
    });
    // Push IMU (52 Hz).
    push_regular(&mut sp, 2, 52.0, dur, 6, |t, c| {
        if c < 3 { sig::accel(t, c) as f32 } else { sig::gyro(t, c - 3) as f32 }
    });
    // Markers every 5 s.
    for k in 0..(dur as usize / 5) {
        sp.push_marker(3, k as f64 * 5.0, &format!("event-{k}")).unwrap();
    }
    sp.finish_stream(1).unwrap();
    sp.finish_stream(2).unwrap();
    sp.finish_stream(3).unwrap();
    vec![p]
}

/// Push `dur` seconds of a regular-rate stream, one 1-second chunk at a time.
fn push_regular(sp: &mut g_signals::io::xdf::write::XdfSpooler, id: u32, rate: f64, dur: f64, nch: usize,
                gen: impl Fn(f64, usize) -> f32) {
    let per = rate as usize;
    let total_s = dur as usize;
    for s in 0..total_s {
        let ts: Vec<f64> = (0..per).map(|j| s as f64 + j as f64 / rate).collect();
        let chans: Vec<Vec<f32>> = (0..nch).map(|c| ts.iter().map(|&t| gen(t, c)).collect()).collect();
        sp.push(id, &chans, &ts).unwrap();
    }
}

fn bids_dataset(dir: &Path) -> Vec<PathBuf> {
    let root = dir.join("bids-dataset");
    let eeg_dir = root.join("sub-01").join("eeg");
    std::fs::create_dir_all(&eeg_dir).expect("mkdir bids");
    let stem = "sub-01_task-rest";
    // The recording itself (BDF is a valid BIDS EEG extension).
    let bdf = eeg_dir.join(format!("{stem}_eeg.bdf"));
    let chans: Vec<Ch> = M19.iter().enumerate().map(|(i, n)| {
        let post = if n.starts_with(['O','P']) { 40.0 } else { 8.0 };
        eeg(n, i as f64, post, n.starts_with("Fp"))
    }).collect();
    write_bdf(&bdf, 256.0, 60, chans, &[], START);

    // Sidecars.
    std::fs::write(root.join("dataset_description.json"),
        "{\n  \"Name\": \"Synthetic rest EEG\",\n  \"BIDSVersion\": \"1.8.0\",\n  \"DatasetType\": \"raw\"\n}\n").unwrap();
    let mut ch_tsv = String::from("name\ttype\tunits\n");
    for n in M19 { ch_tsv.push_str(&format!("{n}\tEEG\tuV\n")); }
    std::fs::write(eeg_dir.join(format!("{stem}_channels.tsv")), ch_tsv).unwrap();
    std::fs::write(eeg_dir.join(format!("{stem}_events.tsv")),
        "onset\tduration\ttrial_type\n5.0\t0\teyes_closed\n35.0\t0\teyes_open\n").unwrap();
    std::fs::write(eeg_dir.join(format!("{stem}_eeg.json")),
        "{\n  \"TaskName\": \"rest\",\n  \"SamplingFrequency\": 256,\n  \"EEGReference\": \"Cz\",\n  \"PowerLineFrequency\": 50\n}\n").unwrap();
    vec![root]
}

// ────────────────────────────────────────────────────────────────────────────────
// Registry + dispatch.
// ────────────────────────────────────────────────────────────────────────────────

type Gen = fn(&Path) -> Vec<PathBuf>;
fn registry() -> Vec<(&'static str, &'static str, Gen)> {
    vec![
        ("eeg-standard",      "19-ch 10-20 EEG, 256 Hz, alpha + blinks",                eeg_standard),
        ("eeg-hd",            "64-ch 10-10 EEG, 512 Hz (dense topomap, BDF i24)",       eeg_hd),
        ("eeg-events",        "19-ch EEG + sleep-stage annotations (EDF+/BDF+)",        eeg_events),
        ("mixed-clinical",    "EEG + EOG + ECG + EMG + respiration",                    mixed_clinical),
        ("imu-motion",        "accel + gyro + mag + fused quaternion",                  imu_motion),
        ("units-zoo",         "channels in uV / mV / V / % / °C / g / dps",             units_zoo),
        ("rhythms",           "eyes-closed alpha → eyes-open, spindles",                rhythms),
        ("erp-paradigm",      "100 stimulus events + P300-like evoked response",        erp_paradigm),
        ("artifacts",         "blinks, muscle, 50 Hz line, electrode pops",             artifacts),
        ("bad-channels",      "flat / railed / very-noisy electrodes among good ones",  bad_channels),
        ("nonstandard-names", "cryptic labels that match no 10-20 position",            nonstandard_names),
        ("resample-rates",    "same signal at 250 / 500 / 1000 Hz",                     resample_rates),
        ("degenerate",        "single-channel / flat / one-record edge cases",          degenerate),
        ("large-long",        "64-ch 512 Hz, 10 min (perf; ~150 MB)",                   large_long),
        ("psg-no-eeg",        "ECG/resp/SpO2/position/temp — heterogeneous rates (EDF)", psg_no_eeg),
        ("psg-full",          "full clinical montage: EEG/EOG/EMG/ECG/resp (EDF, 10 min)", psg_full),
        ("xdf-multistream",   "EEG + IMU + markers on one session clock (XDF)",         xdf_multistream),
        ("bids-dataset",      "a BIDS folder: EEG + channels.tsv + events.tsv + json",  bids_dataset),
    ]
}

/// Open every generated recording through the app's own readers and report what it sees —
/// a self-test that each fixture loads and types correctly.
fn verify_dir(dir: &Path) {
    use g_signals::io::SignalSource;
    fn walk(dir: &Path, out: &mut Vec<PathBuf>) {
        let Ok(rd) = std::fs::read_dir(dir) else { return };
        for e in rd.flatten() {
            let p = e.path();
            if p.is_dir() { walk(&p, out); } else { out.push(p); }
        }
    }
    let mut files = Vec::new();
    walk(dir, &mut files);
    files.sort();
    println!("Verifying recordings in {}/\n", dir.display());
    let mut ok = 0;
    let mut total = 0;
    for p in &files {
        let ext = p.extension().and_then(|s| s.to_str()).unwrap_or("");
        let name = p.strip_prefix(dir).unwrap_or(p).display();
        match ext {
            "bdf" | "edf" => {
                total += 1;
                match g_signals::io::bdf::BdfReader::open(p) {
                    Ok(r) => {
                        ok += 1;
                        let meta = SignalSource::channel_meta(&r);
                        let kinds = meta.map(|m| {
                            let mut ks: Vec<String> = m.iter().map(|c| format!("{:?}", c.kind)).collect();
                            ks.sort(); ks.dedup(); ks.join(",")
                        }).unwrap_or_default();
                        println!("  ✓ {name:<42} {:>3} ch @ {:>5.0} Hz  [{kinds}]",
                                 SignalSource::channel_names(&r).len(), r.sfreq());
                    }
                    Err(e) => println!("  ✗ {name:<42} FAILED: {e}"),
                }
            }
            "xdf" => {
                total += 1;
                match g_signals::io::xdf::scan(p) {
                    Ok(streams) => { ok += 1; println!("  ✓ {name:<42} {} XDF streams", streams.len()); }
                    Err(e) => println!("  ✗ {name:<42} FAILED: {e}"),
                }
            }
            _ => {}
        }
    }
    println!("\n{ok}/{total} recordings opened cleanly.");
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let reg = registry();
    let cmd = args.first().map(String::as_str).unwrap_or("list");

    match cmd {
        "list" => {
            println!("Fixtures ({} total):\n", reg.len());
            for (name, desc, _) in &reg { println!("  {name:<18} {desc}"); }
            println!("\n  cargo run --example gen_fixtures -- all [dir]\n  cargo run --example gen_fixtures -- <name> [dir]");
        }
        "all" => {
            let dir = PathBuf::from(args.get(1).map(String::as_str).unwrap_or("fixtures"));
            std::fs::create_dir_all(&dir).expect("mkdir out");
            println!("Generating {} fixtures into {}/\n", reg.len(), dir.display());
            for (name, _, gen) in &reg {
                for p in gen(&dir) {
                    println!("  {name:<18} → {}", p.file_name().and_then(|s| s.to_str()).unwrap_or(""));
                }
            }
            println!("\nDone.  See examples/README.md for what each file tests.");
        }
        "verify" => {
            let dir = PathBuf::from(args.get(1).map(String::as_str).unwrap_or("fixtures"));
            verify_dir(&dir);
        }
        name => {
            let Some((_, _, gen)) = reg.iter().find(|(n, _, _)| *n == name) else {
                eprintln!("unknown fixture '{name}'.  Run `-- list` to see them all.");
                std::process::exit(1);
            };
            let dir = PathBuf::from(args.get(1).map(String::as_str).unwrap_or("."));
            std::fs::create_dir_all(&dir).ok();
            for p in gen(&dir) { println!("wrote {}", p.display()); }
        }
    }
}
