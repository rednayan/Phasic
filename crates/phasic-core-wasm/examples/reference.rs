//! Native reference run for the wasm parity gate (web-plan Phase 2).
//!
//! Computes, through the plain `phasic-core` API, exactly what `lib.rs` exposes over
//! `wasm-bindgen`.  The node harness (`harness.mjs`) drives the *wasm* build with the same
//! inputs, and the two outputs must agree digit for digit — that agreement is what makes it
//! safe for the web viewer and the desktop app to claim they render the same signal.
//!
//!     cargo run -p phasic-core-wasm --example reference -- <file.edf>

use phasic_core::dsp::{FilterChain, FilterSpec};
use phasic_core::io::{bdf::BdfReader, SignalSource};
use phasic_core::montage::MontageSpec;

/// Order-insensitive-free, precision-preserving digest: sum, and sum of index-weighted
/// values, so a permutation or an off-by-one shift shows up as well as a value change.
fn digest(v: &[f32]) -> (f64, f64) {
    let sum = v.iter().map(|&x| x as f64).sum::<f64>();
    let wsum = v.iter().enumerate().map(|(i, &x)| (i as f64 + 1.0) * x as f64).sum::<f64>();
    (sum, wsum)
}

fn digest64(v: &[f64]) -> (f64, f64) {
    let sum = v.iter().sum::<f64>();
    let wsum = v.iter().enumerate().map(|(i, &x)| (i as f64 + 1.0) * x).sum::<f64>();
    (sum, wsum)
}

fn main() -> anyhow::Result<()> {
    let path = std::env::args().nth(1).expect("usage: reference <file.edf>");
    let bytes = std::fs::read(&path)?;
    let reader = BdfReader::from_bytes(bytes)?;

    // The same inputs the harness uses.
    let (t0, t1, target) = (10.0, 40.0, 2000);
    let filters_json = r#"[{"kind":{"HighPass":{"cutoff_hz":0.5,"order":2}},"enabled":true},
                           {"kind":{"LowPass":{"cutoff_hz":40.0,"order":4}},"enabled":true},
                           {"kind":{"Notch":{"freq_hz":50.0,"q":30.0}},"enabled":true}]"#;
    let montage_json = r#"{"Bipolar":{"pairs":[[0,1],[2,3],[4,5]]}}"#;

    let specs: Vec<FilterSpec> = serde_json::from_str(filters_json)?;
    let montage: Option<MontageSpec> = serde_json::from_str(montage_json)?;
    let chain = FilterChain::design(&specs, reader.sfreq());
    let compiled = montage.map(|m| m.compile(reader.channel_names()));

    let cache = reader.decode_view(
        t0, t1, target, None,
        compiled.as_deref(),
        if chain.is_empty() { None } else { Some(&chain) },
        None,
    );

    println!("format        {}", reader.format());
    println!("sfreq         {:.6}", reader.sfreq());
    println!("duration_s    {:.9}", reader.duration_s());
    println!("n_channels    {}", reader.channel_names().len());
    println!("view_channels {}", cache.n_channels);
    println!("n_points      {}", cache.n_points());
    println!("row_height_uv {:.12e}", cache.row_height_uv);

    for ch in 0..cache.n_channels {
        let tr = cache.trace(ch).unwrap_or(&[]);
        let epoch = cache.timestamps.first().copied().unwrap_or(0.0);
        let mut verts = Vec::with_capacity(tr.len() * 2);
        for (i, v) in tr.iter().enumerate() {
            verts.push((cache.timestamps.get(i).copied().unwrap_or(0.0) - epoch) as f32);
            verts.push(*v);
        }
        let (s, w) = digest(&verts);
        println!("vertices[{ch}]   {:.12e} {:.12e} n={}", s, w, verts.len());
    }

    let n = reader.n_samples();
    let (i0, i1) = phasic_core::io::sample_range(reader.sfreq(), n, t0, t1);
    let raw = reader.read_raw(i0, i1);
    let sig: Vec<f64> = raw[0].iter().map(|&v| v as f64).collect();
    let nperseg = phasic_core::dsp::default_nperseg(sig.len());
    let p = phasic_core::dsp::welch(&sig, reader.sfreq() as f64, nperseg, nperseg / 2);
    let (fs_, fw) = digest64(&p.freqs);
    let (ps, pw) = digest64(&p.psd);
    println!("psd_freqs     {:.12e} {:.12e} n={}", fs_, fw, p.freqs.len());
    println!("psd_values    {:.12e} {:.12e} n={}", ps, pw, p.psd.len());
    Ok(())
}
