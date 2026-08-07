//! Native reference for the XDF half of the wasm parity gate (web-plan Phase 4).
//!
//! Runs the ecosystem's own conformance fixtures — the ones `tests/xdf_conformance.rs` uses,
//! from `xdf-modules/example-files`, the same files pyxdf tests against — through the plain
//! Rust API, printing what `harness_xdf.mjs` prints from the wasm build.
//!
//! The point of this gate: XDF is the reason the core was extracted whole rather than split
//! into a minimal kernel. If the wasm path disagreed with the native one on these files, that
//! decision would have bought nothing.
//!
//!     cargo run -p phasic-core-wasm --example reference_xdf -- tests/data/xdf/*.xdf

use phasic_core::io::{xdf, SignalSource};

fn digest(v: &[f32]) -> (f64, f64) {
    let sum = v.iter().map(|&x| x as f64).sum::<f64>();
    let wsum = v.iter().enumerate().map(|(i, &x)| (i as f64 + 1.0) * x as f64).sum::<f64>();
    (sum, wsum)
}

fn main() -> anyhow::Result<()> {
    for path in std::env::args().skip(1) {
        let name = std::path::Path::new(&path).file_name().unwrap().to_string_lossy().to_string();
        let bytes = std::fs::read(&path)?;
        println!("── {name}");

        let scan = xdf::scan_bytes(&bytes).map(|v| v.len()).unwrap_or(0);
        println!("  scan_streams  {scan}");

        let file = match xdf::read_bytes(&bytes, &[]) {
            Ok(f) => f,
            Err(e) => { println!("  read_error    {e}"); continue; }
        };
        println!("  streams       {}", file.streams.len());
        println!("  markers       {}", file.markers.len());
        println!("  unsupported   {}", file.unsupported.len());

        // Markers carry the two bugs the fixtures were added to pin: a negative onset, and 175
        // markers collapsed into one instant by a clock reset. Sum + weighted sum catch both.
        let ms: f64 = file.markers.iter().map(|m| m.onset_s).sum();
        let mw: f64 = file.markers.iter().enumerate().map(|(i, m)| (i as f64 + 1.0) * m.onset_s).sum();
        println!("  marker_onsets {ms:.12e} {mw:.12e}");

        for (i, s) in file.streams.iter().enumerate() {
            println!("  stream[{i}]     id={} name={:?} type={:?} sfreq={:.6} ch={} dur={:.9} origin={:.9}",
                s.id(), s.name(), s.stream_type(), s.sfreq(),
                s.channel_names().len(), s.duration_s(), s.time_origin_s());
            let cache = s.decode_view(0.0, s.duration_s().max(1e-9), 512, None, None, None, None);
            println!("    n_points    {}", cache.n_points());
            for ch in 0..cache.n_channels.min(4) {
                let (a, b) = digest(cache.trace(ch).unwrap_or(&[]));
                println!("    ch{ch}         {a:.12e} {b:.12e}");
            }
        }
    }
    Ok(())
}
