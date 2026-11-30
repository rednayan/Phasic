//! Thin binary shim.  All logic lives in the `phasic` library crate (so it is
//! benchable/testable); `main` only handles process entry: the dev `gen-corpus`
//! subcommand and launching the GUI.

// Hide the console window on Windows release builds (double-clicking `phasic.exe`
// launches straight into the GUI); debug builds keep it for logs/panics.
#![cfg_attr(not(debug_assertions), windows_subsystem = "windows")]

#[cfg(feature = "dev-profiler")]
#[global_allocator]
static ALLOC: phasic::profiler::CountingAlloc = phasic::profiler::CountingAlloc;

fn main() -> eframe::Result<()> {
    // Dev tooling: `gen-corpus` writes a synthetic BDF for perf testing and exits
    // before the GUI starts.  Only built with the `dev-profiler` feature.
    #[cfg(feature = "dev-profiler")]
    {
        let args: Vec<String> = std::env::args().collect();
        if args.get(1).map(String::as_str) == Some("gen-corpus") {
            if let Err(e) = run_gen_corpus(&args[2..]) {
                eprintln!("gen-corpus: {e:#}");
                std::process::exit(1);
            }
            return Ok(());
        }
    }

    phasic::run()
}

/// Parse `gen-corpus` flags and write the synthetic file.  Flags:
/// `--out PATH  --channels N  --hz N  --hours F | --seconds F  --preset NAME`.
/// `--preset` (small|dense|long|worst) sets all three; later flags override.
#[cfg(feature = "dev-profiler")]
fn run_gen_corpus(args: &[String]) -> anyhow::Result<()> {
    use anyhow::{bail, Context};
    use phasic::io::corpus::{self, CorpusSpec};

    // Consume the value following `args[*i]`, advancing the cursor onto it.
    fn val<'a>(args: &'a [String], i: &mut usize, flag: &str) -> anyhow::Result<&'a String> {
        *i += 1;
        args.get(*i).with_context(|| format!("{flag} needs a value"))
    }

    let mut spec = CorpusSpec { channels: 256, sfreq: 512.0, duration_s: 300.0 };
    let mut out  = String::from("corpus.bdf");
    let mut i = 0;
    while i < args.len() {
        let flag = args[i].clone();
        match flag.as_str() {
            "--out"      => out = val(args, &mut i, &flag)?.clone(),
            "--channels" => spec.channels = val(args, &mut i, &flag)?.parse().context("--channels")?,
            "--hz"       => spec.sfreq = val(args, &mut i, &flag)?.parse().context("--hz")?,
            "--hours"    => spec.duration_s = val(args, &mut i, &flag)?.parse::<f64>().context("--hours")? * 3600.0,
            "--seconds"  => spec.duration_s = val(args, &mut i, &flag)?.parse().context("--seconds")?,
            "--preset"   => {
                let name = val(args, &mut i, &flag)?.clone();
                spec = CorpusSpec::preset(&name)
                    .with_context(|| format!("unknown preset '{name}' (small|dense|long|worst)"))?;
            }
            other => bail!("unknown argument '{other}'"),
        }
        i += 1;
    }

    let n_samples = (spec.duration_s * spec.sfreq) as u64;
    eprintln!(
        "[corpus] {} ch × {} Hz × {:.0} s ({} samples/ch) → {}",
        spec.channels, spec.sfreq, spec.duration_s, n_samples, out,
    );
    let t0 = std::time::Instant::now();
    corpus::generate(std::path::Path::new(&out), &spec)?;
    let bytes = std::fs::metadata(&out).map(|m| m.len()).unwrap_or(0);
    eprintln!(
        "[corpus] wrote {:.2} GiB in {:.1} s",
        bytes as f64 / (1u64 << 30) as f64,
        t0.elapsed().as_secs_f64(),
    );
    Ok(())
}
