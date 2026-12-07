//! Run the exported SleepFM pipeline end to end, in Rust, and print the hypnogram.
//!
//! This is the counterpart to `scripts/export_sleepfm.py`'s verification pass: that one
//! proves the ONNX graphs match PyTorch, this one proves *our* preprocessing and runner
//! feed them the same way the reference does.  Together they close the loop from EDF to
//! predicted stages without any Python in the path.
//!
//!     cargo run --release --features onnx --example sleepfm_run -- <file.edf> <model_dir> [--csv out.csv]
//!
//! On the repo's `demo_psg.edf` the expected answer is **100% Wake** — matching both the
//! PyTorch reference and the upstream notebook's own stored output (`F1 Wake 0.538`, and
//! 0.000 for every other stage).  The demo recording is synthetic, so that agreement
//! validates the port, not the model's clinical accuracy.

use std::time::Instant;

use phasic::infer::runner::{Pipeline, DEFAULT_BATCH};
use phasic::infer::tensorize::{Applied, Recording};
use phasic::infer::{ModelManifest, Predictions};
use phasic::io::bake::{bake_with_options, BakeOptions};
use phasic::io::bdf::BdfReader;
use phasic::io::SignalSource;
use phasic::dsp::{DetrendMode, FilterScope, Normalize};

fn main() -> anyhow::Result<()> {
    // Discovered at run time, not baked in: the example keeps working after the project is
    // moved, even against a `target/` dir that was not rebuilt.
    let root = phasic::paths::app_root();
    let mut positional: Vec<std::path::PathBuf> = Vec::new();
    let mut csv: Option<std::path::PathBuf> = None;
    let mut args = std::env::args().skip(1);
    while let Some(arg) = args.next() {
        if arg == "--csv" {
            let p = args.next().ok_or_else(|| anyhow::anyhow!("--csv requires an output path"))?;
            csv = Some(std::path::PathBuf::from(p));
        } else if arg.starts_with("--") {
            anyhow::bail!("unknown option: {arg} (usage: sleepfm_run [file.edf] [model_dir] [--csv out.csv])");
        } else {
            positional.push(std::path::PathBuf::from(arg));
        }
    }
    if positional.len() > 2 {
        anyhow::bail!("unexpected extra argument: {}", positional[2].display());
    }
    let edf = positional.first().cloned().unwrap_or_else(|| {
        root.parent().unwrap()
            .join("third-party/sleepfm-clinical/notebooks/demo_data/demo_psg.edf")
    });
    let dir = positional.get(1).cloned()
        .unwrap_or_else(|| phasic::paths::models_dir().join("sleepfm"));

    let manifest_path = dir.join("manifest.json");
    if !manifest_path.exists() {
        anyhow::bail!("no manifest at {} — run `uv run scripts/export_sleepfm.py` first",
                      manifest_path.display());
    }
    let manifest: ModelManifest =
        serde_json::from_str(&std::fs::read_to_string(&manifest_path)?)?;
    println!("model     {}", manifest.name);
    println!("contract  {} Hz · {} s windows · one prediction / {} s",
             manifest.input.sfreq_hz, manifest.input.window_s,
             manifest.output.span_s.unwrap_or(manifest.input.window_s));

    let t = Instant::now();
    let src = BdfReader::open(&edf)?;
    println!("\nopen      {:?}  {} ch @ {} Hz, {:.1} min",
             t.elapsed(), src.channel_names().len(), src.sfreq(), src.duration_s() / 60.0);
    for (i, n) in src.channel_names().iter().enumerate() {
        println!("            [{i}] {n}");
    }

    // The same bake an export would do — nothing applied, so the tensorizer owns the
    // resampling and normalization the contract asks for.
    let t = Instant::now();
    let data = bake_with_options(&src, &BakeOptions {
        asr_channels:    None,
        interp:          None,
        montage:         None,
        is_csd:          false,
        detrend:         DetrendMode::Off,
        detrend_scope:   FilterScope::Eeg,
        filters:         &[],
        filter_scope:    FilterScope::Eeg,
        resample_hz:     None,
        normalize:       Normalize::Off,
        normalize_scope: FilterScope::All,
        normalize_clamp: None,
        proj:            None,
        kind_overrides:  None,
        channel_scales:  None,
    }).map_err(|e| anyhow::anyhow!("bake failed: {e}"))?;
    println!("bake      {:?}", t.elapsed());

    let t = Instant::now();
    use phasic::io::ChannelRefs;
    let refs = data.channel_refs();
    let rec = Recording::new(&refs, data.sfreq, Applied::default());
    let plan = manifest.compile(&rec).map_err(|e| anyhow::anyhow!("{e}"))?;
    for a in &plan.adaptations {
        println!("            adapted: {a}");
    }
    let input = plan.run(&rec);
    println!("tensorize {:?}  {} windows × {} rows @ {} Hz",
             t.elapsed(), input.n, input.tensor.shape[1], input.sfreq);
    for (name, rows) in &input.groups {
        let which: Vec<&str> = rows.clone()
            .filter_map(|r| input.row_source[r].as_deref()).collect();
        println!("            {name:<5} {} channel(s): {}", rows.len(), which.join(", "));
    }

    let t = Instant::now();
    let mut pipeline = Pipeline::load(&manifest, &dir)?;
    println!("load      {:?}", t.elapsed());

    let t = Instant::now();
    let mut last = Instant::now();
    let preds = pipeline.run(&input, DEFAULT_BATCH, &mut |done, total| {
        if last.elapsed().as_millis() > 1000 || done == total {
            println!("            {done}/{total}");
            last = Instant::now();
        }
        std::ops::ControlFlow::Continue(())          // a batch run never cancels
    })?.expect("a run that never asks to stop always produces a result");
    println!("score     {:?}  {} predictions", t.elapsed(), preds.len());

    if let Some(path) = csv {
        write_csv(&preds, &path)?;
        println!("wrote     {}", path.display());
    }
    report(&preds);
    Ok(())
}

/// One row per epoch: `start_s, class, label, score, probs`.  The machine-readable twin of
/// [`report`], so a validation run can diff epochs rather than eyeball percentages.
///
/// `probs` is the **full** distribution, `|`-separated at f32 precision, because argmax
/// agreement is a degenerate parity metric for a detector: a model trained on 1% positives
/// can put every window in one class and still match the reference perfectly on `class`
/// while differing materially underneath.  The probabilities are what a port comparison
/// actually has to agree on.  Kept out of `score`'s column so existing readers still parse.
fn csv_escape(s: &str) -> String {
    if s.contains([',', '"', '\n', '\r']) {
        format!("\"{}\"", s.replace('"', "\"\""))
    } else {
        s.to_string()
    }
}

fn write_csv(preds: &Predictions, path: &std::path::Path) -> anyhow::Result<()> {
    use std::fmt::Write as _;
    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            std::fs::create_dir_all(parent)?;
        }
    }
    let mut s = String::from("start_s,class,label,score,probs\n");
    for p in &preds.items {
        write!(s, "{},{},{},{:.9},",
               p.start_s, p.class, csv_escape(p.label(&preds.labels)), p.score)?;
        for (i, v) in p.probs.iter().enumerate() {
            write!(s, "{}{:.9}", if i == 0 { "" } else { "|" }, v)?;
        }
        s.push('\n');
    }
    std::fs::write(path, s)?;
    Ok(())
}

/// Stage totals plus the first few bouts — enough to see both *what* the model said and
/// whether the track actually moves, which a percentage alone would hide.
fn report(preds: &Predictions) {
    let mut mins = vec![0.0f64; preds.labels.len().max(1)];
    for p in &preds.items {
        if let Some(m) = mins.get_mut(p.class) {
            *m += (p.end_s - p.start_s) / 60.0;
        }
    }
    let total: f64 = mins.iter().sum();

    println!("\nhypnogram");
    let mut order: Vec<usize> = (0..mins.len()).collect();
    order.sort_by(|&a, &b| mins[b].total_cmp(&mins[a]));
    for i in order {
        if mins[i] <= 0.0 { continue; }
        let label = preds.labels.get(i).map_or("?", String::as_str);
        println!("  {label:<5} {:6.1} min  ({:4.1}%)", mins[i], mins[i] / total * 100.0);
    }

    let runs = preds.merge_runs();
    println!("\n{} bout(s); first {}:", runs.len(), runs.len().min(8));
    for r in runs.iter().take(8) {
        println!("  {:>8.1}–{:<8.1} s  {:<5} (p={:.2})",
                 r.start_s, r.end_s, r.label(&preds.labels), r.score);
    }
}
