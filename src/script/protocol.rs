//! Wire protocol (`phasic-script/v1`) and raw `f32` memory-mapped file I/O for
//! out-of-process Python scripts and local Python model backends.
//!
//! Signal exchange uses a flat row-major little-endian IEEE 754 `f32` file of shape
//! `[n_channels, n_samples]` paired with a compact JSON request/response descriptor, so
//! scripts work equally well with pure stdlib `mmap`/`struct` or `numpy.memmap`.

use std::fs::OpenOptions;
use std::path::Path;

pub const PROTOCOL_VERSION: &str = "phasic-script/v1";
pub const MAX_OUTPUT_MMAP_BYTES: u64 = 2 * 1024 * 1024 * 1024;
pub const MAX_STDIO_LINE_BYTES: usize = 4 * 1024 * 1024;

#[derive(Clone, Copy, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum ScriptMode {
    Script,
    Model,
}

#[derive(Clone, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct ChannelDesc {
    pub name:  String,
    pub kind:  String,
    pub unit:  String,
    pub valid: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub pos:   Option<[f32; 3]>,
}

#[derive(Clone, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct AnnotationItem {
    pub onset_s:    f64,
    #[serde(default)]
    pub duration_s: f64,
    pub text:       String,
}

#[derive(Clone, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct GroupRangeDesc {
    pub name:  String,
    pub start: usize,
    pub end:   usize,
}

#[derive(Clone, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct ModelRequestMeta {
    pub dir:          String,
    pub name:         String,
    pub window_len:   usize,
    pub starts:       Vec<usize>,
    pub valid_len:    Vec<usize>,
    pub channel_mask: Vec<bool>,
    pub groups:       Vec<GroupRangeDesc>,
    pub output_kind:  String,
    pub output_dim:   usize,
    pub labels:       Vec<String>,
    pub span_s:       Option<f64>,
}

#[derive(Clone, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct ScriptRequest {
    pub protocol:      String,
    pub mode:          ScriptMode,
    pub signal_path:   String,
    pub dtype:         String,
    pub shape:         [usize; 2],
    pub sfreq_hz:      f32,
    pub time_offset_s: f64,
    pub source_file:   Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub source_path:   Option<String>,
    #[serde(default)]
    pub bad_channels:  Vec<String>,
    #[serde(default)]
    pub reference:     String,
    pub out_dir:       String,
    pub channels:      Vec<ChannelDesc>,
    pub annotations:   Vec<AnnotationItem>,
    pub params:        serde_json::Value,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub model:         Option<ModelRequestMeta>,
}

#[derive(Clone, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct PredictionItemOut {
    pub start_s: f64,
    pub end_s:   f64,
    pub class:   usize,
    pub score:   f32,
    #[serde(default)]
    pub probs:   Vec<f32>,
}

#[derive(Clone, Debug, PartialEq, Default, serde::Serialize, serde::Deserialize)]
pub struct PredictionTrackOut {
    #[serde(default)]
    pub name:        String,
    #[serde(default)]
    pub labels:      Vec<String>,
    #[serde(default)]
    pub kind:        String,
    #[serde(default)]
    pub items:       Vec<PredictionItemOut>,
    #[serde(default)]
    pub values_file: Option<String>,
    #[serde(default)]
    pub shape:       Vec<usize>,
    #[serde(default)]
    pub start_s:     Option<f64>,
    #[serde(default)]
    pub window_s:    Option<f64>,
    #[serde(default)]
    pub hop_s:       Option<f64>,
}

#[derive(Clone, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct DerivedChannelDesc {
    pub name: String,
    #[serde(default)]
    pub kind: String,
    #[serde(default)]
    pub unit: String,
}

#[derive(Clone, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct DerivedOut {
    #[serde(default)]
    pub title:    String,
    pub sfreq_hz: f32,
    pub file:     String,
    pub shape:    [usize; 2],
    #[serde(default)]
    pub channels: Vec<DerivedChannelDesc>,
}

#[derive(Clone, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct MetricRow {
    pub name:    String,
    pub value:   String,
    #[serde(default)]
    pub channel: Option<String>,
}

#[derive(Clone, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct ScriptResponse {
    pub protocol:          String,
    pub ok:                bool,
    #[serde(default)]
    pub error:             Option<String>,
    #[serde(default)]
    pub summary:           Option<String>,
    #[serde(default)]
    pub annotations:       Vec<AnnotationItem>,
    #[serde(default)]
    pub annotation_mode:   String,
    #[serde(default)]
    pub predictions:       Option<PredictionTrackOut>,
    #[serde(default)]
    pub derived:           Option<DerivedOut>,
    #[serde(default)]
    pub metrics:           Vec<MetricRow>,
    #[serde(default)]
    pub flag_bad_channels: Vec<String>,
    #[serde(default)]
    pub seek_s:            Option<f64>,
    #[serde(default)]
    pub run_model:         Option<String>,
}

fn is_windows_reserved(comp: &str) -> bool {
    let stem = comp.split('.').next().unwrap_or(comp);
    matches!(
        stem.to_ascii_uppercase().as_str(),
        "CON" | "PRN" | "AUX" | "NUL"
        | "COM1" | "COM2" | "COM3" | "COM4" | "COM5" | "COM6" | "COM7" | "COM8" | "COM9"
        | "LPT1" | "LPT2" | "LPT3" | "LPT4" | "LPT5" | "LPT6" | "LPT7" | "LPT8" | "LPT9"
    )
}

/// Relative `/`-separated path that cannot escape the directory it is joined onto.
pub fn is_safe_rel(path: &str) -> bool {
    !path.is_empty()
        && !path.starts_with('/')
        && !path.contains('\\')
        && !path.contains(':')
        && !path.chars().any(char::is_control)
        && path.split('/').all(|c| {
            !c.is_empty()
                && c != "."
                && c != ".."
                && !c.ends_with(['.', ' '])
                && !is_windows_reserved(c)
        })
}

/// Write `rows.len()` × `n_samples` little-endian `f32` values into `path` via `MmapMut`.
/// `None` rows (or trailing samples past a shorter slice) are zero-filled.
pub fn write_f32_mmap(path: &Path, rows: &[Option<&[f32]>], n_samples: usize) -> std::io::Result<()> {
    let total_elems = rows
        .len()
        .checked_mul(n_samples)
        .ok_or_else(|| std::io::Error::new(std::io::ErrorKind::InvalidInput, "signal dimensions overflow"))?;
    let total_bytes = total_elems
        .checked_mul(4)
        .ok_or_else(|| std::io::Error::new(std::io::ErrorKind::InvalidInput, "signal byte size overflow"))?;

    let file = OpenOptions::new()
        .read(true)
        .write(true)
        .create(true)
        .truncate(true)
        .open(path)?;

    // `MmapMut::map_mut` rejects 0-byte files with EINVAL on Linux/Windows.
    if total_bytes == 0 {
        return Ok(());
    }

    file.set_len(total_bytes as u64)?;
    // SAFETY: `file` was just created exclusively inside a private per-run temp directory
    // and sized to `total_bytes > 0`; no other process maps it until `write_f32_mmap` returns.
    let mut mmap = unsafe { memmap2::MmapMut::map_mut(&file)? };
    let row_bytes = n_samples * 4;
    for (r, maybe_row) in rows.iter().enumerate() {
        let Some(src) = maybe_row else { continue };
        let dst = &mut mmap[r * row_bytes..(r + 1) * row_bytes];
        let take = src.len().min(n_samples);
        for (i, &v) in src[..take].iter().enumerate() {
            dst[i * 4..(i + 1) * 4].copy_from_slice(&v.to_le_bytes());
        }
    }
    mmap.flush()?;
    Ok(())
}

/// Read `expected_elems` little-endian `f32` values from `out_dir/<rel>` via read-only `Mmap`,
/// enforcing path containment, non-symlink, size cap, and exact byte length.
pub fn read_f32_mmap(out_dir: &Path, rel: &str, expected_elems: usize) -> Result<Vec<f32>, String> {
    if !is_safe_rel(rel) {
        return Err(format!("unsafe output file path: {rel:?}"));
    }
    let expected_bytes_usize = expected_elems
        .checked_mul(4)
        .ok_or_else(|| "output tensor byte size overflow".to_string())?;
    let expected_bytes = expected_bytes_usize as u64;
    if expected_bytes > MAX_OUTPUT_MMAP_BYTES {
        return Err(format!(
            "output file {rel} exceeds size limit ({expected_bytes} > {MAX_OUTPUT_MMAP_BYTES} bytes)"
        ));
    }

    let joined = out_dir.join(rel);
    let meta = std::fs::symlink_metadata(&joined)
        .map_err(|e| format!("cannot stat output file {rel}: {e}"))?;
    if meta.file_type().is_symlink() || !meta.is_file() {
        return Err(format!("output path {rel} must be a regular non-symlink file"));
    }
    let canon_dir = out_dir
        .canonicalize()
        .map_err(|e| format!("cannot canonicalize output dir: {e}"))?;
    let canon_file = joined
        .canonicalize()
        .map_err(|e| format!("cannot canonicalize {rel}: {e}"))?;
    if !canon_file.starts_with(&canon_dir) {
        return Err(format!("output file {rel} resolves outside out_dir"));
    }
    if meta.len() != expected_bytes {
        return Err(format!(
            "output file {rel} byte length mismatch (got {}, expected {expected_bytes})",
            meta.len()
        ));
    }
    if expected_bytes == 0 {
        return Ok(Vec::new());
    }

    let file = std::fs::File::open(&canon_file)
        .map_err(|e| format!("cannot open output file {rel}: {e}"))?;
    // SAFETY: the child process has already exited before `read_f32_mmap` is called,
    // and the file is a regular file of exact non-zero length inside our private temp dir.
    let mmap = unsafe { memmap2::Mmap::map(&file) }
        .map_err(|e| format!("cannot mmap output file {rel}: {e}"))?;
    if mmap.len() != expected_bytes_usize {
        return Err(format!("output file {rel} size changed while reading"));
    }
    let mut out = Vec::with_capacity(expected_elems);
    for chunk in mmap.chunks_exact(4) {
        out.push(f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]));
    }
    Ok(out)
}

/// Classification of one line emitted by a script on stdout.
#[derive(Clone, Debug, PartialEq)]
pub enum StdoutEvent {
    Progress { frac: f32, msg: String },
    Log(String),
    Response(Box<ScriptResponse>),
    Raw(String),
}

/// Parse one stdout line into a progress update, structured log, final response, or raw log.
pub fn parse_stdout_line(line: &str) -> StdoutEvent {
    let trimmed = line.trim();
    if !trimmed.starts_with('{') {
        return StdoutEvent::Raw(line.to_string());
    }
    let Ok(val) = serde_json::from_str::<serde_json::Value>(trimmed) else {
        return StdoutEvent::Raw(line.to_string());
    };
    let Some(obj) = val.as_object() else {
        return StdoutEvent::Raw(line.to_string());
    };
    if obj.get("protocol").and_then(|v| v.as_str()) == Some(PROTOCOL_VERSION) {
        if let Ok(resp) = serde_json::from_value::<ScriptResponse>(val.clone()) {
            return StdoutEvent::Response(Box::new(resp));
        }
    }
    if obj.get("type").and_then(|v| v.as_str()) == Some("progress")
        || (obj.get("type").is_none() && obj.get("frac").and_then(|v| v.as_f64()).is_some())
    {
        if let Some(frac) = obj.get("frac").and_then(|v| v.as_f64()) {
            let msg = obj
                .get("msg")
                .and_then(|v| v.as_str())
                .unwrap_or("")
                .to_string();
            return StdoutEvent::Progress {
                frac: (frac as f32).clamp(0.0, 1.0),
                msg,
            };
        }
    }
    if obj.get("type").and_then(|v| v.as_str()) == Some("log") {
        let msg = obj
            .get("msg")
            .and_then(|v| v.as_str())
            .unwrap_or("")
            .to_string();
        return StdoutEvent::Log(msg);
    }
    StdoutEvent::Raw(line.to_string())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn request_and_response_round_trip() {
        let req = ScriptRequest {
            protocol: PROTOCOL_VERSION.into(),
            mode: ScriptMode::Script,
            signal_path: "/tmp/signal.f32".into(),
            dtype: "f32_le".into(),
            shape: [2, 100],
            sfreq_hz: 200.0,
            time_offset_s: 0.0,
            source_file: Some("sub-01_eeg.edf".into()),
            source_path: Some("/data/sub-01_eeg.edf".into()),
            bad_channels: vec![],
            reference: "Unknown".into(),
            out_dir: "/tmp/out".into(),
            channels: vec![ChannelDesc {
                name: "Fp1".into(),
                kind: "Eeg".into(),
                unit: "uV".into(),
                valid: true,
                pos: None,
            }],
            annotations: vec![AnnotationItem {
                onset_s: 1.5,
                duration_s: 0.5,
                text: "blink".into(),
            }],
            params: serde_json::json!({"threshold": 3.0}),
            model: None,
        };
        let s = serde_json::to_string(&req).unwrap();
        let back: ScriptRequest = serde_json::from_str(&s).unwrap();
        assert_eq!(req, back);

        let resp_json = r#"{
            "protocol": "phasic-script/v1",
            "ok": true,
            "summary": "Found 1 burst",
            "annotations": [{"onset_s": 2.0, "duration_s": 1.0, "text": "burst"}],
            "metrics": [{"name": "RMS", "value": "12.5 uV", "channel": "Fp1"}]
        }"#;
        match parse_stdout_line(resp_json) {
            StdoutEvent::Response(r) => {
                assert!(r.ok);
                assert_eq!(r.annotations.len(), 1);
                assert_eq!(r.metrics.len(), 1);
            }
            other => panic!("expected response, got {other:?}"),
        }
        assert!(matches!(
            parse_stdout_line(r#"{"type":"progress","frac":0.4,"msg":"working"}"#),
            StdoutEvent::Progress { frac, .. } if (frac - 0.4).abs() < 1e-6
        ));
        assert!(matches!(
            parse_stdout_line("UserWarning: torch deprecation"),
            StdoutEvent::Raw(_)
        ));
    }

    #[test]
    fn is_safe_rel_rejects_traversal_and_reserved() {
        assert!(is_safe_rel("scores.f32"));
        assert!(is_safe_rel("sub/derived.f32"));
        assert!(!is_safe_rel(""));
        assert!(!is_safe_rel("/etc/passwd"));
        assert!(!is_safe_rel("../escape.f32"));
        assert!(!is_safe_rel("a\\b.f32"));
        assert!(!is_safe_rel("C:file.f32"));
        assert!(!is_safe_rel("CON.f32"));
        assert!(!is_safe_rel("sub/NUL"));
    }

    #[test]
    fn mmap_write_and_read_round_trips_and_validates() {
        let dir = std::env::temp_dir().join(format!("phasic-proto-mmap-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();

        let r0 = [1.0f32, -2.5, 3.25, 0.0];
        let p = dir.join("sig.f32");
        write_f32_mmap(&p, &[Some(&r0[..]), None], 4).unwrap();
        let back = read_f32_mmap(&dir, "sig.f32", 8).unwrap();
        assert_eq!(back, vec![1.0, -2.5, 3.25, 0.0, 0.0, 0.0, 0.0, 0.0]);

        // Byte-size mismatch rejected.
        assert!(read_f32_mmap(&dir, "sig.f32", 7).is_err());

        // Empty 0-byte signal succeeds without EINVAL.
        let empty = dir.join("empty.f32");
        write_f32_mmap(&empty, &[], 0).unwrap();
        assert_eq!(read_f32_mmap(&dir, "empty.f32", 0).unwrap(), Vec::<f32>::new());

        #[cfg(unix)]
        {
            let outside = std::env::temp_dir().join(format!("phasic-proto-out-{}.f32", std::process::id()));
            std::fs::write(&outside, [0u8; 16]).unwrap();
            let link = dir.join("link.f32");
            std::os::unix::fs::symlink(&outside, &link).unwrap();
            assert!(read_f32_mmap(&dir, "link.f32", 4).is_err());
            let _ = std::fs::remove_file(&outside);
        }

        let _ = std::fs::remove_dir_all(&dir);
    }
}
