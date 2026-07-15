//! Live-session manifest: a small JSON sidecar recording how the several streams of a
//! multi-stream session (EEG + IMU + …) relate on the shared session clock.
//!
//! Each stream still spools to its **own** BDF and reopens independently (a BDF can't
//! hold mixed sample rates), so the per-stream `time_origin_s` — how far each stream's
//! sample 0 sits after session `t = 0` — would otherwise be lost on stop.  The manifest
//! persists those offsets next to the spools, so a session's timing can be reconstructed
//! later (a future "reopen session" can line the files back up).  See
//! [`crate::data::session_clock`] for the clock itself.

use std::path::Path;
use serde::{Serialize, Deserialize};

/// One stream's entry in a session manifest.
#[derive(Serialize, Deserialize, Debug, Clone, PartialEq)]
pub struct StreamEntry {
    /// The stream's display name (its spool file's basename stem).
    pub name:          String,
    /// Spool file name (basename), resolved relative to the manifest's own directory.
    pub file:          String,
    /// Offset (s) of this stream's sample 0 on the session clock; `0.0` for the anchor.
    pub time_origin_s: f64,
    pub sfreq:         f32,
    pub channels:      usize,
}

/// A whole session's timing, written as `gsig_session_<id>.json` beside the spools.
#[derive(Serialize, Deserialize, Debug, Clone, PartialEq)]
pub struct SessionManifest {
    pub session_id:   u64,
    /// Session `t = 0` on the LSL local clock (the anchor's first-sample time); `None`
    /// until the anchor has delivered data.
    pub origin_local: Option<f64>,
    pub streams:      Vec<StreamEntry>,
}

impl SessionManifest {
    /// Serialise to pretty JSON.
    pub fn to_json(&self) -> String {
        serde_json::to_string_pretty(self).unwrap_or_default()
    }

    /// Write the manifest to `path` (pretty JSON).  Best-effort: a live session that can't
    /// write its sidecar must still keep streaming, so callers ignore the error.
    pub fn write(&self, path: &Path) -> std::io::Result<()> {
        std::fs::write(path, self.to_json())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn round_trips_through_json() {
        let m = SessionManifest {
            session_id:   7,
            origin_local: Some(1234.5),
            streams: vec![
                StreamEntry { name: "EEG".into(),  file: "eeg.bdf".into(),
                              time_origin_s: 0.0, sfreq: 250.0, channels: 8 },
                StreamEntry { name: "ORN".into(),  file: "orn.bdf".into(),
                              time_origin_s: 2.5, sfreq: 50.0,  channels: 9 },
            ],
        };
        let back: SessionManifest = serde_json::from_str(&m.to_json()).unwrap();
        assert_eq!(m, back);
    }

    #[test]
    fn origin_is_optional_before_anchor_delivers() {
        let m = SessionManifest { session_id: 0, origin_local: None, streams: vec![] };
        let back: SessionManifest = serde_json::from_str(&m.to_json()).unwrap();
        assert_eq!(back.origin_local, None);
    }
}
