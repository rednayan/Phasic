//! XDF's StreamHeader / StreamFooter XML.
//!
//! Each stream in an XDF file carries the *same* `<info>` document LSL publishes over the
//! network — name, type, channel count, nominal rate, sample format, and a `<desc>` tree
//! whose `<channels>` list the per-channel label / type / unit.  That is the point of
//! reuse here: `io/lsl.rs::channel_decls` already walks this exact shape live, and
//! [`ChannelMeta::resolve`](crate::signal::ChannelMeta::resolve) already turns it into
//! semantics.  An accelerometer read from a file is labelled, scaled and grouped by the
//! same code that handles one arriving over the wire.
//!
//! We can't share `labstream-net`'s XML walker — it is behind the `lsl` feature gate, and a file
//! must open with no features on — so this walks the same tree with `roxmltree`.

use anyhow::{bail, Context, Result};
use crate::signal::ChannelMeta;

/// A stream's numeric id within the file, tying Samples/ClockOffset chunks to a header.
pub type StreamId = u32;

/// How a stream's channel values are stored on disk.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Format {
    Int8,
    Int16,
    Int32,
    Int64,
    Float32,
    Double64,
    /// Length-prefixed UTF-8.  Marker streams use this; they carry text, not signal, and
    /// become annotations rather than channels.
    String,
}

impl Format {
    /// Parse the `<channel_format>` value.
    pub fn parse(s: &str) -> Result<Format> {
        Ok(match s.trim().to_ascii_lowercase().as_str() {
            "int8"     => Format::Int8,
            "int16"    => Format::Int16,
            "int32"    => Format::Int32,
            "int64"    => Format::Int64,
            "float32"  => Format::Float32,
            "double64" => Format::Double64,
            "string"   => Format::String,
            other      => bail!("unknown XDF channel_format {other:?}"),
        })
    }

    /// Bytes per value, or `None` for [`Format::String`] — whose values are
    /// length-prefixed and so have no fixed width.
    pub fn width(self) -> Option<usize> {
        Some(match self {
            Format::Int8     => 1,
            Format::Int16    => 2,
            Format::Int32    => 4,
            Format::Float32  => 4,
            Format::Int64    => 8,
            Format::Double64 => 8,
            Format::String   => return None,
        })
    }
}

/// What a stream's header declares about it.
#[derive(Debug, Clone, PartialEq)]
pub struct StreamInfo {
    pub id:            StreamId,
    pub name:          String,
    pub stream_type:   String,
    pub channel_count: usize,
    /// The spec's `<nominal_srate>`; `0.0` means the stream declared itself irregular.
    ///
    /// Do not read this to decide a stream's rate — use [`declared_srate`](StreamInfo::declared_srate).
    /// Real devices lie here: every stream of a Mentalab Explore recording declares `0`
    /// and puts its true rate in `<desc><s_rate>` instead.
    pub nominal_srate: f64,
    /// A rate found in `<desc><s_rate>` — outside the spec, but where explorepy (and other
    /// vendors reusing its `<desc>` layout) actually put it.  Same family of quirk as
    /// `<name>` standing in for `<label>`.
    pub desc_srate:    Option<f64>,
    pub format:        Format,
    pub channel_names: Vec<String>,
    /// Raw per-channel `(type, unit)` as declared, kept unresolved so the semantics live
    /// in `crate::signal` — exactly how `lsl::StreamDesc::channel_decl` carries it.
    pub channel_decl:  Vec<(String, String)>,
    /// The recording's wall-clock start, if the stream declared one (`<created_at>`).
    pub created_at:    Option<String>,
}

impl StreamInfo {
    /// The rate this stream claims, from wherever it claimed it: the spec's
    /// `<nominal_srate>` if it is positive, else the `<desc><s_rate>` vendor hint.  `0.0`
    /// when the stream declares no rate anywhere — which is *not* the same as being
    /// irregular; see [`is_signal`](StreamInfo::is_signal).
    pub fn declared_srate(&self) -> f64 {
        if self.nominal_srate > 0.0 { return self.nominal_srate; }
        self.desc_srate.filter(|r| *r > 0.0).unwrap_or(0.0)
    }

    /// A numeric stream we can open as a Document.
    ///
    /// Deliberately **not** conditional on a declared rate. A numeric stream carries a
    /// timestamp per sample, so its real rate can always be measured from the samples
    /// themselves (see [`dejitter`](crate::dsp::dejitter)) — refusing to open one because
    /// its header failed to mention a rate would reject perfectly good recordings, and
    /// devices that declare no rate are common enough that Mentalab's Explore does it on
    /// every stream it publishes.  What actually can't be opened is text ([`is_marker`])
    /// or a stream with no channels; a rate that turns out to be unmeasurable is caught on
    /// read, where the samples are in hand.
    pub fn is_signal(&self) -> bool {
        !self.is_marker() && self.channel_count > 0
    }

    /// A text stream whose values are annotations rather than signal.
    pub fn is_marker(&self) -> bool {
        self.format == Format::String
    }

    /// Resolve this stream's channels into semantics — the same call
    /// `lsl::StreamDesc::channel_meta` makes, so a file and a live stream agree.
    pub fn channel_meta(&self) -> Vec<ChannelMeta> {
        self.channel_names.iter().enumerate().map(|(i, name)| {
            let (ty, unit) = self.channel_decl.get(i)
                .map(|(t, u)| (t.as_str(), u.as_str()))
                .unwrap_or(("", ""));
            ChannelMeta::resolve(name, &self.stream_type, ty, unit)
        }).collect()
    }
}

/// Direct child text of `node` by tag name, trimmed; `""` when absent or empty.
fn child_text(node: roxmltree::Node, name: &str) -> String {
    node.children()
        .find(|c| c.has_tag_name(name))
        .and_then(|c| c.text())
        .unwrap_or("")
        .trim()
        .to_string()
}

/// Parse a StreamHeader chunk's XML.
///
/// Only `channel_count`, `nominal_srate` and `channel_format` are mandatory per the
/// spec; everything else is best-effort, because real files omit plenty. A stream that
/// declares fewer `<channel>` entries than `channel_count` (or none at all — common) is
/// padded with `Ch1..ChN`, matching the live path's fallback.
pub fn parse_stream_header(id: StreamId, xml: &[u8]) -> Result<StreamInfo> {
    let text = std::str::from_utf8(xml)
        .with_context(|| format!("stream {id}: header XML is not UTF-8"))?;
    let doc = roxmltree::Document::parse(text)
        .with_context(|| format!("stream {id}: malformed header XML"))?;
    let root = doc.root_element();

    let channel_count: usize = child_text(root, "channel_count").parse()
        .with_context(|| format!("stream {id}: bad or missing <channel_count>"))?;
    let nominal_srate: f64 = {
        let s = child_text(root, "nominal_srate");
        // Absent means irregular; the spec wants the field, but writers skip it.
        if s.is_empty() { 0.0 } else {
            s.parse().with_context(|| format!("stream {id}: bad <nominal_srate> {s:?}"))?
        }
    };
    let format = Format::parse(&child_text(root, "channel_format"))
        .with_context(|| format!("stream {id}: bad or missing <channel_format>"))?;

    // <desc> — optional, and frequently absent.
    let desc = root.children().find(|c| c.has_tag_name("desc"));
    // <desc><s_rate>: explorepy's true rate, for the streams that declare nominal 0.
    let desc_srate = desc
        .map(|d| child_text(d, "s_rate"))
        .filter(|s| !s.is_empty())
        .and_then(|s| s.parse::<f64>().ok())
        .filter(|r| r.is_finite() && *r > 0.0);

    let mut channel_names = Vec::with_capacity(channel_count);
    let mut channel_decl  = Vec::with_capacity(channel_count);
    let channels = desc.and_then(|d| d.children().find(|c| c.has_tag_name("channels")));
    if let Some(channels) = channels {
        for ch in channels.children().filter(|c| c.has_tag_name("channel")) {
            if channel_names.len() >= channel_count { break; }
            // LSL's convention is <label>, but many producers write <name> (explorepy
            // among them).  Reading only <label> would silently drop every channel name
            // and leave Ch1..ChN, which then defeats name-based kind inference.
            let mut label = child_text(ch, "label");
            if label.is_empty() { label = child_text(ch, "name"); }
            channel_names.push(if label.is_empty() {
                format!("Ch{}", channel_names.len() + 1)
            } else { label });
            channel_decl.push((child_text(ch, "type"), child_text(ch, "unit")));
        }
    }
    while channel_names.len() < channel_count {
        channel_names.push(format!("Ch{}", channel_names.len() + 1));
        channel_decl.push((String::new(), String::new()));
    }

    let created_at = Some(child_text(root, "created_at")).filter(|s| !s.is_empty());
    let name = child_text(root, "name");

    Ok(StreamInfo {
        id,
        name: if name.is_empty() { format!("Stream {id}") } else { name },
        stream_type: child_text(root, "type"),
        channel_count,
        nominal_srate,
        desc_srate,
        format,
        channel_names,
        channel_decl,
        created_at,
    })
}

/// What a StreamFooter adds once the stream has ended.
///
/// The footer is the writer's own summary of what it actually recorded, so it is a
/// better rate estimate than the header's *nominal* claim — but our own dejitter fit
/// measures the same thing from the samples, so this is only a cross-check and a
/// fallback for streams too short to fit.  Every field is optional.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct StreamFooter {
    pub sample_count:   Option<u64>,
    pub measured_srate: Option<f64>,
    pub first_timestamp: Option<f64>,
    pub last_timestamp:  Option<f64>,
}

/// Parse a StreamFooter chunk's XML.  Best-effort: a malformed footer is not worth
/// failing a file over, since nothing here is load-bearing.
pub fn parse_stream_footer(xml: &[u8]) -> StreamFooter {
    let Ok(text) = std::str::from_utf8(xml) else { return StreamFooter::default() };
    let Ok(doc) = roxmltree::Document::parse(text) else { return StreamFooter::default() };
    let root = doc.root_element();
    fn num<T: std::str::FromStr>(root: roxmltree::Node, tag: &str) -> Option<T> {
        let s = child_text(root, tag);
        if s.is_empty() { None } else { s.parse().ok() }
    }
    StreamFooter {
        sample_count:    num(root, "sample_count"),
        measured_srate:  num(root, "measured_srate"),
        first_timestamp: num(root, "first_timestamp"),
        last_timestamp:  num(root, "last_timestamp"),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::signal::ChannelKind;

    // ── format ────────────────────────────────────────────────────────────────

    #[test]
    fn every_format_parses_with_its_width() {
        for (s, f, w) in [
            ("int8",     Format::Int8,     Some(1)),
            ("int16",    Format::Int16,    Some(2)),
            ("int32",    Format::Int32,    Some(4)),
            ("int64",    Format::Int64,    Some(8)),
            ("float32",  Format::Float32,  Some(4)),
            ("double64", Format::Double64, Some(8)),
            ("string",   Format::String,   None),
        ] {
            assert_eq!(Format::parse(s).unwrap(), f, "{s}");
            assert_eq!(f.width(), w, "{s}");
        }
    }

    #[test]
    fn format_parsing_is_case_and_space_tolerant() {
        assert_eq!(Format::parse("  Float32 ").unwrap(), Format::Float32);
    }

    #[test]
    fn an_unknown_format_is_rejected() {
        let e = Format::parse("float128").unwrap_err().to_string();
        assert!(e.contains("unknown XDF channel_format"), "{e}");
    }

    // ── stream header ─────────────────────────────────────────────────────────

    const FULL: &str = r#"
        <info>
          <name>BioSemi</name>
          <type>EEG</type>
          <channel_count>3</channel_count>
          <nominal_srate>250</nominal_srate>
          <channel_format>float32</channel_format>
          <created_at>2026-07-17T10:00:00</created_at>
          <desc>
            <channels>
              <channel><label>Fp1</label><type>EEG</type><unit>microvolts</unit></channel>
              <channel><label>Fp2</label><type>EEG</type><unit>microvolts</unit></channel>
              <channel><label>Cz</label> <type>EEG</type><unit>microvolts</unit></channel>
            </channels>
          </desc>
        </info>"#;

    #[test]
    fn a_full_header_parses() {
        let s = parse_stream_header(7, FULL.as_bytes()).unwrap();
        assert_eq!(s.id, 7);
        assert_eq!(s.name, "BioSemi");
        assert_eq!(s.stream_type, "EEG");
        assert_eq!(s.channel_count, 3);
        assert_eq!(s.nominal_srate, 250.0);
        assert_eq!(s.format, Format::Float32);
        assert_eq!(s.channel_names, vec!["Fp1", "Fp2", "Cz"]);
        assert_eq!(s.created_at.as_deref(), Some("2026-07-17T10:00:00"));
        assert!(s.is_signal());
        assert!(!s.is_marker());
    }

    #[test]
    fn name_is_accepted_where_label_is_missing() {
        // explorepy and friends write <name> instead of <label>.  Reading only <label>
        // would silently yield Ch1..ChN and defeat name-based kind inference.
        let xml = r#"<info>
            <channel_count>2</channel_count><nominal_srate>50</nominal_srate>
            <channel_format>float32</channel_format>
            <desc><channels>
              <channel><name>ax</name><type>ACC</type><unit>g</unit></channel>
              <channel><name>ay</name><type>ACC</type><unit>g</unit></channel>
            </channels></desc></info>"#;
        let s = parse_stream_header(1, xml.as_bytes()).unwrap();
        assert_eq!(s.channel_names, vec!["ax", "ay"]);
    }

    #[test]
    fn label_wins_over_name_when_both_are_present() {
        let xml = r#"<info>
            <channel_count>1</channel_count><nominal_srate>50</nominal_srate>
            <channel_format>float32</channel_format>
            <desc><channels>
              <channel><label>Fp1</label><name>ignored</name></channel>
            </channels></desc></info>"#;
        let s = parse_stream_header(1, xml.as_bytes()).unwrap();
        assert_eq!(s.channel_names, vec!["Fp1"]);
    }

    #[test]
    fn a_header_with_no_desc_is_padded_with_generated_names() {
        // Very common: a producer declaring nothing about its channels.
        let xml = r#"<info>
            <channel_count>3</channel_count><nominal_srate>250</nominal_srate>
            <channel_format>int16</channel_format></info>"#;
        let s = parse_stream_header(2, xml.as_bytes()).unwrap();
        assert_eq!(s.channel_names, vec!["Ch1", "Ch2", "Ch3"]);
        assert_eq!(s.channel_decl, vec![(String::new(), String::new()); 3]);
        assert_eq!(s.name, "Stream 2", "an unnamed stream falls back to its id");
        assert!(s.is_signal());
    }

    #[test]
    fn fewer_channel_entries_than_declared_are_padded() {
        let xml = r#"<info>
            <channel_count>3</channel_count><nominal_srate>250</nominal_srate>
            <channel_format>float32</channel_format>
            <desc><channels><channel><label>Fp1</label></channel></channels></desc></info>"#;
        let s = parse_stream_header(1, xml.as_bytes()).unwrap();
        assert_eq!(s.channel_names, vec!["Fp1", "Ch2", "Ch3"]);
    }

    #[test]
    fn more_channel_entries_than_declared_are_truncated() {
        // channel_count is authoritative — the sample block is laid out by it, so
        // trusting a longer <channels> list would desynchronise every sample.
        let xml = r#"<info>
            <channel_count>1</channel_count><nominal_srate>250</nominal_srate>
            <channel_format>float32</channel_format>
            <desc><channels>
              <channel><label>Fp1</label></channel>
              <channel><label>Fp2</label></channel>
            </channels></desc></info>"#;
        let s = parse_stream_header(1, xml.as_bytes()).unwrap();
        assert_eq!(s.channel_names, vec!["Fp1"]);
    }

    #[test]
    fn a_missing_nominal_srate_means_irregular() {
        let xml = r#"<info><channel_count>1</channel_count>
            <channel_format>string</channel_format></info>"#;
        let s = parse_stream_header(1, xml.as_bytes()).unwrap();
        assert_eq!(s.nominal_srate, 0.0);
        assert!(s.is_marker());
        assert!(!s.is_signal());
    }

    #[test]
    fn a_marker_stream_is_never_a_signal_even_with_a_rate() {
        // A rate-bearing string stream is still text; it can't be plotted.
        let xml = r#"<info><channel_count>1</channel_count>
            <nominal_srate>10</nominal_srate>
            <channel_format>string</channel_format></info>"#;
        let s = parse_stream_header(1, xml.as_bytes()).unwrap();
        assert!(!s.is_signal());
        assert!(s.is_marker());
    }

    #[test]
    fn a_zero_channel_stream_is_not_a_signal() {
        let xml = r#"<info><channel_count>0</channel_count>
            <nominal_srate>250</nominal_srate>
            <channel_format>float32</channel_format></info>"#;
        let s = parse_stream_header(1, xml.as_bytes()).unwrap();
        assert!(!s.is_signal());
    }

    #[test]
    fn missing_mandatory_fields_are_rejected() {
        for (xml, want) in [
            (r#"<info><nominal_srate>250</nominal_srate>
                <channel_format>float32</channel_format></info>"#, "channel_count"),
            (r#"<info><channel_count>1</channel_count>
                <nominal_srate>250</nominal_srate></info>"#, "channel_format"),
            (r#"<info><channel_count>abc</channel_count>
                <channel_format>float32</channel_format></info>"#, "channel_count"),
        ] {
            let e = parse_stream_header(1, xml.as_bytes()).unwrap_err().to_string();
            assert!(e.contains(want), "expected {want:?} in {e:?}");
        }
    }

    #[test]
    fn malformed_xml_is_rejected_not_panicked_on() {
        let e = parse_stream_header(1, b"<info><unclosed>").unwrap_err().to_string();
        assert!(e.contains("malformed header XML"), "{e}");
    }

    #[test]
    fn non_utf8_xml_is_rejected() {
        let e = parse_stream_header(1, &[0xFF, 0xFE, 0x00]).unwrap_err().to_string();
        assert!(e.contains("not UTF-8"), "{e}");
    }

    // ── the reuse that matters ────────────────────────────────────────────────

    #[test]
    fn channel_meta_resolves_through_the_shared_signal_layer() {
        let s = parse_stream_header(1, FULL.as_bytes()).unwrap();
        let meta = s.channel_meta();
        assert_eq!(meta.len(), 3);
        assert!(meta.iter().all(|m| m.kind == ChannelKind::Eeg));
        assert!(meta.iter().all(|m| m.unit_declared), "the stream declared microvolts");
        assert_eq!(meta[0].name, "Fp1");
    }

    #[test]
    fn an_imu_stream_resolves_as_accelerometer_not_microvolts() {
        // The whole reason semantics are shared with the live path: an accelerometer read
        // from a file must not be treated as EEG in µV.
        let xml = r#"<info>
            <name>ORN</name><type>Orientation</type>
            <channel_count>3</channel_count><nominal_srate>50</nominal_srate>
            <channel_format>float32</channel_format>
            <desc><channels>
              <channel><label>ax</label><type>ACC</type><unit>g</unit></channel>
              <channel><label>ay</label><type>ACC</type><unit>g</unit></channel>
              <channel><label>az</label><type>ACC</type><unit>g</unit></channel>
            </channels></desc></info>"#;
        let s = parse_stream_header(1, xml.as_bytes()).unwrap();
        let meta = s.channel_meta();
        assert!(meta.iter().all(|m| m.kind == ChannelKind::Accel), "got {:?}", meta[0].kind);
        assert!(meta.iter().all(|m| m.group == meta[0].group), "xyz must share a scale");
    }

    #[test]
    fn an_undeclared_channel_still_resolves_from_its_name() {
        // No <type>/<unit> anywhere — inference has only the name to go on.
        let xml = r#"<info><type>EEG</type>
            <channel_count>1</channel_count><nominal_srate>250</nominal_srate>
            <channel_format>float32</channel_format>
            <desc><channels><channel><label>Cz</label></channel></channels></desc></info>"#;
        let s = parse_stream_header(1, xml.as_bytes()).unwrap();
        let meta = s.channel_meta();
        assert_eq!(meta[0].kind, ChannelKind::Eeg);
        assert!(!meta[0].unit_declared, "nothing was declared, so the unit is our guess");
    }

    // ── stream footer ─────────────────────────────────────────────────────────

    #[test]
    fn a_full_footer_parses() {
        let xml = r#"<info>
            <sample_count>1000</sample_count>
            <measured_srate>249.87</measured_srate>
            <first_timestamp>10.5</first_timestamp>
            <last_timestamp>14.5</last_timestamp></info>"#;
        let f = parse_stream_footer(xml.as_bytes());
        assert_eq!(f.sample_count, Some(1000));
        assert_eq!(f.measured_srate, Some(249.87));
        assert_eq!(f.first_timestamp, Some(10.5));
        assert_eq!(f.last_timestamp, Some(14.5));
    }

    #[test]
    fn a_footer_is_best_effort() {
        // Nothing here is load-bearing — the samples are the truth — so a broken or empty
        // footer must never fail the file.
        assert_eq!(parse_stream_footer(b"<info/>"), StreamFooter::default());
        assert_eq!(parse_stream_footer(b"<broken"), StreamFooter::default());
        assert_eq!(parse_stream_footer(&[0xFF]), StreamFooter::default());
        let f = parse_stream_footer(b"<info><sample_count>nope</sample_count></info>");
        assert_eq!(f.sample_count, None);
    }
}
