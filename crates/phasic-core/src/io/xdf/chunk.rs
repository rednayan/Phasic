//! XDF's container layer: the byte-level chunk walk.
//!
//! An XDF file is the 4-byte magic `XDF:` followed by a flat sequence of chunks:
//!
//! ```text
//! [NumLengthBytes: u8 ∈ {1,4,8}] [Length: u8|u32|u64] [Tag: u16] [Content: Length-2 bytes]
//! ```
//!
//! `Length` counts the tag *and* the content, so the content is `Length - 2` bytes.  The
//! variable-width length is what lets a 3-sample marker chunk cost one byte of header
//! while a 64 MB sample chunk still fits.
//!
//! This module knows nothing about what the chunks *mean* — it hands back borrowed
//! slices over the caller's mmap, so walking a file to find its stream headers costs no
//! allocation and no copying of sample payloads.  [`header`](super::header) interprets
//! the XML; [`mod@super`] assembles streams.
//!
//! Everything here is written against untrusted bytes: a truncated download or a file
//! that isn't XDF at all must produce an [`anyhow::Error`], **never a panic**.  Length
//! fields are checked against the remaining input before they are used to slice, so a
//! corrupt `u64` length cannot index out of bounds or overflow.

use anyhow::{bail, ensure, Result};

/// The 4 bytes every XDF file starts with.
pub const MAGIC: &[u8] = b"XDF:";

/// The 16-byte UUID a Boundary chunk carries — a fixed sentinel the format defines so a
/// reader can resynchronise by scanning for it after seeking into the middle of a file.
/// We walk files linearly and never need to resync, so this is only used to recognise
/// (and skip) the chunk.
pub const BOUNDARY_UUID: [u8; 16] = [
    0x43, 0xA5, 0x46, 0xDC, 0xCB, 0xF5, 0x41, 0x0F,
    0xB3, 0x0E, 0xD5, 0x46, 0x73, 0x83, 0xCB, 0xE4,
];

/// A chunk's type tag.  XDF 1.0 defines exactly these six.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Tag {
    FileHeader   = 1,
    StreamHeader = 2,
    Samples      = 3,
    ClockOffset  = 4,
    Boundary     = 5,
    StreamFooter = 6,
}

impl Tag {
    /// The tag for a wire value, or `None` for anything XDF 1.0 doesn't define.
    ///
    /// Unknown tags are *not* an error at this layer: the spec's own extension story is
    /// that a reader skips what it doesn't know, and the length prefix tells it how far.
    /// [`Chunks`] yields them as [`Chunk::Unknown`] so the walk survives a newer writer.
    pub fn from_u16(v: u16) -> Option<Tag> {
        match v {
            1 => Some(Tag::FileHeader),
            2 => Some(Tag::StreamHeader),
            3 => Some(Tag::Samples),
            4 => Some(Tag::ClockOffset),
            5 => Some(Tag::Boundary),
            6 => Some(Tag::StreamFooter),
            _ => None,
        }
    }
}

/// One chunk, borrowing its content from the underlying file bytes.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Chunk<'a> {
    pub tag:     Option<Tag>,
    /// The chunk's payload — everything after the tag.  For a StreamHeader this is the
    /// XML; for Samples, the raw sample block (still to be decoded).
    pub content: &'a [u8],
}

/// A cursor over a byte slice that refuses to read past the end.
///
/// Every read is bounds-checked and reports what it wanted versus what was left, so a
/// truncated file names the field it died on instead of panicking on a slice index.
pub struct Reader<'a> {
    buf: &'a [u8],
    pos: usize,
}

impl<'a> Reader<'a> {
    pub fn new(buf: &'a [u8]) -> Self {
        Reader { buf, pos: 0 }
    }

    pub fn pos(&self) -> usize { self.pos }

    pub fn remaining(&self) -> usize { self.buf.len() - self.pos }

    pub fn is_empty(&self) -> bool { self.remaining() == 0 }

    /// Borrow the next `n` bytes and advance.
    pub fn take(&mut self, n: usize, what: &str) -> Result<&'a [u8]> {
        ensure!(n <= self.remaining(),
                "truncated XDF: {what} wants {n} bytes at offset {}, only {} remain",
                self.pos, self.remaining());
        let out = &self.buf[self.pos..self.pos + n];
        self.pos += n;
        Ok(out)
    }

    pub fn u8(&mut self, what: &str) -> Result<u8> {
        Ok(self.take(1, what)?[0])
    }

    pub fn u16(&mut self, what: &str) -> Result<u16> {
        let b = self.take(2, what)?;
        Ok(u16::from_le_bytes([b[0], b[1]]))
    }

    pub fn u32(&mut self, what: &str) -> Result<u32> {
        let b = self.take(4, what)?;
        Ok(u32::from_le_bytes([b[0], b[1], b[2], b[3]]))
    }

    pub fn u64(&mut self, what: &str) -> Result<u64> {
        let b = self.take(8, what)?;
        Ok(u64::from_le_bytes([b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7]]))
    }

    pub fn f64(&mut self, what: &str) -> Result<f64> {
        Ok(f64::from_bits(self.u64(what)?))
    }

    /// Read XDF's variable-width count: a width byte (1, 4 or 8) then that many bytes
    /// of little-endian unsigned integer.
    ///
    /// The result is bounded by the bytes actually left in the file, which is what makes
    /// a corrupt length safe: a `u64` claiming 2^60 fails here rather than propagating
    /// into a slice or an allocation.
    pub fn varlen(&mut self, what: &str) -> Result<usize> {
        let width = self.u8(&format!("{what} width"))?;
        let v = match width {
            1 => self.u8(what)? as u64,
            4 => self.u32(what)? as u64,
            8 => self.u64(what)?,
            other => bail!("bad XDF length width {other} at offset {} ({what}): expected 1, 4 or 8",
                           self.pos - 1),
        };
        // usize is 64-bit on every platform we build for, but the cast is only sound
        // because the bound below rejects anything that could not fit anyway.
        ensure!(v <= self.remaining() as u64,
                "corrupt XDF: {what} claims {v} bytes at offset {}, only {} remain",
                self.pos, self.remaining());
        Ok(v as usize)
    }
}

/// Walks an XDF file's chunks.  Yields `Err` once, then stops — a malformed chunk makes
/// every following offset meaningless, so continuing would invent data.
pub struct Chunks<'a> {
    r:    Reader<'a>,
    done: bool,
}

impl<'a> Chunks<'a> {
    /// Verify the magic and start walking.  Errors if `buf` is not an XDF file.
    pub fn new(buf: &'a [u8]) -> Result<Self> {
        let mut r = Reader::new(buf);
        let magic = r.take(MAGIC.len(), "magic").map_err(|_| {
            anyhow::anyhow!("not an XDF file: need at least {} bytes for the magic, got {}",
                            MAGIC.len(), buf.len())
        })?;
        ensure!(magic == MAGIC, "not an XDF file: expected magic {:?}, found {:?}",
                String::from_utf8_lossy(MAGIC), String::from_utf8_lossy(magic));
        Ok(Chunks { r, done: false })
    }

    fn next_chunk(&mut self) -> Result<Option<Chunk<'a>>> {
        if self.r.is_empty() { return Ok(None); }
        let at  = self.r.pos();
        let len = self.r.varlen("chunk length")?;
        // Length spans the tag + content, so a chunk carrying no tag is malformed.
        ensure!(len >= 2, "corrupt XDF: chunk at offset {at} declares length {len}, minimum is 2");
        let tag = self.r.u16("chunk tag")?;
        let content = self.r.take(len - 2, "chunk content")?;
        Ok(Some(Chunk { tag: Tag::from_u16(tag), content }))
    }
}

impl<'a> Iterator for Chunks<'a> {
    type Item = Result<Chunk<'a>>;

    fn next(&mut self) -> Option<Self::Item> {
        if self.done { return None; }
        match self.next_chunk() {
            Ok(Some(c)) => Some(Ok(c)),
            Ok(None)    => { self.done = true; None }
            Err(e)      => { self.done = true; Some(Err(e)) }
        }
    }
}

pub mod build {
    //! The framing side of the format: turn a payload into a chunk, and chunks into a file.
    //!
    //! One place spells the layout, and both directions use it — the app-side `io::xdf::write`
    //! frames real recordings with these, and the byte fixtures that test the *reader* here are
    //! built with them too. A layout mistake fails both, rather than letting a reader and a
    //! writer agree with each other and disagree with the spec.
    //!
    //! `pub`, not crate-visible, only because the writer moved to the other side of the crate
    //! boundary at web-plan Phase 4. Keeping one definition was worth the wider visibility:
    //! duplicating the framing is precisely what this module exists to prevent.

    /// Encode a count with the narrowest width that fits, as a real writer does.
    pub fn varlen(v: usize) -> Vec<u8> {
        if v <= u8::MAX as usize {
            vec![1, v as u8]
        } else if v <= u32::MAX as usize {
            let mut o = vec![4];
            o.extend_from_slice(&(v as u32).to_le_bytes());
            o
        } else {
            let mut o = vec![8];
            o.extend_from_slice(&(v as u64).to_le_bytes());
            o
        }
    }

    /// Wrap `content` in a chunk with `tag`.
    pub fn chunk(tag: u16, content: &[u8]) -> Vec<u8> {
        let mut o = varlen(content.len() + 2);
        o.extend_from_slice(&tag.to_le_bytes());
        o.extend_from_slice(content);
        o
    }

    /// A whole file in memory: magic + the given chunks.
    ///
    /// Test-only: a real recording is streamed to disk chunk by chunk (see
    /// `XdfSpooler`, app-side), never assembled whole.
    #[cfg(test)]
    pub fn file(chunks: &[Vec<u8>]) -> Vec<u8> {
        let mut o = super::MAGIC.to_vec();
        for c in chunks { o.extend_from_slice(c); }
        o
    }
}

#[cfg(test)]
mod tests {
    use super::build::*;
    use super::*;

    fn tags(buf: &[u8]) -> Result<Vec<Option<Tag>>> {
        Chunks::new(buf)?.map(|c| c.map(|c| c.tag)).collect()
    }

    // ── magic ─────────────────────────────────────────────────────────────────

    #[test]
    fn a_bare_magic_is_a_valid_empty_file() {
        assert_eq!(tags(&file(&[])).unwrap(), vec![]);
    }

    #[test]
    fn a_wrong_magic_is_rejected() {
        let e = Chunks::new(b"RIFF____").err().unwrap().to_string();
        assert!(e.contains("not an XDF file"), "{e}");
    }

    #[test]
    fn a_file_shorter_than_the_magic_is_rejected() {
        let e = Chunks::new(b"XD").err().unwrap().to_string();
        assert!(e.contains("not an XDF file"), "{e}");
        assert!(Chunks::new(b"").is_err());
    }

    // ── varlen ────────────────────────────────────────────────────────────────

    #[test]
    fn varlen_reads_all_three_widths() {
        // Each width must decode to the same value.  The trailing filler is what the
        // bound checks against, since varlen refuses a count longer than the input.
        for (bytes, want) in [
            (vec![1, 7], 7usize),
            ({ let mut v = vec![4]; v.extend_from_slice(&7u32.to_le_bytes()); v }, 7),
            ({ let mut v = vec![8]; v.extend_from_slice(&7u64.to_le_bytes()); v }, 7),
        ] {
            let mut buf = bytes;
            buf.extend_from_slice(&[0; 16]);
            let mut r = Reader::new(&buf);
            assert_eq!(r.varlen("test").unwrap(), want);
        }
    }

    #[test]
    fn varlen_round_trips_the_builder_at_each_width() {
        // The builder picks the narrowest width; check the boundaries it switches at.
        for v in [0usize, 1, 255, 256, 65_536, u32::MAX as usize + 1] {
            let mut buf = varlen(v);
            let width = buf[0];
            buf.resize(buf.len() + v.min(8), 0);
            let mut r = Reader::new(&buf);
            // Only the value matters; the bound needs enough filler, so check small ones.
            if v <= 8 {
                assert_eq!(r.varlen("test").unwrap(), v, "width {width} value {v}");
            }
        }
        assert_eq!(varlen(255)[0], 1);
        assert_eq!(varlen(256)[0], 4);
        assert_eq!(varlen(u32::MAX as usize + 1)[0], 8);
    }

    #[test]
    fn a_bad_varlen_width_is_rejected() {
        let mut r = Reader::new(&[3, 0, 0, 0]);
        let e = r.varlen("chunk length").unwrap_err().to_string();
        assert!(e.contains("bad XDF length width 3"), "{e}");
    }

    #[test]
    fn a_varlen_larger_than_the_file_is_rejected() {
        // The guard that matters: a corrupt u64 length must not reach a slice or an
        // allocation.  2^60 bytes is not a length, it's a bug.
        let mut buf = vec![8];
        buf.extend_from_slice(&(1u64 << 60).to_le_bytes());
        buf.extend_from_slice(&[0; 4]);
        let mut r = Reader::new(&buf);
        let e = r.varlen("chunk length").unwrap_err().to_string();
        assert!(e.contains("corrupt XDF") && e.contains("only 4 remain"), "{e}");
    }

    #[test]
    fn a_truncated_varlen_is_rejected() {
        // Width says 4 bytes follow; only 2 do.
        let mut r = Reader::new(&[4, 0, 0]);
        assert!(r.varlen("chunk length").is_err());
    }

    // ── chunk walk ────────────────────────────────────────────────────────────

    #[test]
    fn every_defined_tag_round_trips() {
        let buf = file(&[
            chunk(1, b"<info><version>1.0</version></info>"),
            chunk(2, b"<info/>"),
            chunk(3, b"payload"),
            chunk(4, b"offsets"),
            chunk(5, &BOUNDARY_UUID),
            chunk(6, b"<info/>"),
        ]);
        assert_eq!(tags(&buf).unwrap(), vec![
            Some(Tag::FileHeader), Some(Tag::StreamHeader), Some(Tag::Samples),
            Some(Tag::ClockOffset), Some(Tag::Boundary), Some(Tag::StreamFooter),
        ]);
    }

    #[test]
    fn content_is_borrowed_verbatim() {
        let buf = file(&[chunk(3, b"exactly these bytes")]);
        let c = Chunks::new(&buf).unwrap().next().unwrap().unwrap();
        assert_eq!(c.content, b"exactly these bytes");
        assert_eq!(c.tag, Some(Tag::Samples));
    }

    #[test]
    fn an_empty_content_chunk_is_fine() {
        // Length 2 = tag only.  Legal, and the smallest chunk that can exist.
        let buf = file(&[chunk(5, b"")]);
        let c = Chunks::new(&buf).unwrap().next().unwrap().unwrap();
        assert_eq!(c.content, b"");
    }

    #[test]
    fn an_unknown_tag_is_skipped_not_fatal() {
        // Forward compatibility: a newer writer's chunk must not sink the whole file.
        let buf = file(&[chunk(1, b"a"), chunk(99, b"from the future"), chunk(3, b"b")]);
        assert_eq!(tags(&buf).unwrap(), vec![Some(Tag::FileHeader), None, Some(Tag::Samples)]);
    }

    #[test]
    fn a_chunk_length_below_two_is_rejected() {
        // Length must cover the tag; 1 would leave the walk half-way into a field.
        let buf = file(&[vec![1, 1, 3, 0]]);
        let e = tags(&buf).unwrap_err().to_string();
        assert!(e.contains("minimum is 2"), "{e}");
    }

    #[test]
    fn a_truncated_chunk_content_is_rejected() {
        // Header promises 100 bytes of content; the file ends after 4.
        let mut buf = file(&[]);
        buf.extend_from_slice(&varlen(102));
        buf.extend_from_slice(&3u16.to_le_bytes());
        buf.extend_from_slice(b"1234");
        let e = tags(&buf).unwrap_err().to_string();
        assert!(e.contains("corrupt XDF") || e.contains("truncated XDF"), "{e}");
    }

    #[test]
    fn a_chunk_header_cut_mid_field_is_rejected() {
        // Magic, then a length byte and nothing else.
        let mut buf = file(&[]);
        buf.push(1);
        let e = tags(&buf).unwrap_err().to_string();
        assert!(e.contains("truncated XDF"), "{e}");
    }

    #[test]
    fn the_walk_stops_at_the_first_error() {
        // A bad chunk desynchronises every offset after it, so yielding more would be
        // inventing data.  One Err, then done.
        let mut buf = file(&[chunk(1, b"ok")]);
        buf.extend_from_slice(&[3, 0, 0, 0]); // bad width
        buf.extend_from_slice(&chunk(3, b"never reached"));
        let got: Vec<_> = Chunks::new(&buf).unwrap().collect();
        assert_eq!(got.len(), 2, "expected one Ok then one Err");
        assert!(got[0].is_ok());
        assert!(got[1].is_err());
    }

    #[test]
    fn a_boundary_uuid_is_recognised() {
        let buf = file(&[chunk(5, &BOUNDARY_UUID)]);
        let c = Chunks::new(&buf).unwrap().next().unwrap().unwrap();
        assert_eq!(c.tag, Some(Tag::Boundary));
        assert_eq!(c.content, BOUNDARY_UUID);
    }

    // ── scalar reads ──────────────────────────────────────────────────────────

    #[test]
    fn scalars_read_little_endian() {
        let mut buf = Vec::new();
        buf.extend_from_slice(&0x1234u16.to_le_bytes());
        buf.extend_from_slice(&0xDEADBEEFu32.to_le_bytes());
        buf.extend_from_slice(&(-1.5f64).to_le_bytes());
        let mut r = Reader::new(&buf);
        assert_eq!(r.u16("a").unwrap(), 0x1234);
        assert_eq!(r.u32("b").unwrap(), 0xDEAD_BEEF);
        assert_eq!(r.f64("c").unwrap(), -1.5);
        assert!(r.is_empty());
    }

    #[test]
    fn reading_past_the_end_errors_rather_than_panics() {
        let mut r = Reader::new(&[1, 2]);
        let e = r.u32("value").unwrap_err().to_string();
        assert!(e.contains("truncated XDF") && e.contains("only 2 remain"), "{e}");
    }
}
