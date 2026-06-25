//! Non-destructive edit overlay for a `Document`.
//!
//! The signal `source` stays read-only; all user edits live here and are applied
//! at render time (and, later, baked into a new file on save).  Slice 1 covers
//! annotations; channels / crop / filters will join `Edits` in later slices.

use crate::io::Annotation;

/// An editable annotation.  Carries a **stable `id`** so selection and drag
/// survive the re-sort that keeps `Edits::annotations` ordered by onset.
#[derive(Clone)]
pub(crate) struct AnnEdit {
    /// Stable selection id — survives the onset re-sort.
    pub id:         u64,
    pub onset_s:    f64,
    pub duration_s: f64,
    pub text:       String,
}

/// The full set of edits layered over a document's read-only source.
#[derive(Clone, Default)]
pub(crate) struct Edits {
    /// Editable markers, kept sorted by onset.
    pub annotations: Vec<AnnEdit>,
    /// Monotonic id source for new annotations.
    pub next_id:     u64,
}

impl Edits {
    /// Seed the editable annotations from a freshly parsed source set, assigning
    /// ids.  Called once when the background annotation parse completes.
    pub fn seed_annotations(&mut self, anns: &[Annotation]) {
        self.annotations = anns
            .iter()
            .enumerate()
            .map(|(i, a)| AnnEdit {
                id:         i as u64,
                onset_s:    a.onset_s,
                duration_s: a.duration_s,
                text:       a.text.clone(),
            })
            .collect();
        self.next_id = self.annotations.len() as u64;
    }

    /// Add a marker at `onset_s`, keeping the list onset-sorted.
    pub fn add_annotation(&mut self, onset_s: f64, text: String) {
        let id = self.next_id;
        self.next_id += 1;
        self.annotations.push(AnnEdit { id, onset_s, duration_s: 0.0, text });
        self.sort();
    }

    pub fn delete(&mut self, id: u64) {
        self.annotations.retain(|a| a.id != id);
    }

    pub fn set_text(&mut self, id: u64, text: String) {
        if let Some(a) = self.annotations.iter_mut().find(|a| a.id == id) {
            a.text = text;
        }
    }

    pub fn set_duration(&mut self, id: u64, duration_s: f64) {
        if let Some(a) = self.annotations.iter_mut().find(|a| a.id == id) {
            a.duration_s = duration_s.max(0.0);
        }
    }

    /// Move a marker's onset, re-sorting to preserve order (id stays stable).
    pub fn set_onset(&mut self, id: u64, onset_s: f64) {
        if let Some(a) = self.annotations.iter_mut().find(|a| a.id == id) {
            a.onset_s = onset_s.max(0.0);
        }
        self.sort();
    }

    fn sort(&mut self) {
        self.annotations
            .sort_by(|a, b| a.onset_s.partial_cmp(&b.onset_s).unwrap_or(std::cmp::Ordering::Equal));
    }
}
