//! A small generic for the app's background-computed, key-invalidated caches
//! (spectrum, spectrogram, bad-channel, ERP, ICA): the completed value, the worker
//! channel it arrives on, and the key it was built for — bundled together.
//!
//! This collapses five hand-rolled `x` / `x_rx` / `x_for` field-triples on
//! [`Document`](super::document::Document) and their byte-identical
//! `ensure`/`poll` guard boilerplate into one place.  It is also the single seam a
//! future live/streaming incremental update will hook into.
//!
//! ASR is deliberately *not* built on this: its cleaned output is a materialized
//! alternate `SignalSource` (not a keyed value) with its own progress channel.

use std::sync::Arc;
use std::sync::mpsc::{Receiver, TryRecvError};

/// A background cache slot keyed by `K`, holding a shared `Arc<V>` value.
pub(crate) struct BgCache<K, V> {
    /// The most recently completed value (panes hold `Arc` clones).
    pub value: Option<Arc<V>>,
    /// The worker channel, present only while a build is in flight.
    pub rx:    Option<Receiver<V>>,
    /// The key the current value / in-flight build corresponds to.
    pub key:   Option<K>,
}

impl<K, V> Default for BgCache<K, V> {
    fn default() -> Self { Self { value: None, rx: None, key: None } }
}

impl<K: PartialEq, V> BgCache<K, V> {
    /// True when the cache already holds — or is already building — the value for
    /// `key`, so `ensure_*` can early-return instead of spawning a duplicate build.
    pub fn is_current(&self, key: &K) -> bool {
        self.key.as_ref() == Some(key) && (self.value.is_some() || self.rx.is_some())
    }

    /// Record that a build for `key` has started on `rx`, dropping any stale value
    /// (so the pane shows "computing") and superseding an older in-flight build.
    pub fn begin(&mut self, key: K, rx: Receiver<V>) {
        self.key = Some(key);
        self.value = None;
        self.rx = Some(rx);
    }

    /// Drain the worker channel.  Returns `true` when the UI should repaint: a new
    /// value landed, or a build is still in flight (keep the spinner animating).
    pub fn poll(&mut self) -> bool {
        let Some(rx) = self.rx.as_ref() else { return false };
        match rx.try_recv() {
            Ok(v) => { self.value = Some(Arc::new(v)); self.rx = None; true }
            Err(TryRecvError::Empty) => true,
            Err(TryRecvError::Disconnected) => { self.rx = None; false }
        }
    }

    /// Drop the cached value and any in-flight build (keeps the key), forcing the
    /// next `ensure_*` to rebuild — used when the underlying source is swapped.
    pub fn invalidate(&mut self) {
        self.value = None;
        self.rx = None;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn lifecycle_current_begin_poll_invalidate() {
        let mut c: BgCache<u32, i64> = BgCache::default();
        assert!(!c.is_current(&1), "empty cache is never current");

        let (tx, rx) = std::sync::mpsc::channel();
        c.begin(1, rx);
        assert!(c.is_current(&1), "current while building");
        assert!(!c.is_current(&2), "a different key is not current");

        tx.send(42).unwrap();
        assert!(c.poll(), "value arrival requests a repaint");
        assert_eq!(c.value.as_deref(), Some(&42));
        assert!(c.rx.is_none(), "channel dropped once drained");
        assert!(c.is_current(&1), "current with a value present");
        assert!(!c.poll(), "no channel ⇒ no repaint");

        c.invalidate();
        assert!(!c.is_current(&1), "invalidated ⇒ needs rebuild");
        assert_eq!(c.key, Some(1), "key retained across invalidate");
    }

    #[test]
    fn disconnected_channel_clears_build() {
        let mut c: BgCache<u32, i64> = BgCache::default();
        let (tx, rx) = std::sync::mpsc::channel::<i64>();
        c.begin(7, rx);
        drop(tx); // worker died without sending
        assert!(!c.poll(), "a dead channel does not request a repaint");
        assert!(c.rx.is_none());
        assert!(!c.is_current(&7), "no value + no build ⇒ not current");
    }
}
