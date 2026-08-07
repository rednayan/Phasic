//! Session clock: the pure time math that lets several live streams share one
//! timebase (multimodal-plan Phase B).
//!
//! Each live stream is its own [`crate::data::live::LiveRing`] with an independent
//! `index / sfreq` clock; on their own they have no common origin, so an EEG stream
//! and an IMU stream can't be lined up in time.  A *session* picks one stream as the
//! anchor (its first sample is session `t = 0`) and expresses every other stream as an
//! offset from it, measured on LSL's cross-stream clock (`time_correction`-corrected
//! timestamps).  This module is just the arithmetic — no UI, no IO, no LSL — so it is
//! unit-tested in isolation.

/// Where a stream's sample 0 sits on the session clock: the gap (s) between the
/// session origin and this stream's first sample, both measured on the shared LSL
/// local clock.  The anchor stream (whose first sample *is* the origin) gets `0.0`;
/// a stream that started later gets a positive offset.
pub fn display_origin(stream_first_local: f64, session_origin_local: f64) -> f64 {
    stream_first_local - session_origin_local
}

/// Re-express a leader view's local `view_x0` in a follower view's local frame, so
/// two linked panes show the *same instant* at their left edge despite different
/// stream origins.  Both origins are [`display_origin`] values; converting through
/// session time (`leader_x0 + leader_origin`) and back (`- follower_origin`) collapses
/// to a single add.  It is its own inverse: `relink_x0(relink_x0(x, a, b), b, a) == x`.
pub fn relink_x0(leader_x0: f64, leader_origin: f64, follower_origin: f64) -> f64 {
    leader_x0 + leader_origin - follower_origin
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn anchor_origin_is_zero() {
        // The stream that defines the session origin sits at t = 0.
        assert_eq!(display_origin(1234.5, 1234.5), 0.0);
    }

    #[test]
    fn later_stream_has_positive_origin() {
        // A stream whose first sample arrives 2.5 s after session t = 0.
        assert!((display_origin(1237.0, 1234.5) - 2.5).abs() < 1e-12);
    }

    #[test]
    fn relink_identity_when_origins_match() {
        // Two streams sharing an origin need no shift.
        assert_eq!(relink_x0(7.0, 3.0, 3.0), 7.0);
    }

    #[test]
    fn relink_shifts_by_origin_difference() {
        // Leader origin 0 (anchor), follower origin 2.5: the same instant is 2.5 s
        // *earlier* in the follower's local frame.
        assert!((relink_x0(10.0, 0.0, 2.5) - 7.5).abs() < 1e-12);
    }

    #[test]
    fn relink_round_trips() {
        // Leader → follower → leader returns the original x0 for arbitrary origins.
        let (x, a, b) = (12.4, 0.0, 3.7);
        let there = relink_x0(x, a, b);
        let back  = relink_x0(there, b, a);
        assert!((back - x).abs() < 1e-12);
    }
}
