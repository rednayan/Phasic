//! The signal-trace geometry model — what the GPU trace layer draws, independent of which
//! GPU API draws it.  `ui::plot_gl` (OpenGL) and `ui::plot_wgpu` (wgpu) are two renderings
//! of exactly this data; everything here is pure and unit-tested.
//!
//! **Why a GPU layer at all:** CPU polyline tessellation scales with total points drawn each
//! frame; at 64–256 channels that becomes the wall.  Here the visible window's samples go
//! straight into a vertex buffer and the vertex shader maps (time, µV) → clip space via
//! uniforms, so the cost is one upload + one draw per channel.
//!
//! **Anti-aliasing:** GL/GPU line primitives are useless here — core-profile drivers clamp
//! line width to 1px and ignore line smoothing, giving hard, aliased traces.  Instead every
//! segment is drawn as an **instanced capsule**: a quad covering the segment plus a
//! half-width margin all round ([`QUAD`], [`half_px`]), with the fragment shader computing
//! the true **distance from the pixel to the segment** and feathering the alpha by it.
//!
//! Distance-to-segment is exact at any angle, which is the whole point.  The previous design
//! expanded the polyline into a mitred triangle-strip ribbon and derived coverage from an
//! interpolated edge parameter — that silently assumes the ribbon is locally a rectangle.  At
//! a steep spike (a big artefact in the signal) the miter stretches the edge vertices far past
//! the nominal half-width, the assumption breaks, and the trace renders **fat, pale and washed
//! out** right where it should be sharpest.  Measuring the real distance instead cannot break
//! that way, and round joins + round caps fall out for free — no miter, no cap geometry, no
//! special cases.
//!
//! It is also much leaner: the buffer holds just `(t, µV)` per point (2 floats), and the
//! shader derives each quad from its two endpoints — the two consecutive points are fed to the
//! same draw as instanced attributes read from the same buffer at a one-point offset.
//! Overlapping capsules do double-blend their AA fringe at a join, which fills the joint rather
//! than gapping it; the slight extra density there is invisible next to the artefact it
//! replaces.

/// Phosphor "trail" intensity for the live-following view — how strongly older ink is
/// dimmed toward the write head, an oscilloscope look.  Purely a GPU render knob (the
/// CPU fallback ignores it); it never touches the samples.  `Off` leaves every trace at
/// full brightness (what files and paused views always get); `Subtle` is a gentle fade
/// across the whole window; `Dramatic` is a short bright trail behind a mostly-dark page.
#[derive(Clone, Copy, PartialEq, Eq, Default, Debug)]
pub enum Phosphor {
    Off,
    #[default]
    Subtle,
    Dramatic,
}

impl Phosphor {
    /// `(floor, decay_frac)`: the minimum brightness fully-aged ink keeps (`1.0` = no
    /// fade), and the decay length as a fraction of the visible span — ink that old sits
    /// at `floor`, everything older stays there.  Consumed by the shader via [`Xform`].
    pub fn params(self) -> (f32, f32) {
        match self {
            Phosphor::Off => (1.0, 1.0),        // floor 1 → mix() is a no-op
            Phosphor::Subtle => (0.30, 1.0),    // dims to 55% across the whole page
            Phosphor::Dramatic => (0.10, 0.40), // bright only in the trailing 40%
        }
    }

    /// Width (px) of the sweep write-head's leading glow — widens with the trail drama so
    /// the cursor reads as brighter when the fade behind it is stronger.
    pub fn glow_px(self) -> f32 {
        match self {
            Phosphor::Off => 8.0,
            Phosphor::Subtle => 10.0,
            Phosphor::Dramatic => 16.0,
        }
    }

    /// Cycle Off → Subtle → Dramatic → Off (for a one-click toggle, if ever wanted).
    pub fn next(self) -> Self {
        match self {
            Phosphor::Off => Phosphor::Subtle,
            Phosphor::Subtle => Phosphor::Dramatic,
            Phosphor::Dramatic => Phosphor::Off,
        }
    }

    pub fn label(self) -> &'static str {
        match self {
            Phosphor::Off => "Off",
            Phosphor::Subtle => "Subtle",
            Phosphor::Dramatic => "Dramatic",
        }
    }
}

/// Floats per point in the buffer: `[t, v]` — the **raw** sample (time since the pass
/// epoch, mean-subtracted µV).  That's all: the shader derives each segment's quad
/// from consecutive points, so there is no per-vertex geometry to store.
///
/// Deliberately viewport-independent: no pan offset, no gain, no channel stacking is
/// baked in — the vertex shader applies all of that from uniforms ([`Xform`],
/// [`Chan`]).  So panning and changing the gain are *uniform-only* changes that reuse
/// the buffer as-is, and only new samples (or a re-decode) dirty it.
pub const VERT_STRIDE: usize = 2;

/// Bytes per point in the vertex buffer — the stride both backends bind with, and the unit
/// a channel's `first` index is measured in.
pub const POINT_BYTES: usize = VERT_STRIDE * std::mem::size_of::<f32>();

/// Capsule half-extent (px): the opaque core half-width plus the feather margin.  A
/// pixel within `CORE_HALF_PX` of the segment is fully covered; coverage then ramps to
/// zero over the next `FEATHER_PX`.
pub const CORE_HALF_PX: f32 = 0.75; // → ~1.5px solid line, matching the old CPU stroke.
pub const FEATHER_PX: f32 = 1.0; // AA falloff.

/// Total half-extent the quad is expanded by, in both axes (so it also covers the round caps).
pub fn half_px() -> f32 {
    CORE_HALF_PX + FEATHER_PX
}

/// The unit quad each segment is instanced over: `x` runs along the segment (0 → 1),
/// `y` across it (−1 / +1).  The shader expands it by the capsule half-extent in both
/// axes, so the quad also covers the round caps.  Drawn as a triangle strip.
pub const QUAD: [f32; 8] = [0.0, -1.0, 0.0, 1.0, 1.0, -1.0, 1.0, 1.0];

/// One channel's polyline within a pass: the range of points it owns, and the stacking
/// offset (µV) its row sits at.  The offset is a shader uniform rather than baked into
/// the points, so a channel can be re-stacked without re-uploading.  `count` is a
/// *point* count; the draw issues `count - 1` segment instances.
pub struct Chan {
    pub first: i32,
    pub count: i32,
    pub offset: f32,
    /// Per-channel display gain (its group's vertical scale).  Multiplies the global gain;
    /// `1.0` for a single-modality document.
    pub gain: f32,
}

/// One draw pass: a colour plus a flat interleaved vertex buffer (see
/// [`VERT_STRIDE`]) and the per-channel strips into it.
pub struct Pass {
    /// Premultiplied RGBA in `0.0..=1.0` (matches egui's premultiplied pipeline).
    pub color: [f32; 4],
    pub verts: Vec<f32>,
    pub chans: Vec<Chan>,
}

/// The (raw sample) → NDC mapping for a frame, supplied as shader uniforms.  Times
/// are relative to the pass epoch (the decoded window start), so `f32` keeps full
/// precision even on long recordings.
pub struct Xform {
    /// Window start, relative to the vertex epoch (s).
    pub x0: f32,
    /// Window width (s).
    pub x_span: f32,
    /// Plot's µV extent (already includes the channel stack).
    pub y_lo: f32,
    pub y_hi: f32,
    /// Vertical gain applied to the raw µV samples.
    pub amp: f32,
    /// Live write-head position (s, relative to the vertex epoch): the newest ink, which
    /// the phosphor fade brightens toward.  Ignored when `floor == 1.0`.
    pub head: f32,
    /// Phosphor decay length (s): ink `head - phosphor` seconds old reaches `floor`
    /// brightness; anything older stays there.  `<= 0` disables the fade.
    pub phosphor: f32,
    /// Minimum brightness of fully-aged ink (`0..=1`).  `1.0` = no fade — the default for
    /// files and paused views, where every trace stays uniformly lit as before.
    pub floor: f32,
}

#[cfg(test)]
mod tests {
    use super::Phosphor;

    #[test]
    fn off_is_a_no_op() {
        // floor 1.0 makes the shader's mix(1, floor, f) ≡ 1 for any age — traces stay
        // fully lit, exactly as before the phosphor path existed.
        let (floor, _) = Phosphor::Off.params();
        assert_eq!(floor, 1.0);
    }

    #[test]
    fn drama_increases_monotonically() {
        // More dramatic → darker fully-aged ink (lower floor) and a shorter bright trail
        // (smaller decay fraction).  Off keeps everything lit.
        let (off_floor, _) = Phosphor::Off.params();
        let (sub_floor, sub_frac) = Phosphor::Subtle.params();
        let (dram_floor, dram_frac) = Phosphor::Dramatic.params();
        assert!(
            off_floor > sub_floor && sub_floor > dram_floor,
            "floor must drop with drama"
        );
        assert!(sub_frac > dram_frac, "bright trail must shorten with drama");
        for (_, frac) in [Phosphor::Off, Phosphor::Subtle, Phosphor::Dramatic].map(|p| p.params()) {
            assert!(
                frac > 0.0,
                "decay fraction must be positive to avoid a divide-by-zero fade"
            );
        }
    }

    #[test]
    fn next_cycles_through_all_three() {
        assert_eq!(Phosphor::Off.next(), Phosphor::Subtle);
        assert_eq!(Phosphor::Subtle.next(), Phosphor::Dramatic);
        assert_eq!(Phosphor::Dramatic.next(), Phosphor::Off);
    }

    #[test]
    fn glow_widens_with_drama() {
        assert!(Phosphor::Dramatic.glow_px() > Phosphor::Subtle.glow_px());
        assert!(Phosphor::Subtle.glow_px() > Phosphor::Off.glow_px());
    }

    #[test]
    fn a_capsule_covers_its_feather() {
        // The quad is expanded by the *total* half-extent, so the AA ramp has somewhere to
        // rasterise; expanding by the core alone would clip the feather to a hard edge.
        assert!(super::half_px() > super::CORE_HALF_PX);
        assert_eq!(super::half_px(), super::CORE_HALF_PX + super::FEATHER_PX);
    }

    #[test]
    fn point_bytes_matches_the_stride() {
        assert_eq!(super::POINT_BYTES, 8);
    }
}
