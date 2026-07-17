//! Developer performance overlay — Phase 6 (perf program), slice 1.
//!
//! Compiled ONLY with the `dev-profiler` feature; in a normal build this module
//! and its global allocator do not exist, so there is zero runtime cost:
//!
//! ```text
//! cargo run --features dev-profiler
//! ```
//!
//! This is Layer 1 of the perf program: an always-available HUD of the cheap,
//! continuous metrics you watch *while interacting* — frame timing, heap
//! allocations, and cache stats.  The deeper layers (a puffin flamegraph window
//! for per-scope CPU timing, and dhat for full heap profiling) are later slices;
//! decode/filter/tessellation timing breakdowns belong there, not here.
//!
//! Toggle the overlay at runtime with **F12**.

use std::alloc::{GlobalAlloc, Layout, System};
use std::collections::VecDeque;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use eframe::egui;
use crate::data::PlotCache;

// ── Counting allocator ──────────────────────────────────────────────────────
// Wraps the System allocator to count allocations and track live heap bytes.
// `Relaxed` is sufficient: these are monotonic statistics, not synchronization.

static ALLOC_COUNT: AtomicU64   = AtomicU64::new(0);
static ALLOC_BYTES: AtomicU64   = AtomicU64::new(0);
static LIVE_BYTES:  AtomicUsize = AtomicUsize::new(0);

/// `#[global_allocator]` shim installed by `main` under the `dev-profiler`
/// feature.  Forwards to the system allocator and tallies every allocation so
/// the HUD can show per-frame allocation churn and live heap size.
pub struct CountingAlloc;

unsafe impl GlobalAlloc for CountingAlloc {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        let p = System.alloc(layout);
        if !p.is_null() {
            ALLOC_COUNT.fetch_add(1, Ordering::Relaxed);
            ALLOC_BYTES.fetch_add(layout.size() as u64, Ordering::Relaxed);
            LIVE_BYTES.fetch_add(layout.size(), Ordering::Relaxed);
        }
        p
    }
    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        LIVE_BYTES.fetch_sub(layout.size(), Ordering::Relaxed);
        System.dealloc(ptr, layout);
    }
    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        let p = System.alloc_zeroed(layout);
        if !p.is_null() {
            ALLOC_COUNT.fetch_add(1, Ordering::Relaxed);
            ALLOC_BYTES.fetch_add(layout.size() as u64, Ordering::Relaxed);
            LIVE_BYTES.fetch_add(layout.size(), Ordering::Relaxed);
        }
        p
    }
    // Provide our own realloc (rather than the default alloc+copy+dealloc) so a
    // resize counts as one allocation and adjusts live bytes by the net change.
    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        let p = System.realloc(ptr, layout, new_size);
        if !p.is_null() {
            ALLOC_COUNT.fetch_add(1, Ordering::Relaxed);
            if new_size >= layout.size() {
                let grow = (new_size - layout.size()) as u64;
                ALLOC_BYTES.fetch_add(grow, Ordering::Relaxed);
                LIVE_BYTES.fetch_add(grow as usize, Ordering::Relaxed);
            } else {
                LIVE_BYTES.fetch_sub(layout.size() - new_size, Ordering::Relaxed);
            }
        }
        p
    }
}

// ── GL trace-layer counters ───────────────────────────────────────────────────
// Written by `ui::plot` deep in the paint path (which has no handle on the HUD) and
// read+reset by the HUD once a frame.  Statics rather than plumbing because this
// exists only in `dev-profiler` builds; `Relaxed` for the same reason as above.

/// Nanoseconds `ui::plot` spent building the GL vertex passes this frame — the CPU
/// half of the per-frame re-upload: the f64→f32 copy plus the `Vec` growth, summed
/// over every pane painted.  A plain CPU timer is honest here because the work is
/// pure CPU.  The *upload* half cannot be timed this way (the driver may defer the
/// copy) — ablate it with `GSIG_GL_NO_UPLOAD=1` and read the frame-time delta.
pub static GL_BUILD_NS: AtomicU64 = AtomicU64::new(0);

/// Bytes of vertex data handed to `plot_gl::draw` this frame — i.e. what the
/// per-frame re-upload pushes at the bus, which an append/ring VBO would replace
/// with just the new samples.
pub static GL_VERT_BYTES: AtomicU64 = AtomicU64::new(0);

/// Uploads the ablation actually skipped this frame.  Reported so a run can't quietly
/// measure nothing: the skip needs a lone pass (see `plot_gl::paint`), so with the ASR
/// ghost on it never fires — and a flat frame time would then read as "the upload is
/// free" when it simply never went away.  `0` here with the flag set means the run is
/// invalid, not that the upload is cheap.
pub static GL_UPLOADS_SKIPPED: AtomicU64 = AtomicU64::new(0);

/// `GSIG_GL_NO_UPLOAD=1` — the upload ablation (see [`GL_BUILD_NS`]).  When set,
/// `ui::plot_gl` skips the per-frame vertex re-upload whenever the resident buffer is
/// already the same size, which is the steady live state: the traces then freeze at
/// stale GPU data, but the frame time shows what the upload really costs — an upper
/// bound on what an append/ring VBO could recover.  **A measurement mode, not a
/// feature**: the picture is wrong on purpose, and it only exists in this build.
pub fn ablating_upload() -> bool {
    static FLAG: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *FLAG.get_or_init(|| std::env::var("GSIG_GL_NO_UPLOAD").as_deref() == Ok("1"))
}

// ── Per-frame stats gathered from App state ───────────────────────────────────

/// Stats about the focused pane's decoded cache.
#[derive(Default)]
pub struct FocusStats {
    pub channels:      usize,
    pub points:        usize,
    pub window_span_s: f64,
    pub view_width_s:  f64,
}

/// Everything the HUD reads from `App` once per frame (cheap to gather).
pub struct Stats {
    pub n_docs:      usize,
    pub n_panes:     usize,
    pub n_visible:   usize,
    pub n_pending:   usize,
    pub cache_bytes: usize,
    pub focus:       Option<FocusStats>,
}

/// Approximate heap footprint of a decoded cache (the big arrays only).
pub fn cache_bytes(c: &PlotCache) -> usize {
    let mut b = c.timestamps.len() * 8;
    b += c.n_points() * c.n_channels * 4;
    b += (c.data_min_uv.len() + c.data_max_uv.len()) * 8;
    for n in &c.channel_names { b += n.len(); }
    b
}

// ── HUD ───────────────────────────────────────────────────────────────────────

const SAMPLES: usize = 240; // frame-time history (~4 s at 60 fps)

/// Developer overlay state: frame-time history + previous allocation counters.
pub struct ProfilerHud {
    pub visible: bool,
    dt_hist:     VecDeque<f32>,
    scratch:     Vec<f32>, // reused so the HUD's own percentile sort allocates nothing
    prev_count:  u64,
    prev_bytes:  u64,
    // Once-per-second stderr log accumulators (so you needn't read the overlay
    // live — redirect stderr to a file and scroll while it records).
    last_log_t:     f64,
    acc_frames:     u32,
    acc_alloc:      u64,
    acc_alloc_peak: u64,
    acc_bytes:      u64,
    acc_gl_ns:      u64,
    acc_gl_bytes:   u64,
}

impl Default for ProfilerHud {
    fn default() -> Self {
        Self {
            visible:    true,
            dt_hist:    VecDeque::with_capacity(SAMPLES),
            scratch:    Vec::with_capacity(SAMPLES),
            prev_count: 0,
            prev_bytes: 0,
            last_log_t:     0.0,
            acc_frames:     0,
            acc_alloc:      0,
            acc_alloc_peak: 0,
            acc_bytes:      0,
            acc_gl_ns:      0,
            acc_gl_bytes:   0,
        }
    }
}

impl ProfilerHud {
    pub fn toggle(&mut self) { self.visible = !self.visible; }

    /// Record this frame's timing/allocation deltas and, if visible, paint the
    /// overlay.  Call once per frame, last, so it draws on top.
    pub fn draw(&mut self, ctx: &egui::Context, stats: &Stats) {
        let dt = ctx.input(|i| i.unstable_dt);
        if self.dt_hist.len() == SAMPLES { self.dt_hist.pop_front(); }
        self.dt_hist.push_back(dt);

        // Allocation deltas since the previous frame.
        let count = ALLOC_COUNT.load(Ordering::Relaxed);
        let bytes = ALLOC_BYTES.load(Ordering::Relaxed);
        let d_count = count.saturating_sub(self.prev_count);
        let d_bytes = bytes.saturating_sub(self.prev_bytes);
        self.prev_count = count;
        self.prev_bytes = bytes;
        let live = LIVE_BYTES.load(Ordering::Relaxed);

        // Take-and-reset: these accumulate across every pane painted this frame, so the
        // reading is "GL vertex work per frame", not per pane.
        let gl_ns      = GL_BUILD_NS.swap(0, Ordering::Relaxed);
        let gl_bytes   = GL_VERT_BYTES.swap(0, Ordering::Relaxed);
        let gl_skipped = GL_UPLOADS_SKIPPED.swap(0, Ordering::Relaxed);

        let (last_ms, mean_ms, p95_ms, max_ms) = self.frame_stats();
        let fps = if mean_ms > 0.0 { 1000.0 / mean_ms } else { 0.0 };

        // Emit a summary line to stderr once per second, aggregating the frames
        // since the last emit (so alloc/frame is a mean + peak, not one noisy
        // sample).  Redirect with `2> profile.log` to record a scroll session.
        self.acc_frames     += 1;
        self.acc_alloc      += d_count;
        self.acc_alloc_peak  = self.acc_alloc_peak.max(d_count);
        self.acc_bytes      += d_bytes;
        self.acc_gl_ns      += gl_ns;
        self.acc_gl_bytes   += gl_bytes;
        let now = ctx.input(|i| i.time);
        if now - self.last_log_t >= 1.0 {
            let f = self.acc_frames.max(1) as u64;
            let (ch, pts) = stats.focus.as_ref().map_or((0, 0), |x| (x.channels, x.points));
            eprintln!(
                "[hud] fps={fps:.1} frame_ms mean={mean_ms:.2} p95={p95_ms:.2} max={max_ms:.2} \
                 alloc/frame mean={} peak={} bytes/frame={} heap={} cache={} ch={ch} pts={pts} \
                 gl_build_ms={:.3} gl_verts/frame={}",
                self.acc_alloc / f, self.acc_alloc_peak,
                fmt_bytes((self.acc_bytes / f) as usize), fmt_bytes(live),
                fmt_bytes(stats.cache_bytes),
                (self.acc_gl_ns / f) as f64 / 1e6, fmt_bytes((self.acc_gl_bytes / f) as usize),
            );
            self.last_log_t     = now;
            self.acc_frames     = 0;
            self.acc_alloc      = 0;
            self.acc_alloc_peak = 0;
            self.acc_bytes      = 0;
            self.acc_gl_ns      = 0;
            self.acc_gl_bytes   = 0;
        }

        if !self.visible { return; }

        egui::Area::new(egui::Id::new("dev_profiler_hud"))
            .anchor(egui::Align2::RIGHT_TOP, egui::vec2(-8.0, 40.0))
            .interactable(false)
            .order(egui::Order::Foreground)
            .show(ctx, |ui| {
                egui::Frame::popup(ui.style())
                    .fill(egui::Color32::from_black_alpha(225))
                    .show(ui, |ui| {
                        ui.set_width(232.0);
                        ui.style_mut().override_text_style = Some(egui::TextStyle::Monospace);

                        heading(ui, "▌ PROFILER  (F12) · log→stderr 1/s");
                        row(ui, "fps",        &format!("{fps:6.1}"));
                        row(ui, "frame last", &format!("{last_ms:6.2} ms"));
                        row(ui, "frame mean", &format!("{mean_ms:6.2} ms"));
                        row(ui, "frame p95",  &format!("{p95_ms:6.2} ms"));
                        row(ui, "frame max",  &format!("{max_ms:6.2} ms"));

                        heading(ui, "gl trace layer");
                        row(ui, "build/frame", &format!("{:6.3} ms", gl_ns as f64 / 1e6));
                        row(ui, "verts/frame", &fmt_bytes(gl_bytes as usize));
                        if ablating_upload() {
                            let (msg, col) = if gl_skipped > 0 {
                                ("NO_UPLOAD: skipping\n(traces stale — timing only)", egui::Color32::from_rgb(255, 180, 80))
                            } else {
                                ("NO_UPLOAD: NOT skipping!\nturn the ASR ghost off\n(needs a single pass)", egui::Color32::from_rgb(255, 90, 90))
                            };
                            ui.label(egui::RichText::new(msg).color(col).small());
                        }

                        heading(ui, "memory");
                        row(ui, "alloc/frame", &format!("{d_count:6}"));
                        row(ui, "bytes/frame", &fmt_bytes(d_bytes as usize));
                        row(ui, "live heap",   &fmt_bytes(live));

                        heading(ui, "data / cache");
                        row(ui, "documents",   &format!("{:6}", stats.n_docs));
                        row(ui, "panes",       &format!("{:6}", stats.n_panes));
                        row(ui, "visible",     &format!("{:6}", stats.n_visible));
                        row(ui, "pending dec", &format!("{:6}", stats.n_pending));
                        row(ui, "cache mem",   &fmt_bytes(stats.cache_bytes));

                        if let Some(f) = &stats.focus {
                            heading(ui, "focused pane");
                            row(ui, "channels", &format!("{:6}", f.channels));
                            row(ui, "points/ch", &format!("{:6}", f.points));
                            row(ui, "window",   &format!("{:6.2} s", f.window_span_s));
                            row(ui, "view",     &format!("{:6.2} s", f.view_width_s));
                        }
                    });
            });

        // Keep repainting so the HUD stays live; this pins rendering at full
        // rate while the overlay is open, which is what you want when profiling
        // (you see steady-state render cost, not the idle-throttled rate).
        ctx.request_repaint();
    }

    /// (last, mean, p95, max) frame times in ms.  Reuses `scratch` for the
    /// percentile sort so the HUD itself contributes no per-frame allocation.
    fn frame_stats(&mut self) -> (f32, f32, f32, f32) {
        if self.dt_hist.is_empty() { return (0.0, 0.0, 0.0, 0.0); }
        let last = *self.dt_hist.back().unwrap() * 1000.0;
        let mean = self.dt_hist.iter().sum::<f32>() / self.dt_hist.len() as f32 * 1000.0;
        self.scratch.clear();
        self.scratch.extend(self.dt_hist.iter().map(|s| s * 1000.0));
        self.scratch.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
        let p95 = self.scratch[((self.scratch.len() as f32 * 0.95) as usize).min(self.scratch.len() - 1)];
        let max = *self.scratch.last().unwrap();
        (last, mean, p95, max)
    }
}

fn heading(ui: &mut egui::Ui, text: &str) {
    ui.add_space(4.0);
    ui.label(egui::RichText::new(text).color(egui::Color32::from_rgb(120, 200, 255)).strong());
}

fn row(ui: &mut egui::Ui, label: &str, value: &str) {
    ui.horizontal(|ui| {
        ui.label(egui::RichText::new(format!("{label:<12}")).color(egui::Color32::GRAY));
        ui.label(egui::RichText::new(value).color(egui::Color32::WHITE));
    });
}

fn fmt_bytes(b: usize) -> String {
    const KIB: usize = 1 << 10;
    const MIB: usize = 1 << 20;
    const GIB: usize = 1 << 30;
    if b >= GIB { format!("{:6.2} GiB", b as f64 / GIB as f64) }
    else if b >= MIB { format!("{:6.2} MiB", b as f64 / MIB as f64) }
    else if b >= KIB { format!("{:6.2} KiB", b as f64 / KIB as f64) }
    else { format!("{b:6} B") }
}
