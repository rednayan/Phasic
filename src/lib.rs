//! Phasic library crate.
//!
//! All functionality lives here so it can be exercised by tests *and* by the
//! `benches/` performance suite (a separate crate that can only link a library
//! target, not a binary).  `src/main.rs` is a thin shim that calls [`run`].

pub mod app;
pub mod asr;
pub mod data;
pub mod dsp;
pub mod ica;
// Model inference, as a whole — see the `onnx` feature in Cargo.toml. A default build carries
// none of it.
#[cfg(feature = "onnx")]
pub mod infer;
pub mod interp;
pub mod io;
// Moved wholesale to `phasic-core`; re-exported under their old names so every
// `crate::{format,montage,signal}::…` path in the shell keeps resolving.
pub use phasic_core::{bci, format, linalg, montage, signal};
pub mod paths;
pub mod profile;
#[cfg(feature = "dev-profiler")]
pub mod profiler;
pub mod recipe;
#[cfg(feature = "onnx")]
pub mod script;
pub mod topo;
pub mod ui;
#[cfg(feature = "updater")]
pub mod update;

/// Launch the GUI: build the eframe app, apply the theme, restore persisted
/// state.  Blocks until the window closes.
pub fn run() -> eframe::Result<()> {
    let mut viewport = eframe::egui::ViewportBuilder::default()
        .with_title("Phasic")
        .with_inner_size([1280.0, 720.0])
        .with_maximized(true);
    // Window / taskbar icon, rasterised from the brand SVG (absent → platform default).
    if let Some(icon) = ui::window_icon::load() {
        viewport = viewport.with_icon(icon);
    }

    #[allow(unused_mut)]
    let mut options = eframe::NativeOptions {
        viewport,
        // Don't let a previously persisted smaller window rect override `.with_maximized(true)`
        // (app state like theme & recent files still persists via `cc.storage`).
        persist_window: false,
        // A depth buffer so the 3D topomap pane can depth-test its head mesh.  eframe maps
        // this bit count onto `TextureFormat::Depth24Plus` for the wgpu render pass — which
        // is the format `ui::topo3d_wgpu`'s pipeline must declare to match.
        depth_buffer: ui::gpu::DEPTH_BITS,
        renderer: eframe::Renderer::Wgpu,
        ..Default::default()
    };
    // `PHASIC_NO_VSYNC=1` uncaps the frame loop so the HUD's `frame_ms` reads real work
    // rather than the refresh period — see `profiler::no_vsync`.  A measurement mode:
    // it exists only in a `dev-profiler` build, and vsync stays on for everyone else.
    #[cfg(feature = "dev-profiler")]
    if profiler::no_vsync() {
        options.vsync = false;
    }
    eframe::run_native(
        "Phasic",
        options,
        Box::new(|cc| {
            cc.egui_ctx.send_viewport_cmd(eframe::egui::ViewportCommand::Maximized(true));
            ui::theme::install_fonts(&cc.egui_ctx);
            let mut app = app::App::default();
            // Whether the wgpu render state came up.  Normally always true — eframe fails to
            // launch without it — but the plot honours `false` by taking its CPU polyline
            // painter rather than submitting a callback nothing will run.
            app.wgpu = cc.wgpu_render_state.is_some();
            // The GPU layers build their pipelines lazily, but the colour format they must
            // match is only readable here — so stash it now (see `ui::gpu`).
            if let Some(rs) = &cc.wgpu_render_state {
                ui::gpu::install(rs);
            }
            if let Some(storage) = cc.storage {
                app.load_persisted(storage);
            }
            // Apply the ground the persisted mode resolves to (consulting the OS
            // for `Auto`); `App::update` keeps it in sync if either changes.
            ui::theme::apply(&cc.egui_ctx, app.theme_mode.is_dark(&cc.egui_ctx));
            // Recordings and BIDS dataset folders named on the command line open at
            // startup — what a desktop association (double-clicking a `.edf`) and a
            // scripted launch both expect.
            let mut dirs:  Vec<std::path::PathBuf> = Vec::new();
            let mut files: Vec<std::path::PathBuf> = Vec::new();
            for p in std::env::args_os().skip(1).map(std::path::PathBuf::from) {
                if p.is_dir() {
                    dirs.push(p);
                } else if p.is_file() {
                    files.push(p);
                }
            }
            for dir in dirs {
                app.open_dataset(&dir);
            }
            if !files.is_empty() {
                app.open_paths(files);
            }
            Ok(Box::new(app))
        }),
    )
}
