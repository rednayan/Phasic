//! Phasic library crate.
//!
//! All functionality lives here so it can be exercised by tests *and* by the
//! `benches/` performance suite (a separate crate that can only link a library
//! target, not a binary).  `src/main.rs` is a thin shim that calls [`run`].

pub mod app;
pub mod asr;
pub mod data;
pub mod dsp;
pub mod format;
pub mod ica;
pub mod infer;
pub mod interp;
pub mod io;
pub mod montage;
#[cfg(feature = "dev-profiler")]
pub mod profiler;
pub mod recipe;
pub mod signal;
pub mod topo;
pub mod ui;

/// Which GPU backend the raw-GPU layers (`ui::plot_*`, `ui::topo3d*`) run on.  Both are
/// compiled into the binary, so this is a startup choice rather than a build flag — if wgpu
/// misbehaves on some driver, `PHASIC_RENDERER=glow` gets the OpenGL path back with no rebuild:
///
/// ```text
/// PHASIC_RENDERER=wgpu   # Vulkan / Metal / DX12 (falling back to GLES) — the default
/// PHASIC_RENDERER=glow   # the legacy OpenGL 3.3 path
/// ```
///
/// An unrecognised value is ignored (with a note on stderr) rather than refusing to start —
/// a typo in an env var must never cost someone their viewer.
fn renderer() -> eframe::Renderer {
    match std::env::var("PHASIC_RENDERER").ok().as_deref() {
        Some("glow") => eframe::Renderer::Glow,
        Some("wgpu") | None => eframe::Renderer::Wgpu,
        Some(other) => {
            eprintln!("[render] unknown PHASIC_RENDERER={other:?} (want `wgpu` or `glow`); using wgpu");
            eframe::Renderer::Wgpu
        }
    }
}

/// Launch the GUI: build the eframe app, apply the theme, restore persisted
/// state.  Blocks until the window closes.
pub fn run() -> eframe::Result<()> {
    let mut viewport = eframe::egui::ViewportBuilder::default()
        .with_title("Phasic")
        .with_inner_size([1280.0, 720.0]);
    // Window / taskbar icon, rasterised from the brand SVG (absent → platform default).
    if let Some(icon) = ui::window_icon::load() {
        viewport = viewport.with_icon(icon);
    }

    #[allow(unused_mut)]
    let mut options = eframe::NativeOptions {
        viewport,
        // A depth buffer so the 3D topomap pane can depth-test its head mesh.  Honoured by
        // both backends: glow asks the context for 24 depth bits, and eframe maps the same
        // number onto `TextureFormat::Depth24Plus` for the wgpu render pass — which is the
        // format `ui::topo3d_wgpu`'s pipeline must declare to match.
        depth_buffer: ui::gpu::DEPTH_BITS,
        renderer: renderer(),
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
            ui::theme::install_fonts(&cc.egui_ctx);
            let mut app = app::App::default();
            // Which backend actually came up.  Asking eframe (rather than re-reading the env
            // var) is the honest question: if wgpu were requested but unavailable, this is
            // what tells the draw sites to take the GL path.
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
            // Recordings named on the command line open at startup — what a desktop
            // association (double-clicking a `.edf`) and a scripted launch both expect.
            let files: Vec<std::path::PathBuf> = std::env::args_os().skip(1)
                .map(std::path::PathBuf::from)
                .filter(|p| p.is_file())
                .collect();
            if !files.is_empty() {
                app.open_paths(files);
            }
            Ok(Box::new(app))
        }),
    )
}
