mod app;
mod data;
mod dsp;
mod format;
mod io;
mod montage;
mod ui;

fn main() -> eframe::Result<()> {
    let options = eframe::NativeOptions {
        viewport: eframe::egui::ViewportBuilder::default()
            .with_title("G-Signals")
            .with_inner_size([1280.0, 720.0]),
        ..Default::default()
    };
    eframe::run_native(
        "Signals",
        options,
        Box::new(|cc| {
            ui::theme::apply(&cc.egui_ctx);
            let mut app = app::App::default();
            if let Some(storage) = cc.storage {
                app.load_persisted(storage);
            }
            Ok(Box::new(app))
        }),
    )
}
