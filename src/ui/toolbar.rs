use std::path::PathBuf;
use eframe::egui;
use egui_phosphor::regular as icon;
use super::theme::{self, UiExt};
use super::AppCmd;

pub struct ToolbarState<'a> {
    /// Whether a file is loaded — gates the info button & view tools.
    pub has_file:    bool,
    /// Whether at least one BIDS dataset is open — surfaces the standalone Recipe button.
    pub has_dataset: bool,
    /// Whether the focused document is a finite recording ready for Live Replay.
    pub can_replay: bool,
    /// Whether the active file's annotation parse has finished — gates the
    /// annotations button (shown even when the file has zero markers, so they
    /// can be added).
    pub annotations_ready: bool,
    /// Whether the active file's annotations are still being parsed.
    pub annotations_loading: bool,
    /// Whether undo / redo are available for the active document.
    pub can_undo:   bool,
    pub can_redo:   bool,
    /// Whether annotation edit mode is active.
    pub annotate_mode: bool,
    /// Whether crop mode is active.
    pub crop_mode:  bool,
    /// Whether the focused document has unsaved edits.
    pub dirty:      bool,
    /// Whether an export is currently running.
    pub saving:     bool,
    /// Whether the focused pane is part of a multi-stream session (shows the "Export session"
    /// control alongside the single-stream Export).
    pub in_session: bool,
    /// Whether that session is still live (recording) — the control is shown but disabled until
    /// the session is stopped, so it's discoverable with a reason rather than absent.
    pub session_live: bool,
    /// Whether the focused recording has a scalp-EEG channel.  The EEG-specific analyses
    /// (topomap / spectrum / ICA) are offered — disabled with a reason — only when it
    /// does, so a pure ECG/respiration/SpO2/position PSG file doesn't present scalp
    /// analyses that can't apply to it.
    pub eeg_present: bool,
    /// Whether the focused document already has a model loaded on an inference pane and a
    /// scoreable file — gates the "Re-run last" quick action.
    #[cfg(feature = "onnx")]
    pub infer_ready: bool,
    /// Most-recently-opened file paths (newest first) for the recent menu.
    pub recent:     &'a [PathBuf],
    /// Current light/dark preference — drives the theme toggle's icon & tooltip.
    pub theme_mode: theme::ThemeMode,
    /// Non-skipped available update version for the subtle toolbar pill.
    #[cfg(feature = "updater")]
    pub update_available: Option<&'a str>,
    /// Whether an update check is currently in flight.
    #[cfg(feature = "updater")]
    pub update_checking: bool,
}

pub fn show(ctx: &egui::Context, s: &ToolbarState<'_>) -> AppCmd {
    let mut cmd = AppCmd::default();

    egui::TopBottomPanel::top("toolbar")
        .frame(egui::Frame::side_top_panel(&ctx.style()).inner_margin(egui::Margin::symmetric(
            theme::space::BAR_PAD_X,
            theme::space::BAR_PAD_Y,
        )))
        .show(ctx, |ui| {
            // Enlarge toolbar typography (scoped to this panel only).
            for ts in [egui::TextStyle::Body, egui::TextStyle::Button, egui::TextStyle::Monospace] {
                if let Some(font) = ui.style_mut().text_styles.get_mut(&ts) {
                    font.size = theme::text::TOOLBAR;
                }
            }

            let mod_k = if ctx.os() == egui::os::OperatingSystem::Mac { "Cmd" } else { "Ctrl" };
            ui.horizontal(|ui| {
                // ── Left: grouped by hairline dividers — file · stream · view ──
                if ui
                    .add(egui::Button::new(icon::SIDEBAR_SIMPLE).frame(false))
                    .on_hover_text(format!("Toggle inspector panel  ·  {mod_k}+B"))
                    .clicked()
                {
                    cmd.toggle_sidebar = true;
                }
                theme::bar_divider(ui);

                // File group: the single primary action + dataset + recent history.
                if ui.primary_button(format!("{}  Open File…", icon::FOLDER_OPEN))
                    .on_hover_text(format!("Open biosignal file(s)  ·  {mod_k}+O"))
                    .clicked()
                {
                    cmd.open_file = true;
                }
                if ui.button(format!("{}  BIDS", icon::FOLDERS))
                    .on_hover_text("Open a BIDS dataset folder")
                    .clicked()
                {
                    cmd.open_dataset = true;
                }
                if !s.recent.is_empty() {
                    ui.menu_button(icon::CLOCK_COUNTER_CLOCKWISE, |ui| {
                        ui.label(egui::RichText::new("Recent files").color(theme::text_faint()).small());
                        for (i, path) in s.recent.iter().enumerate() {
                            let name = path.file_name().and_then(|n| n.to_str()).unwrap_or("?");
                            if ui.button(name).on_hover_text(path.display().to_string()).clicked() {
                                cmd.open_recent = Some(i);
                                ui.close_menu();
                            }
                        }
                    })
                    .response
                    .on_hover_text("Recent files");
                }

                // Stream group: connect a live LSL stream or live-replay the focused file.
                theme::bar_divider(ui);
                if ui.button(format!("{}  LSL", icon::BROADCAST))
                    .on_hover_text("Connect a live LSL stream")
                    .clicked()
                {
                    cmd.open_lsl = true;
                }
                if s.has_file {
                    let replay_btn = ui.add_enabled(
                        s.can_replay,
                        egui::Button::new(format!("{}  Replay", icon::PLAY)),
                    );
                    let replay_resp = if s.can_replay {
                        replay_btn.on_hover_text("Live Replay focused recording (streams raw samples causally into BCI mode)")
                    } else {
                        replay_btn.on_disabled_hover_text("Open a finite recording to start a Live Replay stream")
                    };
                    if replay_resp.clicked() {
                        cmd.start_replay = true;
                    }
                }

                if !s.has_file {
                    theme::bar_divider(ui);
                    if s.has_dataset
                        && ui.button(format!("{}  Recipe", icon::FLASK))
                            .on_hover_text("Open the Recipe Pipeline Workbench (build or load a recipe before batch-running BIDS)")
                            .clicked()
                    {
                        cmd.open_recipe = true;
                    }
                    #[cfg(feature = "onnx")]
                    if ui.button(format!("{}  Script", icon::CODE))
                        .on_hover_text("Open the Python Script workbench (run out-of-process Python scripts, or load & preprocess signals via Python)")
                        .clicked()
                    {
                        cmd.open_script = true;
                    }
                    #[cfg(feature = "onnx")]
                    if ui.button(format!("{}  Models", icon::STACK))
                        .on_hover_text("Open the Model Library (browse, install, and manage local ONNX models)")
                        .clicked()
                    {
                        cmd.infer_get_models = true;
                    }
                    #[cfg(feature = "onnx")]
                    if ui.button(format!("{}  Batch score…", icon::FOLDERS))
                        .on_hover_text("Score a whole BIDS dataset or folder of recordings with a model")
                        .clicked()
                    {
                        cmd.infer_batch = true;
                    }
                    #[cfg(not(feature = "onnx"))]
                    if ui.button(format!("{}  AI Models", icon::CPU))
                        .on_hover_text("Explore pretrained EEG & PSG models available in Phasic Pro")
                        .clicked()
                    {
                        cmd.open_models_preview = true;
                    }
                    #[cfg(not(feature = "onnx"))]
                    if ui.button(format!("{}  Script", icon::CODE))
                        .on_hover_text("Explore the Python Scripting Workbench available in Phasic Pro")
                        .clicked()
                    {
                        cmd.open_script_preview = true;
                    }
                }

                // View group: inspect the focused file.
                if s.has_file {
                    theme::bar_divider(ui);
                    if tool(ui, icon::INFO, "File information").clicked() {
                        cmd.toggle_info = true;
                    }
                    if tool(ui, icon::SLIDERS_HORIZONTAL,
                        "Channel types — label a stream's channels (accel / gyro / EEG …)").clicked() {
                        cmd.open_channel_types = true;
                    }
                }

                // ── Right: annotations + edit controls + view tools ───────────
                // Built right-to-left, so each cluster is written in reverse and
                // reads left→right as: Zoom · Pan · Amp · Ch …
                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    // Theme toggle — cycles Auto → Light → Dark.  Rightmost, and
                    // always shown (independent of an open file).
                    let (glyph, tip) = match s.theme_mode {
                        theme::ThemeMode::Auto  => (icon::CIRCLE_HALF, "Theme: Auto (follows system) — click for Light"),
                        theme::ThemeMode::Light => (icon::SUN,         "Theme: Light — click for Dark"),
                        theme::ThemeMode::Dark  => (icon::MOON,        "Theme: Dark — click for Auto"),
                    };
                    if ui.add(egui::Button::new(glyph).frame(false)).on_hover_text(tip).clicked() {
                        cmd.cycle_theme = true;
                    }
                    if ui.add(egui::Button::new(icon::QUESTION).frame(false))
                        .on_hover_text("Keyboard shortcuts  ·  ? / F1")
                        .clicked()
                    {
                        cmd.open_shortcuts = true;
                    }
                    #[cfg(feature = "updater")]
                    if let Some(ver) = s.update_available {
                        let pill = egui::Button::new(
                            egui::RichText::new(format!("{}  v{ver}", icon::DOWNLOAD_SIMPLE))
                                .size(theme::text::SMALL)
                                .strong()
                                .color(theme::accent()),
                        )
                        .fill(theme::accent_weak())
                        .stroke(egui::Stroke::new(theme::BORDER_W, theme::accent()))
                        .rounding(theme::RADIUS_SM);
                        if ui
                            .add(pill)
                            .on_hover_text(format!("Phasic v{ver} is available — click to review & install"))
                            .clicked()
                        {
                            cmd.open_updates = true;
                        }
                    } else {
                        let tip = if s.update_checking {
                            "Checking for updates…"
                        } else {
                            "Check for updates"
                        };
                        if ui
                            .add(egui::Button::new(icon::CLOUD_ARROW_DOWN).frame(false))
                            .on_hover_text(tip)
                            .clicked()
                        {
                            cmd.open_updates = true;
                        }
                    }

                    // Export the focused document to a new file.
                    if s.has_file {
                        theme::bar_divider(ui);
                        if s.saving {
                            super::loading::Busy::new("Exporting").inline(ui, 14.0, false);
                            ui.add_enabled(false, egui::Button::new(format!("{}  Export", icon::EXPORT)));
                        } else {
                            let label = egui::RichText::new(format!("{}  Export", icon::EXPORT));
                            let label = if s.dirty { label.color(theme::accent()) } else { label };
                            if ui.button(label)
                                .on_hover_text(format!("Export to a new file  ·  {mod_k}+S"))
                                .clicked()
                            {
                                cmd.save = true;
                            }
                            // For a multi-stream session, offer exporting the whole thing as one
                            // aligned XDF (every stream's edits baked, on the shared clock).
                            // Shown while live too, but disabled until Stop so it's discoverable.
                            if s.in_session {
                                let btn = egui::Button::new(format!("{}  Export session", icon::STACK));
                                let resp = ui.add_enabled(!s.session_live, btn);
                                let resp = if s.session_live {
                                    resp.on_disabled_hover_text(
                                        "Stop the session first, then export all its streams as one aligned XDF")
                                } else {
                                    resp.on_hover_text("Export all streams of this session into one \
                                                        aligned XDF (edits baked, shared clock preserved)")
                                };
                                if resp.clicked() { cmd.save_session = true; }
                            }
                        }
                    }

                    // Editing + processing + view-creation.  Added right-to-left,
                    // so this reads left→right as:
                    //   Annotations · edit-modes · Processing ▾ · Add-view ▾ · undo · redo
                    if s.has_file {
                        theme::bar_divider(ui);
                        if ui
                            .add_enabled(s.can_redo, egui::Button::new(icon::ARROW_CLOCKWISE))
                            .on_hover_text(format!("Redo  ·  {mod_k}+Shift+Z"))
                            .clicked()
                        {
                            cmd.redo = true;
                        }
                        if ui
                            .add_enabled(s.can_undo, egui::Button::new(icon::ARROW_COUNTER_CLOCKWISE))
                            .on_hover_text(format!("Undo  ·  {mod_k}+Z"))
                            .clicked()
                        {
                            cmd.undo = true;
                        }

                        theme::bar_divider(ui);

                        // Add-view menu: collapses the three pane-openers
                        // (Topomap / Spectrum / Spectrogram) into one dropdown.
                        ui.menu_button(format!("{}  View  {}", icon::PLUS, icon::CARET_DOWN), |ui| {
                            // The scalp / µV analyses only apply where there's a scalp-EEG
                            // channel; offered but disabled (with a reason) on a pure
                            // ECG/respiration/SpO2/position recording.
                            let eeg = s.eeg_present;
                            const NO_EEG: &str = "Needs a scalp-EEG channel — this recording has none";
                            if ui
                                .add_enabled(eeg, egui::Button::new(format!("{}  Topomap", icon::CIRCLE_HALF)))
                                .on_hover_text(if eeg { "Scalp topomap of this file in a new pane" } else { NO_EEG })
                                .clicked()
                            {
                                cmd.open_topomap = true;
                                ui.close_menu();
                            }
                            if ui
                                .add_enabled(eeg, egui::Button::new(format!("{}  Spectrum", icon::CHART_LINE)))
                                .on_hover_text(if eeg { "Power-spectrum (PSD) view in a new pane" } else { NO_EEG })
                                .clicked()
                            {
                                cmd.open_spectrum = true;
                                ui.close_menu();
                            }
                            if ui
                                .button(format!("{}  Spectrogram", icon::WAVEFORM))
                                .on_hover_text("Spectrogram (time × frequency) view in a new pane")
                                .clicked()
                            {
                                cmd.open_spectrogram = true;
                                ui.close_menu();
                            }
                            if ui
                                .button(format!("{}  ERP", icon::PULSE))
                                .on_hover_text("Event-related potential: average epochs time-locked to an event")
                                .clicked()
                            {
                                cmd.open_erp = true;
                                ui.close_menu();
                            }
                            if ui
                                .add_enabled(eeg, egui::Button::new(format!("{}  ICA", icon::CIRCLES_THREE)))
                                .on_hover_text(if eeg { "Independent component analysis: review and reject artifact components" } else { NO_EEG })
                                .clicked()
                            {
                                cmd.open_ica = true;
                                ui.close_menu();
                            }
                            if ui
                                .add_enabled(eeg, egui::Button::new(format!("{}  BCI", icon::BRAIN)))
                                .on_hover_text(if eeg { "BCI toolkit: ecHT live phase tracker & Riemannian MDM / TSM+LDA decoder" } else { NO_EEG })
                                .clicked()
                            {
                                cmd.open_bci = true;
                                ui.close_menu();
                            }
                            if ui
                                .button(format!("{}  Recipe", icon::FLASK))
                                .on_hover_text("Edit a reusable processing recipe and apply it to files")
                                .clicked()
                            {
                                cmd.open_recipe = true;
                                ui.close_menu();
                            }
                            #[cfg(feature = "onnx")]
                            if ui
                                .button(format!("{}  Script", icon::CODE))
                                .on_hover_text("Run an out-of-process Python script over this recording")
                                .clicked()
                            {
                                cmd.open_script = true;
                                ui.close_menu();
                            }
                            #[cfg(not(feature = "onnx"))]
                            if ui
                                .button(format!("{}  Script", icon::CODE))
                                .on_hover_text("Preview the Python Scripting Workbench on this recording (available in Phasic Pro)")
                                .clicked()
                            {
                                cmd.open_script_preview = true;
                                ui.close_menu();
                            }
                        })
                        .response
                        .on_hover_text("Add an analysis view");

                        theme::bar_divider(ui);

                        // Inference — the marquee action, promoted out of the +View menu into
                        // its own split button: the label opens the panel, the caret offers
                        // quick actions (load a model / re-run) without it.  This group sits in
                        // the toolbar's right-to-left flow, so the caret is added *first* to
                        // land on the right, with the label to its left.
                        //
                        // Absent entirely without the `onnx` feature — not greyed out. A disabled
                        // button would advertise a capability the build does not have.
                        #[cfg(feature = "onnx")]
                        ui.horizontal(|ui| {
                            ui.spacing_mut().item_spacing.x = 0.0;
                            let r = theme::RADIUS;
                            let right_round = egui::Rounding { nw: 0.0, sw: 0.0, ne: r, se: r };
                            let left_round  = egui::Rounding { nw: r,   sw: r,   ne: 0.0, se: 0.0 };
                            ui.scope(|ui| {
                                let w = &mut ui.style_mut().visuals.widgets;
                                w.inactive.rounding = right_round;
                                w.hovered.rounding  = right_round;
                                w.active.rounding   = right_round;
                                w.open.rounding     = right_round;
                                ui.menu_button(icon::CARET_DOWN, |ui| {
                                    if ui.button(format!("{}  Load model…", icon::FOLDER_OPEN))
                                         .on_hover_text("Choose a model, then open the inference panel")
                                         .clicked()
                                    {
                                        cmd.infer_load_model = true;
                                        ui.close_menu();
                                    }
                                    if ui.button(format!("{}  Get models…", icon::DOWNLOAD_SIMPLE))
                                         .on_hover_text("Download and convert models on this computer")
                                         .clicked()
                                    {
                                        cmd.infer_get_models = true;
                                        ui.close_menu();
                                    }
                                    let rerun = ui.add_enabled(s.infer_ready,
                                            egui::Button::new(format!("{}  Re-run last", icon::PLAY)))
                                        .on_hover_text("Re-run the loaded model on this recording")
                                        .on_disabled_hover_text("Load a compatible model first (wait if running)");
                                    if rerun.clicked() {
                                        cmd.infer_rerun = true;
                                        ui.close_menu();
                                    }
                                    ui.separator();
                                    if ui.button(format!("{}  Batch folder / BIDS…", icon::FOLDERS))
                                         .on_hover_text("Score a whole BIDS dataset or plain folder with zero-decode preflight")
                                         .clicked()
                                    {
                                        cmd.infer_batch = true;
                                        ui.close_menu();
                                    }
                                    if ui.button(format!("{}  Open panel", icon::CPU))
                                         .on_hover_text("Open the inference panel")
                                         .clicked()
                                    {
                                        cmd.open_infer = true;
                                        ui.close_menu();
                                    }
                                });
                            });
                            if ui
                                .add(egui::Button::new(format!("{}  Run model", icon::CPU)).rounding(left_round))
                                .on_hover_text("Score this recording with a model and draw its predictions")
                                .clicked()
                            {
                                ui.memory_mut(|m| m.close_popup());
                                cmd.open_infer = true;
                            }
                        });
                        #[cfg(feature = "onnx")]
                        theme::bar_divider(ui);

                        #[cfg(not(feature = "onnx"))]
                        if ui
                            .button(format!("{}  Run model", icon::CPU))
                            .on_hover_text("Check which pretrained models fit this recording (available in Phasic Pro)")
                            .clicked()
                        {
                            cmd.open_models_preview = true;
                        }
                        #[cfg(not(feature = "onnx"))]
                        theme::bar_divider(ui);

                        // Crop mode — an on-plot interaction mode (drag to select).
                        // The signal-processing *dialogs* (Filters / Montage / Bad
                        // channels / Preprocess / Crop regions) now live as status
                        // rows in the left inspector's Processing section.
                        if ui
                            .add(egui::Button::new(icon::CROP).selected(s.crop_mode))
                            .on_hover_text("Crop mode (C) — drag on the plot to select a region to keep")
                            .clicked()
                        {
                            cmd.toggle_crop_mode = true;
                        }
                        if s.annotations_ready {
                            if ui
                                .add(egui::Button::new(icon::PENCIL_SIMPLE).selected(s.annotate_mode))
                                .on_hover_text("Annotate mode (A) — click to mark, drag for span, drag edges to edit, 1–9 quick stamp")
                                .clicked()
                            {
                                cmd.toggle_edit_mode = true;
                            }
                            if ui
                                .button(format!("{}  Annotations", icon::TAG))
                                .on_hover_text("View / edit annotations  ·  [ / ] prev/next, M quick-mark")
                                .clicked()
                            {
                                cmd.toggle_annotations = true;
                            }
                        } else if s.annotations_loading {
                            ui.add_enabled(
                                false,
                                egui::Button::new(format!("{}  Annotations", icon::TAG)),
                            )
                            .on_hover_text("Loading annotations…");
                            super::loading::Busy::new("Loading annotations").inline(ui, 14.0, false);
                        }
                    }

                    // Per-pane zoom / pan / amplitude / channel-scroll controls now
                    // live as a floating overlay docked to each pane's own body
                    // (see `ui::paneoverlay` + `app::panes`), acting on that pane
                    // directly — so the toolbar no longer carries them.
                });
            });
        });

    cmd
}

/// A compact toolbar icon button with a hover hint.
fn tool(ui: &mut egui::Ui, icon: &str, hover: &str) -> egui::Response {
    ui.button(icon).on_hover_text(hover)
}
