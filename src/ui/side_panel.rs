//! Left inspector panel — a width-resizable side panel of collapsible,
//! height-resizable sections (Files, Channels, …) for the focused pane's file.
//! Each section folds to its header on click; expanded sections get a draggable
//! divider.  (File info / Crop / Annotations live in the right `tools_panel`.)

use eframe::egui;
use egui_phosphor::regular as icon;
use super::theme;

/// One open file, as shown in the Files section.
pub struct FileEntry<'a> {
    pub name:    &'a str,
    /// The source's own format tag ("BDF", "XDF", "LIVE", …), shown right-aligned so a row's
    /// type is readable without opening the info panel.  Empty while the file is still
    /// loading, since nothing has told us yet.
    ///
    /// Taken from the *source*, not the filename: a stopped live session is an XDF whose name
    /// says nothing, and an EDF is read by the BDF reader but is still an EDF.
    pub format:  &'a str,
    /// Compact one-line recording summary (e.g. `"64 ch · 160 Hz · 2:05 · 30 events"`),
    /// shown beneath the active file row so core recording facts are visible at a glance.
    pub meta:    &'a str,
    pub loading: bool,
    pub failed:  bool,
    pub dirty:   bool,
}

/// One channel row in the Channels section (display order).
pub struct ChannelRow<'a> {
    pub name:      &'a str,
    pub visible:   bool,
    /// Currently scrolled into view in the focused plot.
    pub on_screen: bool,
}

/// One recording row in a dataset's browser tree.
pub struct RecordingRow<'a> {
    /// Subject label used for grouping, e.g. `sub-01`.
    pub sub:       &'a str,
    /// The rest of the entities as a label, e.g. `ses-1  task-rest  run-2`.
    pub label:     &'a str,
    /// File extension shown as a format tag (e.g. `edf`).
    pub ext:       &'a str,
    /// Whether a reader exists for this format (false ⇒ shown disabled).
    pub supported: bool,
    /// Whether this recording is already open as a document.
    pub open:      bool,
}

/// One detected BIDS dataset in the Datasets section.
pub struct DatasetView<'a> {
    pub name:          &'a str,
    /// Number of distinct subjects in this dataset.
    pub subject_count: usize,
    /// Optional formatted `participants.tsv` summary per subject label (e.g. `"sub-pd13"`).
    pub subject_meta:  &'a std::collections::HashMap<String, String>,
    /// Recordings, pre-sorted so same-subject rows are contiguous.
    pub recordings:    &'a [RecordingRow<'a>],
}

/// A signal-processing feature, identifying which dialog a Processing row opens.
#[derive(Clone, Copy, PartialEq)]
pub enum ProcessingTool {
    Filters,
    Montage,
    BadChannels,
    Asr,
    Preprocess,
    Crops,
}

/// One row in the Processing section: a feature, its icon/name, whether it's
/// currently applied to the focused file, and a one-line status summary
/// (e.g. `"CAR"`, `"HP 1 Hz · Notch 50 Hz"`, or `"Off"` when inactive).
pub struct ProcessingRow {
    pub tool:    ProcessingTool,
    pub icon:    &'static str,
    pub name:    &'static str,
    pub active:  bool,
    pub summary: String,
}

/// Inputs for the panel, derived from app state each frame.
pub struct SidePanelData<'a> {
    pub files:        &'a [FileEntry<'a>],
    /// Index of the focused file, or `usize::MAX` if none.
    pub active_file:  usize,
    /// Channels of the focused file in display order (empty if none / loading).
    pub channels:     &'a [ChannelRow<'a>],
    /// Which channel row is currently being renamed inline.
    pub channel_edit: Option<usize>,
    /// Detected BIDS datasets (the Datasets section is hidden when empty).
    pub datasets:     &'a [DatasetView<'a>],
    /// Processing features + their status for the focused file (empty ⇒ the
    /// Processing section is hidden, e.g. no file focused).
    pub processing:   &'a [ProcessingRow],
}

/// Mutable edit buffers the panel writes into, owned by the app.
pub struct PanelBuffers<'a> {
    pub ch_name:    &'a mut String,
    /// One-shot focus of the rename field on the frame editing begins.
    pub ch_focus:   bool,
}

/// Per-section expanded/collapsed state, owned by the app.
#[derive(Clone, Copy)]
pub struct Sections {
    pub datasets:   bool,
    pub files:      bool,
    pub processing: bool,
    pub channels:   bool,
}

impl Default for Sections {
    fn default() -> Self {
        Self { datasets: true, files: true, processing: true, channels: true }
    }
}

/// What the user did in the panel this frame.
#[derive(Default)]
pub struct SidePanelResult {
    pub file_activate:  Option<usize>,
    /// Open this file in a new pane (a second view), even if one already exists.
    pub file_new_pane:  Option<usize>,
    pub file_close:     Option<usize>,
    /// Show/hide a channel (by display index).
    pub channel_toggle: Option<usize>,
    /// Show (`true`) or hide (`false`) every channel at once.
    pub channel_set_all: Option<bool>,
    /// Drag-reorder: move channel `.0` to insertion index `.1` (pre-move list).
    pub channel_reorder: Option<(usize, usize)>,
    /// Single-click: scroll this channel into view in the focused plot.
    pub channel_jump:   Option<usize>,
    /// Double-click: start renaming a channel inline.
    pub channel_begin_rename:  Option<usize>,
    /// Commit a channel's new name.
    pub channel_commit_rename: Option<(usize, String)>,
    /// Open a recording: `(dataset index, recording index)`.
    pub open_recording: Option<(usize, usize)>,
    /// Remove a dataset from the browser (by index).
    pub dataset_close:  Option<usize>,
    /// Run the working recipe across every recording in this dataset (by index).
    pub run_recipe_on:  Option<usize>,
    /// Batch-score every recording in this dataset with an ONNX / Python model (by index).
    #[cfg(feature = "onnx")]
    pub batch_infer_on: Option<usize>,
    /// Open the AI Models preview tab highlighting this BIDS dataset (non-`onnx` build).
    #[cfg(not(feature = "onnx"))]
    pub batch_preview_on: Option<usize>,
    /// Toggle (open / close) a processing feature's dialog.
    pub toggle_processing: Option<ProcessingTool>,
}

const HEADER_H: f32 = 26.0;
const ROW_H:    f32 = 26.0;

pub fn show(
    ctx:      &egui::Context,
    data:     &SidePanelData<'_>,
    sections: &mut Sections,
    bufs:     &mut PanelBuffers<'_>,
) -> SidePanelResult {
    let mut res = SidePanelResult::default();

    egui::SidePanel::left("inspector")
        .resizable(true)
        .default_width(248.0)
        .min_width(160.0)
        .max_width(440.0)
        .show(ctx, |ui| {
            // Span the full panel width and paint the backdrop first.  egui stores
            // the *content* rect as the panel's width and paints the frame only out
            // to it, so a long file/dataset name (or a width mismatch across the
            // stacked sections) would leave the surplus showing the black window
            // backdrop.  Mirrors the right tools panel's fix.
            let panel_w = ui.max_rect().width();
            ui.set_min_width(panel_w);
            ui.set_max_width(panel_w);
            ui.painter().rect_filled(ui.max_rect(), 0.0, theme::panel());

            // Datasets — only when at least one is registered.  Sits above Files.
            if !data.datasets.is_empty() {
                let open = sections.datasets;
                let panel = egui::TopBottomPanel::top("sec_datasets");
                let panel = if open {
                    panel.resizable(true).default_height(200.0).min_height(HEADER_H + ROW_H)
                } else {
                    panel.exact_height(HEADER_H).resizable(false)
                };
                let mut toggle = false;
                panel
                    .frame(egui::Frame::none())
                    .show_inside(ui, |ui| {
                        toggle = section_header(ui, "DATASETS", open);
                        if open {
                            egui::Frame::none()
                                .inner_margin(egui::Margin::symmetric(theme::space::MD, 0.0))
                                .show(ui, |ui| datasets_body(ui, data, &mut res));
                        }
                    });
                if toggle { sections.datasets = !sections.datasets; }
            }

            // Files — a resizable section above the channels section.
            let files_open = sections.files;
            let panel = egui::TopBottomPanel::top("sec_files");
            let panel = if files_open {
                panel.resizable(true).default_height(190.0).min_height(HEADER_H + ROW_H)
            } else {
                panel.exact_height(HEADER_H).resizable(false)
            };
            let mut toggle_files = false;
            panel
                .frame(egui::Frame::none())
                .show_inside(ui, |ui| {
                    toggle_files = section_header(ui, "FILES", files_open);
                    if files_open {
                        egui::Frame::none()
                            .inner_margin(egui::Margin::symmetric(theme::space::MD, 0.0))
                            .show(ui, |ui| files_body(ui, data, &mut res));
                    }
                });
            if toggle_files { sections.files = !sections.files; }

            // Processing — a fixed-height section of feature rows, above channels.
            // Hidden entirely when no file is focused (nothing to process).
            if !data.processing.is_empty() {
                let open = sections.processing;
                let rows_h = data.processing.len() as f32 * (ROW_H + theme::space::XS) + theme::space::SM;
                let panel = egui::TopBottomPanel::top("sec_processing")
                    .resizable(false)
                    .exact_height(if open { HEADER_H + rows_h + theme::space::GAP } else { HEADER_H });
                let mut toggle = false;
                panel
                    .frame(egui::Frame::none())
                    .show_inside(ui, |ui| {
                        toggle = section_header(ui, "PROCESSING", open);
                        if open {
                            egui::Frame::none()
                                .inner_margin(egui::Margin::symmetric(theme::space::MD, 0.0))
                                .show(ui, |ui| processing_body(ui, data, &mut res));
                        }
                    });
                if toggle { sections.processing = !sections.processing; }
            }

            // Channels — fills the remaining height.
            let ch_open = sections.channels;
            let mut toggle_ch = false;
            egui::CentralPanel::default()
                .frame(egui::Frame::none())
                .show_inside(ui, |ui| {
                    toggle_ch = section_header(ui, "CHANNELS", ch_open);
                    if ch_open {
                        egui::Frame::none()
                            .inner_margin(egui::Margin::symmetric(theme::space::MD, 0.0))
                            .show(ui, |ui| channels_body(ui, data, bufs.ch_name, bufs.ch_focus, &mut res));
                    }
                });
            if toggle_ch { sections.channels = !sections.channels; }
        });

    res
}

/// A full-width clickable section header; returns whether it was clicked.
fn section_header(ui: &mut egui::Ui, title: &str, open: bool) -> bool {
    let caret = if open { icon::CARET_DOWN } else { icon::CARET_RIGHT };
    // Left-aligned (a full-width Button centres its text, which reads as off for a
    // section rule).  Hand-painted so the caret + label sit against the left edge.
    let (rect, resp) = ui.allocate_exact_size(
        egui::vec2(ui.available_width(), HEADER_H),
        egui::Sense::click(),
    );
    let color = if resp.hovered() { theme::text_primary() } else { theme::text_muted() };
    ui.painter().text(
        egui::pos2(rect.left() + theme::space::MD, rect.center().y),
        egui::Align2::LEFT_CENTER,
        format!("{caret}  {title}"),
        egui::FontId::proportional(theme::text::SMALL),
        color,
    );
    resp.clicked()
}

/// Shorten `s` to at most `max` characters, appending an ellipsis when clipped.
/// A `CollapsingHeader` measures its *full* header text for sizing, so a long
fn datasets_body(ui: &mut egui::Ui, data: &SidePanelData<'_>, res: &mut SidePanelResult) {
    egui::ScrollArea::vertical().auto_shrink([false, false]).show(ui, |ui| {
        for (di, ds) in data.datasets.iter().enumerate() {
            // The dataset name is rendered with a *truncating Label*, not the
            // CollapsingHeader's own text: a CollapsingHeader measures its full
            // text for sizing and would push the whole SidePanel past its width
            // (leaving an unpainted black strip and blocking resize).  A
            // truncating Label fills-and-clips instead, so the name shrinks with
            // the panel and the width stays user-controlled.  Hence a hand-rolled
            // header via `CollapsingState`.
            let id = ui.make_persistent_id(("bids_ds", di));
            egui::collapsing_header::CollapsingState::load_with_default_open(ui.ctx(), id, true)
                .show_header(ui, |ui| {
                    ui.allocate_ui_with_layout(
                        egui::vec2(ui.available_width(), ROW_H),
                        egui::Layout::right_to_left(egui::Align::Center),
                        |ui| {
                            ui.spacing_mut().item_spacing.x = 4.0;
                            if ui.add(egui::Button::new(icon::X).frame(false))
                                .on_hover_text("Close dataset")
                                .clicked()
                            {
                                res.dataset_close = Some(di);
                            }
                            if ui.add(egui::Button::new(icon::FLASK).frame(false))
                                .on_hover_text("Run recipe on dataset…")
                                .clicked()
                            {
                                res.run_recipe_on = Some(di);
                            }
                            #[cfg(feature = "onnx")]
                            if ui.add(egui::Button::new(icon::CPU).frame(false))
                                .on_hover_text("Batch score dataset with a model…")
                                .clicked()
                            {
                                res.batch_infer_on = Some(di);
                            }
                            let summary = format!("{} sub · {}", ds.subject_count, ds.recordings.len());
                            ui.label(egui::RichText::new(summary).small().color(theme::text_faint()));
                            ui.with_layout(egui::Layout::left_to_right(egui::Align::Center), |ui| {
                                ui.spacing_mut().item_spacing.x = 4.0;
                                ui.label(icon::FOLDER);
                                let resp = ui
                                    .add(egui::Label::new(egui::RichText::new(ds.name).strong()).truncate())
                                    .on_hover_text(ds.name);
                                resp.context_menu(|ui| {
                                    if ui.button(format!("{}  Run recipe on dataset…", icon::FLASK)).clicked() {
                                        res.run_recipe_on = Some(di);
                                        ui.close_menu();
                                    }
                                    #[cfg(feature = "onnx")]
                                    if ui.button(format!("{}  Batch score dataset with model…", icon::CPU)).clicked() {
                                        res.batch_infer_on = Some(di);
                                        ui.close_menu();
                                    }
                                    #[cfg(not(feature = "onnx"))]
                                    if ui.button(format!("{}  Batch score dataset with AI…", icon::CPU)).clicked() {
                                        res.batch_preview_on = Some(di);
                                        ui.close_menu();
                                    }
                                    if ui.button(format!("{}  Close dataset", icon::X)).clicked() {
                                        res.dataset_close = Some(di);
                                        ui.close_menu();
                                    }
                                });
                            });
                        },
                    );
                })
                .body(|ui| {
                    let recs = ds.recordings;
                    // Explain an empty or entirely-unsupported dataset rather than
                    // leaving a bare / all-greyed tree.  A wrapping label keeps the
                    // note from driving the panel width.
                    let note = |ui: &mut egui::Ui, text: &str| {
                        ui.add_space(2.0);
                        ui.add(egui::Label::new(
                            egui::RichText::new(text).small().color(theme::text_faint()),
                        ).wrap());
                    };
                    if recs.is_empty() {
                        note(ui, "No EEG recordings found.");
                        return;
                    }
                    if recs.iter().all(|r| !r.supported) {
                        note(ui, "No supported EEG recordings found (EDF/BDF/XDF/BrainVision).");
                    }
                    // Subject search box for multi-subject datasets (> 5 subjects).
                    let filter_id = ui.make_persistent_id(("bids_filter", di));
                    let mut filter = if ds.subject_count > 5 {
                        ui.ctx().data_mut(|d| d.get_temp::<String>(filter_id)).unwrap_or_default()
                    } else {
                        String::new()
                    };
                    if ds.subject_count > 5 {
                        ui.horizontal(|ui| {
                            let w = ui.available_width() - if filter.is_empty() { 0.0 } else { 22.0 };
                            ui.add(
                                egui::TextEdit::singleline(&mut filter)
                                    .hint_text("Filter subjects…")
                                    .desired_width(w),
                            );
                            if !filter.is_empty()
                                && ui.add(egui::Button::new(icon::X).frame(false))
                                    .on_hover_text("Clear filter")
                                    .clicked()
                            {
                                filter.clear();
                            }
                        });
                        ui.ctx().data_mut(|d| d.insert_temp(filter_id, filter.clone()));
                        ui.add_space(2.0);
                    }
                    let q = filter.trim().to_ascii_lowercase();
                    let collapse_by_default = ds.subject_count > 8;
                    let mut shown_any = false;
                    // Group contiguous same-subject recordings under a sub-header.
                    let mut i = 0;
                    while i < recs.len() {
                        let sub   = recs[i].sub;
                        let start = i;
                        while i < recs.len() && recs[i].sub == sub { i += 1; }
                        let meta = ds.subject_meta.get(sub).map(String::as_str);
                        if !q.is_empty() {
                            let sub_hit  = sub.to_ascii_lowercase().contains(&q);
                            let meta_hit = meta.is_some_and(|m| m.to_ascii_lowercase().contains(&q));
                            let rec_hit  = recs[start..i].iter()
                                .any(|r| r.label.to_ascii_lowercase().contains(&q));
                            if !sub_hit && !meta_hit && !rec_hit {
                                continue;
                            }
                        }
                        shown_any = true;
                        let has_open = recs[start..i].iter().any(|r| r.open);
                        let mut hdr = egui::CollapsingHeader::new(sub)
                            .id_salt(("bids_sub", di, start))
                            .default_open(!collapse_by_default || has_open);
                        if !q.is_empty() {
                            hdr = hdr.open(Some(true));
                        }
                        let resp = hdr.show(ui, |ui| {
                            for ri in start..i {
                                recording_row(ui, di, ri, &recs[ri], res);
                            }
                        });
                        if let Some(m) = meta {
                            resp.header_response.on_hover_text(m);
                        }
                    }
                    if !shown_any && !q.is_empty() {
                        note(ui, "No matching subjects.");
                    }
                });
        }
    });
}

fn recording_row(
    ui: &mut egui::Ui, di: usize, ri: usize, r: &RecordingRow<'_>, res: &mut SidePanelResult,
) {
    let (rect, resp) = ui.allocate_exact_size(
        egui::vec2(ui.available_width(), ROW_H),
        if r.supported { egui::Sense::click() } else { egui::Sense::hover() },
    );
    if r.open {
        ui.painter().rect_filled(rect, theme::RADIUS, theme::accent_weak());
    } else if r.supported && resp.hovered() {
        ui.painter().rect_filled(rect, theme::RADIUS, theme::bg());
    }
    let color = if !r.supported {
        theme::text_faint()
    } else if r.open {
        theme::accent()
    } else {
        theme::text_primary()
    };
    let label = if r.label.is_empty() { "eeg" } else { r.label };
    ui.painter().text(
        egui::pos2(rect.left() + 8.0, rect.center().y),
        egui::Align2::LEFT_CENTER,
        label,
        egui::FontId::proportional(theme::text::BODY),
        color,
    );
    // Format tag, right-aligned and faint (e.g. `.edf`), so the file type is clear.
    if !r.ext.is_empty() {
        ui.painter().text(
            egui::pos2(rect.right() - 6.0, rect.center().y),
            egui::Align2::RIGHT_CENTER,
            format!(".{}", r.ext),
            egui::FontId::proportional(theme::text::SMALL),
            theme::text_faint(),
        );
    }
    if r.supported {
        let resp = resp.on_hover_text(
            if r.open { "Already open — focus it" } else { "Open this recording" },
        );
        if resp.clicked() {
            res.open_recording = Some((di, ri));
        }
    } else {
        resp.on_hover_text("Unsupported format — reader not available yet");
    }
}

fn files_body(ui: &mut egui::Ui, data: &SidePanelData<'_>, res: &mut SidePanelResult) {
    ui.style_mut().wrap_mode = Some(egui::TextWrapMode::Truncate);
    egui::ScrollArea::vertical().auto_shrink([false, false]).show(ui, |ui| {
        for (i, f) in data.files.iter().enumerate() {
            // Place the trailing icon buttons first (right-to-left) so the name
            // cell takes the exact remaining width with zero magic pixel guesses
            // — otherwise larger fonts make the row overflow and push the whole
            // SidePanel wider frame after frame.
            ui.allocate_ui_with_layout(
                egui::vec2(ui.available_width(), ROW_H),
                egui::Layout::right_to_left(egui::Align::Center),
                |ui| {
                ui.spacing_mut().item_spacing.x = 4.0;
                if ui.add(egui::Button::new(icon::X).frame(false)).on_hover_text("Close file").clicked() {
                    res.file_close = Some(i);
                }
                if ui.add(egui::Button::new(icon::COLUMNS_PLUS_RIGHT).frame(false))
                    .on_hover_text("Open in a new pane")
                    .clicked()
                {
                    res.file_new_pane = Some(i);
                }
                let name_w = ui.available_width().max(10.0);
                let (rect, resp) = ui.allocate_exact_size(
                    egui::vec2(name_w, ROW_H), egui::Sense::click(),
                );
                let sel = i == data.active_file;
                if sel {
                    ui.painter().rect_filled(rect, theme::RADIUS, theme::accent_weak());
                } else if resp.hovered() {
                    ui.painter().rect_filled(rect, theme::RADIUS, theme::bg());
                }
                let mut x = rect.left() + 6.0;
                let cy = rect.center().y;
                if f.loading {
                    let spinner_rect = egui::Rect::from_center_size(
                        egui::pos2(x + 6.0, cy), egui::vec2(12.0, 12.0),
                    );
                    ui.allocate_new_ui(egui::UiBuilder::new().max_rect(spinner_rect), |ui| {
                        super::loading::Busy::new("Loading").inline(ui, 12.0, false);
                    });
                    x += 16.0;
                }
                if f.dirty {
                    ui.painter().circle_filled(egui::pos2(x + 3.0, cy), 3.5, theme::accent());
                    x += 12.0;
                }
                // Format tag, right-aligned and faint, like the dataset browser's rows.
                let tag_w = if f.format.is_empty() { 0.0 } else {
                    let galley = ui.painter().layout_no_wrap(
                        f.format.to_string(),
                        egui::FontId::proportional(theme::text::SMALL),
                        theme::text_faint(),
                    );
                    let w = galley.size().x;
                    ui.painter().galley(
                        egui::pos2(rect.right() - 6.0 - w, cy - galley.size().y * 0.5),
                        galley, theme::text_faint());
                    w + 12.0
                };
                let color = if f.failed { theme::error() } else { theme::text_primary() };
                let clip = egui::Rect::from_min_max(
                    egui::pos2(x, rect.top()),
                    egui::pos2((rect.right() - tag_w).max(x), rect.bottom()),
                );
                ui.painter().with_clip_rect(clip).text(
                    egui::pos2(x, cy), egui::Align2::LEFT_CENTER,
                    f.name, egui::FontId::proportional(theme::text::BODY), color,
                );
                let resp = resp.on_hover_text(f.name);
                if resp.clicked() { res.file_activate = Some(i); }
            });
            if i == data.active_file && !f.meta.is_empty() {
                let (mrect, mresp) = ui.allocate_exact_size(
                    egui::vec2(ui.available_width(), 18.0),
                    egui::Sense::hover(),
                );
                let clip = egui::Rect::from_min_max(
                    egui::pos2(mrect.left() + 6.0, mrect.top()),
                    egui::pos2(mrect.right() - 4.0, mrect.bottom()),
                );
                ui.painter().with_clip_rect(clip).text(
                    egui::pos2(mrect.left() + 6.0, mrect.center().y),
                    egui::Align2::LEFT_CENTER,
                    f.meta,
                    egui::FontId::proportional(theme::text::SMALL),
                    theme::text_muted(),
                );
                mresp.on_hover_text(f.meta);
            }
        }
    });
}

/// Render the Processing feature rows: icon + name on the left, a live status
/// summary on the right (accent when the feature is applied), each opening its
/// editor dialog on click.
fn processing_body(ui: &mut egui::Ui, data: &SidePanelData<'_>, res: &mut SidePanelResult) {
    ui.spacing_mut().item_spacing.y = theme::space::XS;
    ui.add_space(theme::space::XS);
    let body_font = egui::FontId::proportional(theme::text::BODY);
    let small_font = egui::FontId::proportional(theme::text::SMALL);
    for row in data.processing {
        let (rect, resp) = ui.allocate_exact_size(
            egui::vec2(ui.available_width(), ROW_H),
            egui::Sense::click(),
        );
        if resp.hovered() {
            ui.painter().rect_filled(rect, theme::RADIUS, theme::bg());
        }
        let cy = rect.center().y;
        let left_col = if row.active { theme::accent() } else { theme::text_primary() };
        let right_col = if row.active { theme::accent() } else { theme::text_faint() };
        let left_galley = ui.painter().layout_no_wrap(
            format!("{}  {}", row.icon, row.name),
            body_font.clone(),
            left_col,
        );
        let left_w = left_galley.size().x;
        let left_h = left_galley.size().y;
        ui.painter().galley(
            egui::pos2(rect.left() + 6.0, cy - left_h * 0.5),
            left_galley,
            left_col,
        );

        // Elide the right-aligned summary so it never collides with the row name.
        let avail_r = (rect.width() - left_w - 22.0).max(0.0);
        if avail_r >= 14.0 && !row.summary.is_empty() {
            let measure = |s: &str| {
                ui.painter()
                    .layout_no_wrap(s.to_owned(), small_font.clone(), right_col)
                    .size()
                    .x
            };
            let shown = if measure(&row.summary) <= avail_r {
                row.summary.clone()
            } else {
                let mut chars: Vec<char> = row.summary.chars().collect();
                let mut out = String::new();
                while !chars.is_empty() {
                    chars.pop();
                    let cand: String = chars.iter().copied().chain(['…']).collect();
                    if measure(&cand) <= avail_r {
                        out = cand;
                        break;
                    }
                }
                out
            };
            if !shown.is_empty() {
                ui.painter().text(
                    egui::pos2(rect.right() - 6.0, cy),
                    egui::Align2::RIGHT_CENTER,
                    shown,
                    small_font.clone(),
                    right_col,
                );
            }
        }

        let tip = if row.active {
            format!("{} — {} (click to edit)", row.name, row.summary)
        } else {
            format!("Edit {}", row.name.to_lowercase())
        };
        if resp.on_hover_text(tip).clicked() {
            res.toggle_processing = Some(row.tool);
        }
    }
}

fn channels_body(
    ui:       &mut egui::Ui,
    data:     &SidePanelData<'_>,
    ch_buf:   &mut String,
    ch_focus: bool,
    res:      &mut SidePanelResult,
) {
    ui.style_mut().wrap_mode = Some(egui::TextWrapMode::Truncate);
    if data.channels.is_empty() {
        ui.add_space(theme::space::SM);
        ui.label(egui::RichText::new("No file focused.").color(theme::text_faint()).small());
        return;
    }

    // Compact channel search filter (for 64–256ch recordings).
    let filter_id = ui.id().with("side_panel_ch_filter");
    let mut query: String = ui.ctx().data(|d| d.get_temp::<String>(filter_id)).unwrap_or_default();
    let mut query_changed = false;
    ui.allocate_ui_with_layout(
        egui::vec2(ui.available_width(), theme::CONTROL_H),
        egui::Layout::right_to_left(egui::Align::Center),
        |ui| {
            ui.spacing_mut().item_spacing.x = theme::space::SM;
            if !query.is_empty()
                && ui
                    .add(egui::Button::new(icon::X).frame(false))
                    .on_hover_text("Clear filter")
                    .clicked()
            {
                query.clear();
                query_changed = true;
            }
            let resp = ui.add(
                egui::TextEdit::singleline(&mut query)
                    .hint_text(format!("{} Filter channels…", icon::MAGNIFYING_GLASS))
                    .desired_width(ui.available_width().max(40.0)),
            );
            if resp.changed() {
                query_changed = true;
            }
        },
    );
    if query_changed {
        ui.ctx().data_mut(|d| d.insert_temp(filter_id, query.clone()));
    }
    ui.add_space(theme::space::XS);

    let needle = query.trim().to_ascii_lowercase();
    let filtering = !needle.is_empty();

    // Bulk visibility controls (disabled when already all-on / all-off).
    let visible_n = data.channels.iter().filter(|c| c.visible).count();
    let matched_n = if filtering {
        data.channels
            .iter()
            .filter(|c| c.name.to_ascii_lowercase().contains(&needle))
            .count()
    } else {
        data.channels.len()
    };
    ui.horizontal(|ui| {
        if ui
            .add_enabled(visible_n < data.channels.len(), egui::Button::new("Show all").frame(false))
            .clicked()
        {
            res.channel_set_all = Some(true);
        }
        ui.label(egui::RichText::new("·").color(theme::text_faint()));
        if ui
            .add_enabled(visible_n > 0, egui::Button::new("Hide all").frame(false))
            .clicked()
        {
            res.channel_set_all = Some(false);
        }
        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
            let count_txt = if filtering {
                format!("{matched_n} match{}", if matched_n == 1 { "" } else { "es" })
            } else {
                format!("{visible_n}/{}", data.channels.len())
            };
            ui.label(
                egui::RichText::new(count_txt)
                    .color(theme::text_faint())
                    .small(),
            );
        });
    });
    ui.add_space(theme::space::XS);

    egui::ScrollArea::vertical().auto_shrink([false, false]).show(ui, |ui| {
        if filtering && matched_n == 0 {
            ui.add_space(theme::space::SM);
            ui.label(egui::RichText::new("No matching channels.").color(theme::text_faint()).small());
            return;
        }
        for (i, row) in data.channels.iter().enumerate() {
            if filtering && !row.name.to_ascii_lowercase().contains(&needle) {
                continue;
            }
            ui.horizontal(|ui| {
                // Show/hide.
                let mut vis = row.visible;
                if ui.checkbox(&mut vis, "").on_hover_text("Show / hide").changed() {
                    res.channel_toggle = Some(i);
                }

                // Inline rename for the row being edited.
                if data.channel_edit == Some(i) {
                    let resp = ui.add(
                        egui::TextEdit::singleline(ch_buf).desired_width(f32::INFINITY),
                    );
                    if ch_focus { resp.request_focus(); }
                    if resp.lost_focus() {
                        res.channel_commit_rename = Some((i, ch_buf.clone()));
                    }
                    return;
                }

                // Name cell: drag = reorder (unfiltered), single-click = jump, double = rename.
                let (rect, resp) = ui.allocate_exact_size(
                    egui::vec2(ui.available_width(), ROW_H),
                    if filtering { egui::Sense::click() } else { egui::Sense::click_and_drag() },
                );
                // Rows are plain text by default so the list stays lighter than
                // the data it indexes.  A row currently scrolled into the plot is
                // the meaningful "active" state: a 2px structure left border + a
                // subtle fill.  A merely-hovered row gets the subtle fill alone.
                if row.on_screen {
                    ui.painter().rect_filled(rect, theme::RADIUS, theme::accent_weak());
                    let border = egui::Rect::from_min_max(
                        rect.left_top(), egui::pos2(rect.left() + 2.0, rect.bottom()));
                    ui.painter().rect_filled(border, 0.0, theme::accent());
                } else if resp.hovered() {
                    ui.painter().rect_filled(rect, theme::RADIUS, theme::bg());
                }
                let color = if row.visible { theme::text_primary() } else { theme::text_faint() };
                ui.painter().text(
                    egui::pos2(rect.left() + 6.0, rect.center().y),
                    egui::Align2::LEFT_CENTER,
                    row.name,
                    egui::FontId::proportional(theme::text::BODY),
                    color,
                );

                if !filtering {
                    resp.dnd_set_drag_payload(i);
                }
                if resp.double_clicked() {
                    res.channel_begin_rename = Some(i);
                } else if resp.clicked() {
                    res.channel_jump = Some(i);
                }

                // Insertion marker + drop while another row is dragged over this.
                if !filtering {
                    if let (Some(p), Some(_)) = (
                        ui.input(|inp| inp.pointer.interact_pos()),
                        resp.dnd_hover_payload::<usize>(),
                    ) {
                        let before = p.y < rect.center().y;
                        let y = if before { rect.top() } else { rect.bottom() };
                        ui.painter().hline(rect.x_range(), y, egui::Stroke::new(2.0, theme::accent()));
                        if let Some(from) = resp.dnd_release_payload::<usize>() {
                            let to = if before { i } else { i + 1 };
                            res.channel_reorder = Some((*from, to));
                        }
                    }
                }
            });
        }
    });
}
