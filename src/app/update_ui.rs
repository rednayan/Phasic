//! In-app Updates modal & background update manager (behind `#[cfg(feature = "updater")]`).

use std::path::PathBuf;
use std::sync::mpsc::{Receiver, TryRecvError};
use std::sync::Arc;

use eframe::egui;
use egui_phosphor::regular as icon;

use crate::ui::theme::{self, UiExt as _};
use crate::update::install::{
    apply_downloaded_update, cleanup_stale_backups, detect_install_kind, relaunch_executable,
    reveal_in_file_manager, ApplyOutcome, InstallKind,
};
use crate::update::worker::{
    spawn_check, spawn_download, AvailableUpdate, CheckOptions, CheckOutcome, DownloadOptions,
    UpdateProgress,
};
use crate::update::{
    allow_loopback_http_default, load_state, mask_access_token, now_unix_secs,
    resolve_access_token, resolve_manifest_url, resolve_public_key, save_access_token, save_state,
    UpdateChannel, UpdateState, CURRENT_VERSION,
};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum BlockerKind {
    Hard,
    UnsavedEdits,
}

#[derive(Clone, Debug)]
pub(crate) struct SessionBlocker {
    pub kind:   BlockerKind,
    pub reason: String,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) enum UpdateUiAction {
    None,
    QuitAndRelaunch,
}

pub(crate) enum UpdateUiStatus {
    Idle,
    Checking,
    Unconfigured,
    NeedsAccessKey,
    UpToDate { latest: String },
    Available(AvailableUpdate),
    Downloading {
        update:   AvailableUpdate,
        progress: Arc<UpdateProgress>,
    },
    Downloaded {
        update: AvailableUpdate,
        path:   PathBuf,
    },
    ManualAction {
        update:          AvailableUpdate,
        downloaded_path: PathBuf,
        command_hint:    Option<String>,
        message:         String,
    },
    Error(String),
}

pub(crate) struct UpdateManager {
    pub state:                 UpdateState,
    pub show_modal:            bool,
    pub install_kind:          InstallKind,
    pub status:                UpdateUiStatus,
    access_token:              Option<String>,
    token_draft:               String,
    editing_token:             bool,
    token_error:               Option<String>,
    check_rx:                  Option<Receiver<Result<CheckOutcome, String>>>,
    dl_rx:                     Option<Receiver<Result<PathBuf, String>>>,
    dl_update:                 Option<AvailableUpdate>,
    startup_checked:           bool,
    confirm_discard_dirty:     bool,
    copied_cmd_at:             Option<f64>,
}

impl Default for UpdateManager {
    fn default() -> Self {
        let access_token = if UpdateChannel::current() == UpdateChannel::Ai {
            resolve_access_token()
        } else {
            None
        };
        Self {
            state:                 load_state(),
            show_modal:            false,
            install_kind:          detect_install_kind(),
            status:                UpdateUiStatus::Idle,
            access_token,
            token_draft:           String::new(),
            editing_token:         false,
            token_error:           None,
            check_rx:              None,
            dl_rx:                 None,
            dl_update:             None,
            startup_checked:       false,
            confirm_discard_dirty: false,
            copied_cmd_at:         None,
        }
    }
}

impl UpdateManager {
    /// Non-skipped available version string for the subtle toolbar pill.
    pub(crate) fn toolbar_available_version(&self) -> Option<&str> {
        let ver = match &self.status {
            UpdateUiStatus::Available(u)
            | UpdateUiStatus::Downloading { update: u, .. }
            | UpdateUiStatus::Downloaded { update: u, .. }
            | UpdateUiStatus::ManualAction { update: u, .. } => u.manifest.version.as_str(),
            _ => return None,
        };
        if self.state.is_skipped(ver) {
            None
        } else {
            Some(ver)
        }
    }

    pub(crate) fn is_checking(&self) -> bool {
        matches!(self.status, UpdateUiStatus::Checking)
    }

    /// Run once on startup: remove leftover `.old` backups and fire a throttled 24h silent check.
    pub(crate) fn maybe_auto_check(&mut self, ctx: &egui::Context) {
        if self.startup_checked {
            return;
        }
        self.startup_checked = true;
        cleanup_stale_backups();
        if !self.state.should_auto_check(now_unix_secs()) {
            return;
        }
        if UpdateChannel::current() == UpdateChannel::Ai && self.access_token.is_none() {
            return;
        }
        if matches!(resolve_public_key(), Ok(Some(_))) {
            self.start_check(ctx, false);
        }
    }

    pub(crate) fn start_check(&mut self, ctx: &egui::Context, manual: bool) {
        if self.check_rx.is_some() || self.dl_rx.is_some() {
            return;
        }
        let channel = UpdateChannel::current();
        if channel == UpdateChannel::Ai {
            if self.access_token.is_none() {
                self.access_token = resolve_access_token();
            }
            if self.access_token.is_none() {
                if manual {
                    self.status = UpdateUiStatus::NeedsAccessKey;
                }
                return;
            }
        }
        let pubkey = match resolve_public_key() {
            Ok(Some(pk)) => pk,
            Ok(None) => {
                if manual {
                    self.status = UpdateUiStatus::Unconfigured;
                }
                return;
            }
            Err(e) => {
                self.status = UpdateUiStatus::Error(e);
                return;
            }
        };
        let opts = CheckOptions {
            channel,
            manifest_url:        resolve_manifest_url(channel),
            pubkey,
            current_version:     CURRENT_VERSION.to_string(),
            install_kind:        self.install_kind,
            bearer_token:        self.access_token.clone(),
            allow_loopback_http: allow_loopback_http_default(),
        };
        self.confirm_discard_dirty = false;
        self.status = UpdateUiStatus::Checking;
        self.check_rx = Some(spawn_check(ctx.clone(), opts));
    }

    fn start_download(&mut self, ctx: &egui::Context, update: AvailableUpdate) {
        let Some(dest_dir) = crate::paths::updates_dir() else {
            self.status = UpdateUiStatus::Error("Cannot determine user updates directory.".into());
            return;
        };
        let filename = update
            .artifact
            .url
            .rsplit('/')
            .next()
            .and_then(|s| s.split('?').next())
            .filter(|s| !s.is_empty() && !s.contains(".."))
            .unwrap_or("phasic-update.bin")
            .to_string();
        let (progress, rx) = spawn_download(
            ctx.clone(),
            update.artifact.clone(),
            dest_dir,
            filename,
            DownloadOptions {
                bearer_token:        self.access_token.clone(),
                allow_loopback_http: allow_loopback_http_default(),
            },
        );
        self.dl_update = Some(update.clone());
        self.dl_rx = Some(rx);
        self.status = UpdateUiStatus::Downloading { update, progress };
    }

    pub(crate) fn poll(&mut self, ctx: &egui::Context) {
        if let Some(rx) = &self.check_rx {
            match rx.try_recv() {
                Ok(res) => {
                    self.check_rx = None;
                    self.state.last_checked_unix = Some(now_unix_secs());
                    let _ = save_state(&self.state);
                    match res {
                        Ok(CheckOutcome::UpToDate { latest, .. }) => {
                            self.status = UpdateUiStatus::UpToDate { latest };
                        }
                        Ok(CheckOutcome::Available(avail)) => {
                            self.status = UpdateUiStatus::Available(avail);
                        }
                        Ok(CheckOutcome::Unconfigured) => {
                            self.status = UpdateUiStatus::Unconfigured;
                        }
                        Err(e) => {
                            self.status = UpdateUiStatus::Error(e);
                        }
                    }
                    ctx.request_repaint();
                }
                Err(TryRecvError::Disconnected) => {
                    self.check_rx = None;
                    self.status = UpdateUiStatus::Error("Update check worker terminated unexpectedly.".into());
                }
                Err(TryRecvError::Empty) => {
                    ctx.request_repaint_after(std::time::Duration::from_millis(120));
                }
            }
        }

        if let Some(rx) = &self.dl_rx {
            match rx.try_recv() {
                Ok(res) => {
                    self.dl_rx = None;
                    let update = self.dl_update.take();
                    match (res, update) {
                        (Ok(path), Some(u)) => {
                            self.status = UpdateUiStatus::Downloaded { update: u, path };
                        }
                        (Err(e), _) => {
                            self.status = UpdateUiStatus::Error(e);
                        }
                        (Ok(_), None) => {
                            self.status = UpdateUiStatus::Idle;
                        }
                    }
                    ctx.request_repaint();
                }
                Err(TryRecvError::Disconnected) => {
                    self.dl_rx = None;
                    self.dl_update = None;
                    self.status = UpdateUiStatus::Error("Download worker terminated unexpectedly.".into());
                }
                Err(TryRecvError::Empty) => {
                    ctx.request_repaint_after(std::time::Duration::from_millis(80));
                }
            }
        }
    }

    pub(crate) fn shutdown(&mut self) {
        if let UpdateUiStatus::Downloading { progress, .. } = &self.status {
            progress.cancel();
        }
    }
}

fn fmt_mb(bytes: u64) -> String {
    format!("{:.1} MB", bytes as f64 / (1024.0 * 1024.0))
}

fn fmt_last_checked(last: Option<u64>, now: u64) -> String {
    let Some(t) = last else {
        return "Never checked".into();
    };
    let diff = now.saturating_sub(t);
    if diff < 60 {
        "Checked just now".into()
    } else if diff < 3600 {
        format!("Checked {}m ago", diff / 60)
    } else if diff < 86_400 {
        format!("Checked {}h ago", diff / 3600)
    } else {
        format!("Checked {}d ago", diff / 86_400)
    }
}

pub(crate) fn render_modal(
    ctx:      &egui::Context,
    mgr:      &mut UpdateManager,
    blockers: &[SessionBlocker],
) -> UpdateUiAction {
    let mut open = mgr.show_modal;
    if ctx.input(|i| i.key_pressed(egui::Key::Escape)) {
        open = false;
    }
    let mut action = UpdateUiAction::None;
    let mut trigger_check = false;
    let mut trigger_download: Option<AvailableUpdate> = None;
    let mut trigger_apply: Option<(AvailableUpdate, PathBuf)> = None;
    let mut trigger_skip: Option<String> = None;

    let now_ui = ctx.input(|i| i.time);
    let recently_copied = mgr.copied_cmd_at.is_some_and(|t| now_ui - t < 2.5);

    egui::Window::new("Phasic Updates")
        .collapsible(false)
        .resizable(false)
        .anchor(egui::Align2::CENTER_CENTER, egui::Vec2::ZERO)
        .open(&mut open)
        .show(ctx, |ui| {
            ui.set_min_width(500.0);
            ui.set_max_width(540.0);

            // Header: current version + channel + install kind.
            ui.horizontal_wrapped(|ui| {
                ui.label(
                    egui::RichText::new(format!("Phasic v{CURRENT_VERSION}"))
                        .size(theme::text::HEADING)
                        .strong()
                        .color(theme::text_primary()),
                );
                theme::chip_badge(ui, UpdateChannel::current().label(), theme::accent());
                theme::chip_badge(ui, mgr.install_kind.label(), theme::text_muted());
            });
            ui.add_space(theme::space::SM);

            // AI Build access key bar (never shown in Standard builds).
            if UpdateChannel::current() == UpdateChannel::Ai {
                let mut save_token_now = false;
                let mut clear_token_now = false;
                theme::card(ui, |ui| {
                    if let Some(tok) = mgr.access_token.as_deref() {
                        if !mgr.editing_token {
                            ui.horizontal(|ui| {
                                ui.label(
                                    egui::RichText::new("Access key")
                                        .size(theme::text::SMALL)
                                        .color(theme::text_muted()),
                                );
                                ui.label(
                                    egui::RichText::new(mask_access_token(tok))
                                        .monospace()
                                        .size(theme::text::SMALL)
                                        .color(theme::text_primary()),
                                );
                                ui.with_layout(
                                    egui::Layout::right_to_left(egui::Align::Center),
                                    |ui| {
                                        if ui.button("Clear").clicked() {
                                            clear_token_now = true;
                                        }
                                        if ui.button("Change").clicked() {
                                            mgr.editing_token = true;
                                            mgr.token_draft.clear();
                                            mgr.token_error = None;
                                        }
                                    },
                                );
                            });
                        }
                    }
                    if mgr.access_token.is_none() || mgr.editing_token {
                        ui.label(
                            egui::RichText::new("Phasic Pro access key")
                                .size(theme::text::SMALL)
                                .strong()
                                .color(theme::text_primary()),
                        );
                        ui.horizontal(|ui| {
                            let resp = ui.add(
                                egui::TextEdit::singleline(&mut mgr.token_draft)
                                    .password(true)
                                    .desired_width(290.0)
                                    .hint_text("PHASIC-XXXX-XXXX-XXXX-XXXX"),
                            );
                            let enter = resp.lost_focus()
                                && ui.input(|i| i.key_pressed(egui::Key::Enter));
                            let can_save = !mgr.token_draft.trim().is_empty();
                            if ui
                                .add_enabled(can_save, egui::Button::new("Save & Check"))
                                .clicked()
                                || (enter && can_save)
                            {
                                save_token_now = true;
                            }
                            if mgr.access_token.is_some() && ui.button("Cancel").clicked() {
                                mgr.editing_token = false;
                                mgr.token_draft.clear();
                                mgr.token_error = None;
                            }
                        });
                    }
                    if let Some(err) = &mgr.token_error {
                        ui.label(
                            egui::RichText::new(err)
                                .size(theme::text::MICRO)
                                .color(theme::error()),
                        );
                    }
                });
                ui.add_space(theme::space::XS);

                if save_token_now {
                    let trimmed = mgr.token_draft.trim().to_string();
                    match save_access_token(Some(&trimmed)) {
                        Ok(()) => {
                            mgr.access_token = Some(trimmed);
                            mgr.token_draft.clear();
                            mgr.editing_token = false;
                            mgr.token_error = None;
                            trigger_check = true;
                        }
                        Err(e) => {
                            mgr.token_error = Some(format!("Could not save access key: {e}"));
                        }
                    }
                } else if clear_token_now {
                    match save_access_token(None) {
                        Ok(()) => {
                            mgr.access_token = None;
                            mgr.token_draft.clear();
                            mgr.editing_token = false;
                            mgr.token_error = None;
                            mgr.status = UpdateUiStatus::NeedsAccessKey;
                        }
                        Err(e) => {
                            mgr.token_error = Some(format!("Could not remove access key: {e}"));
                        }
                    }
                }
            }

            match &mgr.status {
                UpdateUiStatus::Idle => {
                    theme::card(ui, |ui| {
                        ui.label(
                            egui::RichText::new(
                                "Check for signed Phasic releases from GitHub Releases.",
                            )
                            .size(theme::text::SMALL)
                            .color(theme::text_muted()),
                        );
                    });
                }
                UpdateUiStatus::Checking => {
                    theme::card(ui, |ui| {
                        ui.horizontal(|ui| {
                            crate::ui::loading::Busy::new("Checking for updates").inline(ui, 14.0, true);
                        });
                    });
                }
                UpdateUiStatus::Unconfigured => {
                    theme::card(ui, |ui| {
                        ui.horizontal_wrapped(|ui| {
                            ui.label(
                                egui::RichText::new(format!("{}  Signing key not embedded in this build", icon::INFO))
                                    .size(theme::text::BODY)
                                    .strong()
                                    .color(theme::text_primary()),
                            );
                        });
                        ui.add(
                            egui::Label::new(
                                egui::RichText::new(
                                    "In-app updates verify an Ed25519 signature before installing. \
                                     Official releases include the embedded verification key automatically; \
                                     source builds can download releases directly from GitHub.",
                                )
                                .size(theme::text::SMALL)
                                .color(theme::text_muted()),
                            )
                            .wrap(),
                        );
                        if ui
                            .link(egui::RichText::new("Open GitHub Releases").size(theme::text::SMALL))
                            .clicked()
                        {
                            ui.ctx().output_mut(|o| {
                                o.open_url = Some(egui::OpenUrl::new_tab(
                                    "https://github.com/rednayan/Phasic/releases",
                                ));
                            });
                        }
                    });
                }
                UpdateUiStatus::NeedsAccessKey => {
                    theme::card(ui, |ui| {
                        ui.label(
                            egui::RichText::new(format!("{}  Enter your Phasic Pro access key", icon::KEY))
                                .size(theme::text::BODY)
                                .strong()
                                .color(theme::text_primary()),
                        );
                        ui.add(
                            egui::Label::new(
                                egui::RichText::new(
                                    "Phasic Pro live updates authenticate against phasicapp.com using your \
                                     access key. Phasic continues to run fully offline without a key.",
                                )
                                .size(theme::text::SMALL)
                                .color(theme::text_muted()),
                            )
                            .wrap(),
                        );
                        if ui
                            .link(egui::RichText::new("Get an access key at phasicapp.com/download").size(theme::text::SMALL))
                            .clicked()
                        {
                            ui.ctx().output_mut(|o| {
                                o.open_url = Some(egui::OpenUrl::new_tab(
                                    "https://phasicapp.com/download",
                                ));
                            });
                        }
                    });
                }
                UpdateUiStatus::UpToDate { latest } => {
                    theme::card(ui, |ui| {
                        ui.horizontal(|ui| {
                            ui.label(
                                egui::RichText::new(format!("{}  You are up to date", icon::CHECK_CIRCLE))
                                    .size(theme::text::BODY)
                                    .strong()
                                    .color(theme::success()),
                            );
                        });
                        ui.label(
                            egui::RichText::new(format!(
                                "Phasic v{CURRENT_VERSION} is the latest {} release (server reports v{latest}).",
                                UpdateChannel::current().label()
                            ))
                            .size(theme::text::SMALL)
                            .color(theme::text_muted()),
                        );
                    });
                }
                UpdateUiStatus::Available(avail) => {
                    theme::card(ui, |ui| {
                        ui.horizontal_wrapped(|ui| {
                            ui.label(
                                egui::RichText::new(format!(
                                    "{}  Phasic v{} is available",
                                    icon::DOWNLOAD_SIMPLE, avail.manifest.version
                                ))
                                .size(theme::text::BODY)
                                .strong()
                                .color(theme::text_primary()),
                            );
                            theme::chip_badge(ui, &fmt_mb(avail.artifact.size), theme::text_muted());
                            theme::chip_badge(ui, "Ed25519 verified", theme::success());
                        });
                        if !avail.manifest.pub_date.is_empty() {
                            ui.label(
                                egui::RichText::new(format!(
                                    "v{} -> v{}  ·  Released {}",
                                    avail.current_version, avail.manifest.version, avail.manifest.pub_date
                                ))
                                .size(theme::text::MICRO)
                                .color(theme::text_faint()),
                            );
                        }
                        if !avail.manifest.notes.trim().is_empty() {
                            ui.add_space(4.0);
                            egui::Frame::none()
                                .fill(theme::surface())
                                .stroke(egui::Stroke::new(theme::BORDER_W, theme::border()))
                                .rounding(theme::RADIUS_SM)
                                .inner_margin(egui::Margin::symmetric(10.0, 8.0))
                                .show(ui, |ui| {
                                    ui.set_width(ui.available_width());
                                    egui::ScrollArea::vertical()
                                        .max_height(150.0)
                                        .id_salt("update_notes_scroll")
                                        .show(ui, |ui| {
                                            ui.add(
                                                egui::Label::new(
                                                    egui::RichText::new(avail.manifest.notes.trim())
                                                        .size(theme::text::SMALL)
                                                        .color(theme::text_primary()),
                                                )
                                                .wrap(),
                                            );
                                        });
                                });
                        }
                        ui.add_space(6.0);
                        ui.horizontal_wrapped(|ui| {
                            let primary_lbl = if avail.install_kind.can_self_apply() {
                                format!("{}  Download & Install", icon::DOWNLOAD_SIMPLE)
                            } else {
                                format!("{}  Download Verified Package", icon::DOWNLOAD_SIMPLE)
                            };
                            if ui.primary_button(primary_lbl).clicked() {
                                trigger_download = Some(avail.clone());
                            }
                            if ui
                                .button(format!("Skip v{}", avail.manifest.version))
                                .clicked()
                            {
                                trigger_skip = Some(avail.manifest.version.clone());
                            }
                            if let Some(url) = &avail.manifest.release_url {
                                if ui
                                    .link(egui::RichText::new("Release notes").size(theme::text::SMALL))
                                    .clicked()
                                {
                                    ui.ctx().output_mut(|o| {
                                        o.open_url = Some(egui::OpenUrl::new_tab(url));
                                    });
                                }
                            }
                        });
                    });
                }
                UpdateUiStatus::Downloading { update, progress } => {
                    let (done, total) = progress.snapshot();
                    let frac = if total > 0 {
                        (done as f32 / total as f32).clamp(0.0, 1.0)
                    } else {
                        0.0
                    };
                    theme::card(ui, |ui| {
                        ui.label(
                            egui::RichText::new(format!(
                                "Downloading Phasic v{}…",
                                update.manifest.version
                            ))
                            .size(theme::text::BODY)
                            .strong()
                            .color(theme::text_primary()),
                        );
                        ui.add(
                            egui::ProgressBar::new(frac)
                                .text(format!("{} / {}", fmt_mb(done), fmt_mb(total))),
                        );
                        ui.add_space(4.0);
                        if ui.button("Cancel download").clicked() {
                            progress.cancel();
                        }
                    });
                }
                UpdateUiStatus::Downloaded { update, path } => {
                    let hard_blockers: Vec<&SessionBlocker> = blockers
                        .iter()
                        .filter(|b| b.kind == BlockerKind::Hard)
                        .collect();
                    let dirty_blockers: Vec<&SessionBlocker> = blockers
                        .iter()
                        .filter(|b| b.kind == BlockerKind::UnsavedEdits)
                        .collect();

                    theme::card(ui, |ui| {
                        ui.horizontal_wrapped(|ui| {
                            ui.label(
                                egui::RichText::new(format!(
                                    "{}  Phasic v{} verified & ready",
                                    icon::SHIELD_CHECK, update.manifest.version
                                ))
                                .size(theme::text::BODY)
                                .strong()
                                .color(theme::success()),
                            );
                            theme::chip_badge(ui, "SHA-256 + Ed25519 OK", theme::success());
                        });

                        if !hard_blockers.is_empty() {
                            ui.add_space(4.0);
                            egui::Frame::none()
                                .fill(theme::warn().gamma_multiply(0.12))
                                .stroke(egui::Stroke::new(theme::BORDER_W, theme::warn().gamma_multiply(0.5)))
                                .rounding(theme::RADIUS_SM)
                                .inner_margin(egui::Margin::symmetric(8.0, 6.0))
                                .show(ui, |ui| {
                                    ui.set_width(ui.available_width());
                                    ui.label(
                                        egui::RichText::new(format!(
                                            "{}  Finish active tasks before restarting:",
                                            icon::WARNING
                                        ))
                                        .size(theme::text::SMALL)
                                        .strong()
                                        .color(theme::warn()),
                                    );
                                    for b in &hard_blockers {
                                        ui.label(
                                            egui::RichText::new(format!("• {}", b.reason))
                                                .size(theme::text::MICRO)
                                                .color(theme::text_primary()),
                                        );
                                    }
                                });
                        } else if !dirty_blockers.is_empty() {
                            ui.add_space(4.0);
                            egui::Frame::none()
                                .fill(theme::warn().gamma_multiply(0.10))
                                .stroke(egui::Stroke::new(theme::BORDER_W, theme::warn().gamma_multiply(0.45)))
                                .rounding(theme::RADIUS_SM)
                                .inner_margin(egui::Margin::symmetric(8.0, 6.0))
                                .show(ui, |ui| {
                                    ui.set_width(ui.available_width());
                                    for b in &dirty_blockers {
                                        ui.label(
                                            egui::RichText::new(format!("{}  {}", icon::WARNING, b.reason))
                                                .size(theme::text::MICRO)
                                                .color(theme::text_primary()),
                                        );
                                    }
                                });
                        }

                        ui.add_space(6.0);
                        ui.horizontal_wrapped(|ui| {
                            if update.install_kind == InstallKind::DevBuild {
                                ui.label(
                                    egui::RichText::new(format!(
                                        "Developer build: verified package saved at {}",
                                        path.display()
                                    ))
                                    .size(theme::text::MICRO)
                                    .color(theme::text_muted()),
                                );
                                if ui.button(format!("{}  Open folder", icon::FOLDER_OPEN)).clicked() {
                                    reveal_in_file_manager(path);
                                }
                            } else if !hard_blockers.is_empty() {
                                ui.add_enabled(
                                    false,
                                    egui::Button::new(format!("{}  Install & Restart", icon::DOWNLOAD_SIMPLE)),
                                );
                            } else if !dirty_blockers.is_empty() && !mgr.confirm_discard_dirty {
                                if ui
                                    .primary_button(format!("{}  Install & Restart…", icon::DOWNLOAD_SIMPLE))
                                    .clicked()
                                {
                                    mgr.confirm_discard_dirty = true;
                                }
                            } else {
                                let lbl = if !dirty_blockers.is_empty() {
                                    format!("{}  Restart & Discard Unsaved Edits", icon::WARNING)
                                } else {
                                    format!("{}  Install & Restart", icon::DOWNLOAD_SIMPLE)
                                };
                                if ui.primary_button(lbl).clicked() {
                                    trigger_apply = Some((update.clone(), path.clone()));
                                }
                                if mgr.confirm_discard_dirty && ui.button("Cancel").clicked() {
                                    mgr.confirm_discard_dirty = false;
                                }
                            }
                        });
                    });
                }
                UpdateUiStatus::ManualAction {
                    update,
                    downloaded_path,
                    command_hint,
                    message,
                } => {
                    theme::card(ui, |ui| {
                        ui.label(
                            egui::RichText::new(format!(
                                "{}  Phasic v{} downloaded & verified",
                                icon::SHIELD_CHECK, update.manifest.version
                            ))
                            .size(theme::text::BODY)
                            .strong()
                            .color(theme::success()),
                        );
                        ui.add(
                            egui::Label::new(
                                egui::RichText::new(message)
                                    .size(theme::text::SMALL)
                                    .color(theme::text_muted()),
                            )
                            .wrap(),
                        );
                        if let Some(cmd) = command_hint {
                            egui::Frame::none()
                                .fill(theme::surface())
                                .stroke(egui::Stroke::new(theme::BORDER_W, theme::border()))
                                .rounding(theme::RADIUS_SM)
                                .inner_margin(egui::Margin::symmetric(8.0, 6.0))
                                .show(ui, |ui| {
                                    ui.set_width(ui.available_width());
                                    ui.label(
                                        egui::RichText::new(cmd)
                                            .monospace()
                                            .size(theme::text::MICRO)
                                            .color(theme::text_primary()),
                                    );
                                });
                        }
                        ui.add_space(4.0);
                        ui.horizontal_wrapped(|ui| {
                            if let Some(cmd) = command_hint {
                                let copy_lbl = if recently_copied {
                                    format!("{}  Copied", icon::CHECK)
                                } else {
                                    format!("{}  Copy command", icon::COPY)
                                };
                                if ui.primary_button(copy_lbl).clicked() {
                                    ui.ctx().output_mut(|o| o.copied_text = cmd.clone());
                                    mgr.copied_cmd_at = Some(now_ui);
                                }
                            }
                            if ui.button(format!("{}  Open folder", icon::FOLDER_OPEN)).clicked() {
                                reveal_in_file_manager(downloaded_path);
                            }
                        });
                    });
                }
                UpdateUiStatus::Error(err) => {
                    theme::card(ui, |ui| {
                        ui.label(
                            egui::RichText::new(format!("{}  Update check failed", icon::WARNING_CIRCLE))
                                .size(theme::text::BODY)
                                .strong()
                                .color(theme::error()),
                        );
                        ui.add(
                            egui::Label::new(
                                egui::RichText::new(err)
                                    .size(theme::text::SMALL)
                                    .color(theme::text_muted()),
                            )
                            .wrap(),
                        );
                    });
                }
            }

            ui.add_space(theme::space::SM);
            ui.separator();
            ui.add_space(theme::space::XS);

            // Footer: daily auto-check toggle + last checked + Check now button.
            ui.horizontal(|ui| {
                let mut auto = mgr.state.auto_check;
                if ui.checkbox(&mut auto, "Check automatically (daily)").changed() {
                    mgr.state.auto_check = auto;
                    let _ = save_state(&mgr.state);
                }
                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    let busy = mgr.check_rx.is_some() || mgr.dl_rx.is_some();
                    if ui
                        .add_enabled(!busy, egui::Button::new("Check now"))
                        .clicked()
                    {
                        trigger_check = true;
                    }
                    ui.label(
                        egui::RichText::new(fmt_last_checked(
                            mgr.state.last_checked_unix,
                            now_unix_secs(),
                        ))
                        .size(theme::text::MICRO)
                        .color(theme::text_faint()),
                    );
                });
            });
        });

    if !open {
        mgr.show_modal = false;
    }
    if trigger_check {
        mgr.start_check(ctx, true);
    }
    if let Some(u) = trigger_download {
        mgr.start_download(ctx, u);
    }
    if let Some(ver) = trigger_skip {
        mgr.state.skipped_version = Some(ver);
        let _ = save_state(&mgr.state);
        mgr.show_modal = false;
    }
    if let Some((u, path)) = trigger_apply {
        match apply_downloaded_update(u.install_kind, &u.selected_key, &path) {
            Ok(ApplyOutcome::RestartNow { relaunch_path }) => {
                if let Some(rp) = relaunch_path {
                    if let Err(e) = relaunch_executable(u.install_kind, &rp) {
                        mgr.status = UpdateUiStatus::Error(format!(
                            "Update installed, but relaunch failed ({e}). Please reopen Phasic manually."
                        ));
                    } else {
                        action = UpdateUiAction::QuitAndRelaunch;
                    }
                } else {
                    action = UpdateUiAction::QuitAndRelaunch;
                }
            }
            Ok(ApplyOutcome::ManualAction {
                downloaded_path,
                command_hint,
                message,
            }) => {
                mgr.status = UpdateUiStatus::ManualAction {
                    update: u,
                    downloaded_path,
                    command_hint,
                    message,
                };
            }
            Err(e) => {
                mgr.status = UpdateUiStatus::Error(e);
            }
        }
    }

    action
}
