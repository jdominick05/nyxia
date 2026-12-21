use egui::{CornerRadius, Margin, ProgressBar, RichText, Stroke, Ui};

use super::widgets::accent_button;
use super::{NyxiaApp, open_external_https_url};
use crate::theme::{self, ThemePalette};
use crate::updater::{self, UpdateCheckOutcome};
use crate::version;

impl NyxiaApp {
    pub(super) fn render_update_banner(&mut self, ui: &mut Ui, palette: &ThemePalette) {
        if self.deterministic {
            return;
        }
        let Some(Ok(UpdateCheckOutcome::UpdateAvailable(info))) = self.update_status.clone() else {
            return;
        };
        if self.config.dismissed_update_tag.as_deref() == Some(info.tag_name.as_str()) {
            return;
        }

        let installing = self.jobs.active_update_install.clone();
        let can_install =
            info.asset_download_url.is_some() && info.checksums_download_url.is_some();

        egui::Frame::NONE
            .fill(palette.accent_soft_bg)
            .stroke(Stroke::new(1.0, palette.border))
            .corner_radius(CornerRadius::same(8))
            .inner_margin(Margin::symmetric(12, 8))
            .show(ui, |ui| {
                ui.set_min_width(ui.available_width());
                ui.horizontal_wrapped(|ui| {
                    ui.label(
                        RichText::new(format!(
                            "Update available: {} (installed {})",
                            info.tag_name,
                            version::display_version()
                        ))
                        .size(12.5)
                        .strong()
                        .color(palette.accent_bright),
                    );
                    if info.prerelease {
                        theme::pill_badge(
                            ui,
                            "PRE-RELEASE",
                            palette.badge_warn_bg,
                            palette.badge_warn_fg,
                            palette.badge_warn_border,
                        );
                    }
                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                        if ui
                            .add_enabled(
                                installing.is_none(),
                                theme::animated_button("Dismiss", palette),
                            )
                            .clicked()
                        {
                            self.config.dismissed_update_tag = Some(info.tag_name.clone());
                            self.persist_config();
                        }
                        if can_install
                            && ui
                                .add_enabled(
                                    installing.is_none(),
                                    accent_button(
                                        if installing.is_some() {
                                            "Updating..."
                                        } else {
                                            "Update & Relaunch"
                                        },
                                        palette,
                                    ),
                                )
                                .clicked()
                        {
                            self.update_action_err = None;
                            self.jobs.install_update_async(info.clone());
                        }
                        if ui
                            .add(theme::animated_button("View Release & Changelog", palette))
                            .clicked()
                        {
                            self.update_action_err = open_external_https_url(&info.html_url).err();
                        }
                    });
                });
                if let Some(active) = &installing {
                    ui.add_space(5.0);
                    ui.horizontal(|ui| {
                        ui.add(
                            ProgressBar::new(active.progress.fraction())
                                .desired_width(220.0)
                                .desired_height(6.0),
                        );
                        ui.label(
                            RichText::new(&active.progress.status_text)
                                .size(11.5)
                                .color(palette.text_secondary),
                        );
                    });
                }
                if let Some(err) = &self.update_action_err {
                    ui.add_space(3.0);
                    ui.label(RichText::new(err).size(11.5).color(palette.danger));
                }
            });
        ui.add_space(8.0);
    }

    pub(super) fn render_version_updates_card(&mut self, ui: &mut Ui, palette: &ThemePalette) {
        theme::card_frame(palette)
            .inner_margin(Margin::symmetric(13, 8))
            .show(ui, |ui| {
                ui.set_min_width(ui.available_width());
                ui.horizontal_wrapped(|ui| {
                    ui.label(
                        RichText::new("Version & Updates")
                            .size(15.0)
                            .strong()
                            .color(palette.text_primary),
                    );
                    let (badge_label, badge_bg, badge_fg, badge_border) = if self.update_checking {
                        (
                            "Checking...".to_string(),
                            palette.accent_soft_bg,
                            palette.accent_soft,
                            palette.border,
                        )
                    } else {
                        match &self.update_status {
                            Some(Ok(UpdateCheckOutcome::UpToDate { .. })) => (
                                "Up to date".to_string(),
                                palette.accent_soft_bg,
                                palette.accent_soft,
                                palette.border,
                            ),
                            Some(Ok(UpdateCheckOutcome::UpdateAvailable(info))) => (
                                format!("Update available: {}", info.tag_name),
                                palette.badge_warn_bg,
                                palette.badge_warn_fg,
                                palette.badge_warn_border,
                            ),
                            Some(Err(_)) => (
                                "Check failed".to_string(),
                                palette.badge_err_bg,
                                palette.danger,
                                palette.danger,
                            ),
                            None => (
                                "Not checked".to_string(),
                                palette.bg_card_elevated,
                                palette.text_muted,
                                palette.border_subtle,
                            ),
                        }
                    };
                    theme::pill_badge(ui, &badge_label, badge_bg, badge_fg, badge_border);
                });

                ui.add_space(4.0);
                let commit_sha = if self.deterministic {
                    "showcase"
                } else {
                    version::GIT_SHA
                };
                let target_label = if self.deterministic {
                    "portable/x86_64".to_string()
                } else {
                    format!("{}/{}", std::env::consts::OS, std::env::consts::ARCH)
                };
                ui.label(
                    RichText::new(format!(
                        "Installed: {} · Commit: {commit_sha} · Target: {target_label}",
                        version::display_version()
                    ))
                    .size(12.0)
                    .color(palette.text_secondary),
                );

                ui.add_space(6.0);
                let available_info = match &self.update_status {
                    Some(Ok(UpdateCheckOutcome::UpdateAvailable(info))) => Some(info.clone()),
                    _ => None,
                };
                let installing = self.jobs.active_update_install.clone();
                ui.horizontal_wrapped(|ui| {
                    let check_btn = ui.add_enabled(
                        !self.update_checking && installing.is_none(),
                        accent_button(
                            if self.update_checking {
                                "Checking for Updates..."
                            } else {
                                "Check for Updates Now"
                            },
                            palette,
                        ),
                    );
                    if check_btn.clicked()
                        && !self.deterministic
                        && !self.update_checking
                        && installing.is_none()
                    {
                        self.update_checking = true;
                        self.update_action_err = None;
                        self.jobs.check_updates_async(self.config.include_prereleases);
                    }

                    if ui
                        .add(theme::animated_button("Open Releases Page", palette))
                        .clicked()
                        && !self.deterministic
                    {
                        self.update_action_err =
                            open_external_https_url(updater::RELEASES_PAGE_URL).err();
                    }

                    if let Some(info) = &available_info {
                        if ui
                            .add(theme::animated_button(
                                "View Release & Changelog",
                                palette,
                            ))
                            .clicked()
                            && !self.deterministic
                        {
                            self.update_action_err =
                                open_external_https_url(&info.html_url).err();
                        }
                        if info.asset_download_url.is_some()
                            && info.checksums_download_url.is_some()
                            && ui
                                .add_enabled(
                                    installing.is_none(),
                                    accent_button(
                                        if installing.is_some() {
                                            "Updating..."
                                        } else {
                                            "Update & Relaunch"
                                        },
                                        palette,
                                    ),
                                )
                                .clicked()
                            && !self.deterministic
                        {
                            self.update_action_err = None;
                            self.jobs.install_update_async(info.clone());
                        }
                    }
                });

                if let Some(active) = &installing {
                    ui.add_space(5.0);
                    ui.horizontal(|ui| {
                        ui.add(
                            ProgressBar::new(active.progress.fraction())
                                .desired_width(240.0)
                                .desired_height(6.0),
                        );
                        ui.label(
                            RichText::new(&active.progress.status_text)
                                .size(11.5)
                                .color(palette.text_secondary),
                        );
                    });
                } else if self.update_checking {
                    ui.add_space(4.0);
                    let t = ui.ctx().input(|i| i.time) as f32;
                    let pulse = 0.25 + 0.55 * (0.5 + 0.5 * (t * 3.0).sin());
                    ui.add(
                        ProgressBar::new(pulse)
                            .desired_width(220.0)
                            .desired_height(6.0),
                    );
                }

                if let Some(Err(err)) = &self.update_status {
                    ui.add_space(4.0);
                    ui.label(RichText::new(err).size(11.5).color(palette.danger));
                }
                if let Some(err) = &self.update_action_err {
                    ui.add_space(3.0);
                    ui.label(RichText::new(err).size(11.5).color(palette.danger));
                }

                ui.add_space(6.0);
                ui.horizontal_wrapped(|ui| {
                    if ui
                        .checkbox(
                            &mut self.config.check_updates_on_startup,
                            "Check for updates automatically on startup",
                        )
                        .on_hover_cursor(egui::CursorIcon::PointingHand)
                        .changed()
                        && !self.deterministic
                    {
                        self.persist_config();
                    }
                    ui.add_space(10.0);
                    if ui
                        .checkbox(
                            &mut self.config.include_prereleases,
                            "Include pre-release builds (alpha / beta)",
                        )
                        .on_hover_cursor(egui::CursorIcon::PointingHand)
                        .changed()
                        && !self.deterministic
                    {
                        self.persist_config();
                    }
                });

                if let Some(dismissed) = self.config.dismissed_update_tag.clone() {
                    ui.add_space(4.0);
                    ui.horizontal_wrapped(|ui| {
                        ui.label(
                            RichText::new(format!("Dismissed reminder: {dismissed}"))
                                .size(11.5)
                                .color(palette.text_muted),
                        );
                        if ui
                            .add(theme::animated_button("Show Reminder Again", palette))
                            .clicked()
                            && !self.deterministic
                        {
                            self.config.dismissed_update_tag = None;
                            self.persist_config();
                        }
                    });
                }

                ui.add_space(4.0);
                ui.label(
                    RichText::new(
                        "Portable releases ship with SHA256SUMS.txt and SLSA Build Level 3 attestations.",
                    )
                    .size(11.0)
                    .color(palette.text_muted),
                );
            });
    }
}
