use crate::engine::params::NtscParams;
use crate::ui::theme;
use egui::RichText;
use std::time::{Duration, Instant};

pub struct ConfigJsonDialogState {
    pub open: bool,
    pub buffer: String,
    pub error: Option<String>,
    pub copied_until: Option<Instant>,
}

impl ConfigJsonDialogState {
    pub fn closed() -> Self {
        Self {
            open: false,
            buffer: String::new(),
            error: None,
            copied_until: None,
        }
    }

    pub fn from_params(params: &NtscParams) -> Self {
        Self {
            open: true,
            buffer: params.to_ntscuda_json().unwrap_or_default(),
            error: None,
            copied_until: None,
        }
    }

    pub fn try_apply(&mut self, params: &mut NtscParams) -> Result<(), String> {
        match NtscParams::from_ntscuda_json(&self.buffer) {
            Ok(parsed) => {
                *params = parsed;
                self.error = None;
                self.open = false;
                Ok(())
            }
            Err(e) => {
                self.error = Some(e.clone());
                Err(e)
            }
        }
    }

    pub fn show(&mut self, ctx: &egui::Context, params: &mut NtscParams) -> bool {
        if !self.open {
            return false;
        }
        let mut applied = false;
        let mut close_clicked = false;
        egui::Window::new("Export / Import Config JSON")
            .collapsible(false)
            .resizable(true)
            .default_width(520.0)
            .show(ctx, |ui| {
                egui::ScrollArea::vertical()
                    .max_height(320.0)
                    .show(ui, |ui| {
                        ui.add(
                            egui::TextEdit::multiline(&mut self.buffer)
                                .code_editor()
                                .desired_width(f32::INFINITY)
                                .desired_rows(16),
                        );
                    });
                if let Some(err) = &self.error {
                    ui.label(RichText::new(err).color(theme::STATUS_ERR));
                }
                ui.horizontal(|ui| {
                    if ui.button("Apply JSON").clicked() {
                        if self.try_apply(params).is_ok() {
                            applied = true;
                        }
                    }
                    if ui.button("Copy").clicked() {
                        ui.ctx().copy_text(self.buffer.clone());
                        self.copied_until = Some(Instant::now() + Duration::from_secs(2));
                    }
                    if ui.button("Close").clicked() {
                        close_clicked = true;
                    }
                    if let Some(until) = self.copied_until {
                        if Instant::now() < until {
                            ui.label(RichText::new("Copied!").color(theme::STATUS_OK));
                            ctx.request_repaint_after(Duration::from_millis(250));
                        } else {
                            self.copied_until = None;
                        }
                    }
                });
            });
        if close_clicked {
            self.open = false;
        }
        applied
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::engine::params::NtscParams;

    #[test]
    fn json_dialog_rejects_bad_json_without_mutating_active_params() {
        let mut params = NtscParams::default();
        params._video_noise = 555;
        let mut dialog = ConfigJsonDialogState::from_params(&params);
        dialog.buffer = "{invalid".to_string();
        let res = dialog.try_apply(&mut params);
        assert!(res.is_err());
        assert_eq!(params._video_noise, 555);
    }
}
