use crate::engine::params::{AudioParams, NtscParams, VhsSpeed};
use crate::engine::BackendKind;
use crate::media::ffmpeg::FfmpegTools;
use crate::ui::theme;
use crate::ui::widgets::{section_header, segmented_pills, studio_slider_f32, studio_slider_i32, toggle_switch};
use egui::{CornerRadius, RichText, Stroke, Ui};

pub fn visible_in_pro_mode(is_pro_param: bool, pro_mode: bool) -> bool {
    !is_pro_param || pro_mode
}

pub fn default_height_for(orig_h: u32) -> u32 {
    if orig_h > 600 {
        600
    } else {
        (orig_h / 120 * 120).max(120)
    }
}

pub struct MediaCapabilities {
    pub has_ffmpeg: bool,
    pub backend: BackendKind,
}

impl MediaCapabilities {
    pub fn new(tools: Option<&FfmpegTools>, backend: BackendKind) -> Self {
        Self {
            has_ffmpeg: tools.is_some(),
            backend,
        }
    }

    pub fn can_process_video(&self) -> bool {
        self.has_ffmpeg
    }

    pub fn can_process_images(&self) -> bool {
        true
    }

    pub fn ffmpeg_warning(&self) -> Option<&'static str> {
        if self.has_ffmpeg {
            None
        } else {
            Some("ffmpeg/ffprobe missing — image mode only")
        }
    }
}

fn preset_matches(a: &NtscParams, b: &NtscParams) -> bool {
    a._emulating_vhs == b._emulating_vhs
        && a._vhs_head_switching == b._vhs_head_switching
        && a._output_vhs_tape_speed == b._output_vhs_tape_speed
        && a._video_noise == b._video_noise
        && a._video_chroma_noise == b._video_chroma_noise
        && a._video_chroma_loss == b._video_chroma_loss
        && (a._composite_preemphasis - b._composite_preemphasis).abs() < 1e-4
        && (a._ringing - b._ringing).abs() < 1e-4
}

pub fn render_controls_panel(
    ui: &mut Ui,
    params: &mut NtscParams,
    audio: &mut AudioParams,
    pro_mode: &mut bool,
    presets: &[(String, NtscParams)],
    on_seed_changed: &mut bool,
    on_open_json: &mut bool,
) -> bool {
    let mut changed = false;

    egui::Frame::NONE
        .fill(theme::BG_SURFACE)
        .stroke(Stroke::new(1.0_f32, theme::BORDER_SUBTLE))
        .corner_radius(CornerRadius::same(6))
        .inner_margin(egui::Margin::same(10))
        .show(ui, |ui| {
            ui.horizontal(|ui| {
                ui.label(RichText::new("Presets").color(theme::TEXT_PRIMARY).size(12.5).strong());
                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    if ui.button("JSON").clicked() {
                        *on_open_json = true;
                    }
                    if ui.button("Random").clicked() {
                        let t = std::time::SystemTime::now()
                            .duration_since(std::time::UNIX_EPOCH)
                            .map(|d| (d.subsec_nanos() ^ d.as_secs() as u32) % 10000)
                            .unwrap_or(42);
                        params.seed = t;
                        *on_seed_changed = true;
                        changed = true;
                    }
                    if ui.add_sized([54.0, 22.0], egui::DragValue::new(&mut params.seed).speed(1)).changed() {
                        *on_seed_changed = true;
                        changed = true;
                    }
                    ui.label(RichText::new("Seed").color(theme::TEXT_MUTED).size(11.5));
                });
            });
            ui.add_space(6.0);
            ui.horizontal_wrapped(|ui| {
                for (name, preset) in presets {
                    let active = preset_matches(params, preset);
                    let btn = if active {
                        egui::Button::new(RichText::new(name).color(egui::Color32::WHITE).size(12.0))
                            .fill(theme::ACCENT_PETROL)
                    } else {
                        egui::Button::new(RichText::new(name).color(theme::TEXT_SECONDARY).size(12.0))
                            .fill(theme::BG_DOCK)
                    };
                    if ui.add(btn).clicked() {
                        let keep_seed = params.seed;
                        let keep_interlaced = params.interlaced;
                        *params = preset.clone();
                        params.seed = keep_seed;
                        params.interlaced = keep_interlaced;
                        changed = true;
                    }
                }
            });
        });

    ui.add_space(4.0);

    section_header(ui, "sec_vhs_emu", "VHS Tape Emulation", true, |ui| {
        if toggle_switch(ui, &mut params._emulating_vhs, "Enable VHS Emulation").changed() {
            changed = true;
        }
        ui.add_space(4.0);
        ui.label(RichText::new("Tape Speed").color(theme::TEXT_MUTED).size(11.5));
        if segmented_pills(
            ui,
            &mut params._output_vhs_tape_speed,
            &[
                (VhsSpeed::Sp, "SP (2h)"),
                (VhsSpeed::Lp, "LP (4h)"),
                (VhsSpeed::Ep, "EP (6h)"),
            ],
        ) {
            params._emulating_vhs = true;
            changed = true;
        }
        ui.label(
            RichText::new(params._output_vhs_tape_speed.spec_hint())
                .color(theme::TEXT_MUTED)
                .size(11.0),
        );
        ui.add_space(4.0);
        changed |= studio_slider_f32(ui, "VHS Sharpen", &mut params._vhs_out_sharpen, 1.0..=5.0, 2, "");
        changed |= studio_slider_i32(ui, "Edge Wave", &mut params._vhs_edge_wave, 0..=10, " px");
        changed |= studio_slider_i32(ui, "Head Switch Speed", &mut params._head_switching_speed, 0..=100, "");
        if toggle_switch(ui, &mut params._vhs_head_switching, "Head Switching Tear").changed() {
            changed = true;
        }
        if toggle_switch(ui, &mut params._black_line_cut, "Cut 2% Black Line").changed() {
            changed = true;
        }
        if toggle_switch(ui, &mut params.interlaced, "Interlaced Fields").changed() {
            changed = true;
        }
    });

    section_header(ui, "sec_composite", "Composite & Noise", true, |ui| {
        changed |= studio_slider_f32(ui, "Composite Preemphasis", &mut params._composite_preemphasis, 0.0..=10.0, 2, "");
        if visible_in_pro_mode(true, *pro_mode) {
            changed |= studio_slider_f32(ui, "Preemphasis Cutoff", &mut params._composite_preemphasis_cut, 100_000.0..=5_000_000.0, 0, " Hz");
            changed |= studio_slider_i32(ui, "Subcarrier Amp", &mut params._subcarrier_amplitude, 1..=200, "");
            changed |= studio_slider_i32(ui, "Subcarrier Decode Amp", &mut params._subcarrier_amplitude_back, 1..=200, "");
            changed |= studio_slider_i32(ui, "Scanline Phase Shift", &mut params._video_scanline_phase_shift, 0..=270, "°");
            changed |= studio_slider_i32(ui, "Phase Shift Offset", &mut params._video_scanline_phase_shift_offset, 0..=3, "");
        }
        changed |= studio_slider_i32(ui, "Luma Noise", &mut params._video_noise, 0..=4200, "");
        changed |= studio_slider_i32(ui, "Chroma Noise", &mut params._video_chroma_noise, 0..=16_384, "");
        changed |= studio_slider_i32(ui, "Chroma Phase Noise", &mut params._video_chroma_phase_noise, 0..=50, "");
        changed |= studio_slider_i32(ui, "Chroma Loss", &mut params._video_chroma_loss, 0..=800, "");
    });

    section_header(ui, "sec_ringing", "Ringing & Color Bleed", true, |ui| {
        if visible_in_pro_mode(true, *pro_mode) {
            changed |= studio_slider_f32(ui, "Ringing", &mut params._ringing, 0.0..=1.0, 3, "");
        }
        changed |= studio_slider_i32(ui, "Ringing Power", &mut params._ringing_power, 0..=10, "");
        if visible_in_pro_mode(true, *pro_mode) {
            changed |= studio_slider_f32(ui, "Ringing Shift", &mut params._ringing_shift, 0.0..=3.0, 2, "");
            changed |= studio_slider_f32(ui, "Freq Noise Size", &mut params._freq_noise_size, 0.0..=2.0, 2, "");
            changed |= studio_slider_i32(ui, "Freq Noise Amp", &mut params._freq_noise_amplitude, 0..=5, "");
        }
        changed |= studio_slider_i32(ui, "Color Bleed Horiz", &mut params._color_bleed_horiz, 0..=10, " px");
        changed |= studio_slider_i32(ui, "Color Bleed Vert", &mut params._color_bleed_vert, 0..=10, " px");
    });

    section_header(ui, "sec_vhs_audio", "VHS Audio (Export)", true, |ui| {
        toggle_switch(ui, &mut audio.audio_process, "Enable VHS Audio");
        ui.add_enabled_ui(audio.audio_process, |ui| {
            let mut lp = audio.audio_lowpass as i32;
            if studio_slider_i32(ui, "Lowpass Cutoff", &mut lp, 1500..=14000, " Hz") {
                audio.audio_lowpass = lp.max(1500) as u32;
            }
            studio_slider_f32(ui, "Tape Saturation", &mut audio.audio_sat_beforevol, 1.0..=10.0, 2, "x");
            studio_slider_f32(ui, "Wow & Flutter", &mut audio.audio_wow_flutter, 0.0..=1.0, 2, "");
            studio_slider_f32(ui, "Tape Hiss", &mut audio.audio_noise_volume, 0.0..=0.25, 3, "");
            toggle_switch(ui, &mut audio.audio_mono, "Mono Linear Track");
        });
        ui.label(
            RichText::new("Applies during Render Video (EQ rolloff, tanh saturation, wow/flutter, pink hiss)")
                .color(theme::TEXT_MUTED)
                .size(11.0),
        );
    });

    if visible_in_pro_mode(true, *pro_mode) {
        section_header(ui, "sec_signal", "Advanced Signal Switches", false, |ui| {
            changed |= toggle_switch(ui, &mut params._color_bleed_before, "Color Bleed Before").changed();
            changed |= toggle_switch(ui, &mut params._enable_ringing2, "Enable Ringing 2D").changed();
            changed |= toggle_switch(ui, &mut params._composite_in_chroma_lowpass, "Composite In Chroma LP").changed();
            changed |= toggle_switch(ui, &mut params._composite_out_chroma_lowpass, "Composite Out Chroma LP").changed();
            changed |= toggle_switch(ui, &mut params._composite_out_chroma_lowpass_lite, "Composite Out LP Lite").changed();
            changed |= toggle_switch(ui, &mut params._nocolor_subcarrier, "Nocolor Subcarrier").changed();
            changed |= toggle_switch(ui, &mut params._vhs_chroma_vert_blend, "VHS Chroma Vert Blend").changed();
            changed |= toggle_switch(ui, &mut params._vhs_svideo_out, "VHS S-Video Out").changed();
            changed |= toggle_switch(ui, &mut params._output_ntsc, "NTSC Output (vs PAL)").changed();
        });
    }

    changed
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::engine::BackendKind;

    #[test]
    fn default_height_matches_ntscuda_rules() {
        assert_eq!(default_height_for(1080), 600);
        assert_eq!(default_height_for(480), 480);
        assert_eq!(default_height_for(300), 240);
        assert_eq!(default_height_for(80), 120);
    }

    #[test]
    fn studio_state_survives_missing_ffmpeg_with_image_mode_available() {
        let state = MediaCapabilities::new(None, BackendKind::Cpu);
        assert!(!state.can_process_video());
        assert!(state.can_process_images());
        assert!(state.ffmpeg_warning().is_some());
    }
}
