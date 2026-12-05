use crate::media::ffmpeg::HwEncoder;
use crate::ui::theme;
use crate::ui::widgets::{
    draw_pause_icon, draw_play_icon, draw_refresh_icon, draw_split_arrows, draw_stop_icon,
    format_timecode, studio_progress_bar, timeline_scrubber, toggle_chip,
};
use egui::{Color32, CornerRadius, Pos2, Rect, RichText, Sense, Stroke, StrokeKind, TextureId, Ui, Vec2};

pub struct ViewportActions {
    pub open_file: bool,
    pub open_url: bool,
    pub render_video: bool,
    pub save_image: bool,
    pub toggle_pause: bool,
    pub stop_render: bool,
    pub refresh_frame: bool,
    pub height_changed: bool,
    pub height_interacting: bool,
    pub height_committed: bool,
    pub scrub_changed: bool,
    pub toggle_live_play: bool,
    pub compare_changed: bool,
    pub effect_toggled: bool,
}

impl Default for ViewportActions {
    fn default() -> Self {
        Self {
            open_file: false,
            open_url: false,
            render_video: false,
            save_image: false,
            toggle_pause: false,
            stop_render: false,
            refresh_frame: false,
            height_changed: false,
            height_interacting: false,
            height_committed: false,
            scrub_changed: false,
            toggle_live_play: false,
            compare_changed: false,
            effect_toggled: false,
        }
    }
}

impl ViewportActions {
    pub fn merge(&mut self, other: Self) {
        self.open_file |= other.open_file;
        self.open_url |= other.open_url;
        self.render_video |= other.render_video;
        self.save_image |= other.save_image;
        self.toggle_pause |= other.toggle_pause;
        self.stop_render |= other.stop_render;
        self.refresh_frame |= other.refresh_frame;
        self.height_changed |= other.height_changed;
        self.height_interacting |= other.height_interacting;
        self.height_committed |= other.height_committed;
        self.scrub_changed |= other.scrub_changed;
        self.toggle_live_play |= other.toggle_live_play;
        self.compare_changed |= other.compare_changed;
        self.effect_toggled |= other.effect_toggled;
    }
}

pub struct ViewportState<'a> {
    pub texture: Option<(TextureId, u32, u32)>,
    pub has_media: bool,
    pub has_video: bool,
    pub orig_wh: (u32, u32),
    pub render_wh: (u32, u32),
    pub frame_ms: f32,
    pub fps: f64,
    pub live_play: &'a mut bool,
    pub current_frame: &'a mut u32,
    pub total_frames: u32,
    pub render_live_view: &'a mut bool,
    pub render_height: &'a mut u32,
    pub upscale_2x: &'a mut bool,
    pub effect_on: &'a mut bool,
    pub compare_mode: &'a mut bool,
    pub compare_split: &'a mut f32,
    pub lossless: &'a mut bool,
    pub available_encoders: &'a [HwEncoder],
    pub selected_encoder: &'a mut HwEncoder,
    pub is_rendering: bool,
    pub is_paused: bool,
    pub render_progress: f32,
    pub status_text: &'a str,
    pub ffmpeg_warning: Option<&'a str>,
}

fn draw_badge_pill(painter: &egui::Painter, anchor: Pos2, align_right: bool, label: &str) {
    let font = egui::FontId::proportional(10.5);
    let galley = painter.layout_no_wrap(label.to_string(), font.clone(), theme::TEXT_PRIMARY);
    let w = galley.size().x + 14.0;
    let h = 20.0;
    let min_x = if align_right { anchor.x - w } else { anchor.x };
    let rect = Rect::from_min_size(Pos2::new(min_x, anchor.y), Vec2::new(w, h));
    painter.rect_filled(rect, CornerRadius::same(4), Color32::from_rgba_unmultiplied(14, 17, 21, 195));
    painter.rect_stroke(rect, CornerRadius::same(4), Stroke::new(1.0_f32, theme::BORDER_STRONG), StrokeKind::Inside);
    painter.text(rect.center(), egui::Align2::CENTER_CENTER, label, font, theme::TEXT_PRIMARY);
}

fn icon_pill_button(
    ui: &mut Ui,
    w: f32,
    h: f32,
    fill: Color32,
    hover_fill: Color32,
    border: Color32,
    enabled: bool,
    draw_fn: impl FnOnce(&egui::Painter, Rect, Color32),
) -> egui::Response {
    let sense = if enabled { Sense::click() } else { Sense::hover() };
    let (rect, resp) = ui.allocate_exact_size(Vec2::new(w, h), sense);
    if ui.is_rect_visible(rect) {
        let bg = if !enabled {
            theme::BG_SIDEBAR
        } else if resp.hovered() {
            hover_fill
        } else {
            fill
        };
        let brd = if enabled { border } else { theme::BORDER_SUBTLE };
        let fg = if enabled { Color32::WHITE } else { theme::TEXT_MUTED };
        ui.painter().rect_filled(rect, CornerRadius::same(6), bg);
        ui.painter().rect_stroke(rect, CornerRadius::same(6), Stroke::new(1.0_f32, brd), StrokeKind::Inside);
        draw_fn(ui.painter(), rect, fg);
    }
    resp
}

pub fn render_canvas(ui: &mut Ui, st: &mut ViewportState<'_>) -> ViewportActions {
    let mut act = ViewportActions::default();

    if let Some(warn) = st.ffmpeg_warning {
        egui::Frame::NONE
            .fill(Color32::from_rgb(0x2A, 0x20, 0x16))
            .stroke(Stroke::new(1.0_f32, theme::ACCENT_AMBER.gamma_multiply(0.55)))
            .corner_radius(CornerRadius::same(6))
            .inner_margin(egui::Margin::symmetric(12, 6))
            .show(ui, |ui| {
                ui.label(RichText::new(warn).color(Color32::from_rgb(0xEB, 0xBE, 0x7A)).size(12.0));
            });
        ui.add_space(4.0);
    }

    let avail = ui.available_size();
    let (rect, _) = ui.allocate_exact_size(Vec2::new(avail.x.max(64.0), avail.y.max(64.0)), Sense::hover());

    if let Some((tex_id, tw, th)) = st.texture {
        let pad_rect = rect.shrink(10.0);
        let aspect = (tw as f32) / (th.max(1) as f32);
        let mut draw_w = pad_rect.width().max(32.0);
        let mut draw_h = draw_w / aspect;
        if draw_h > pad_rect.height().max(32.0) {
            draw_h = pad_rect.height().max(32.0);
            draw_w = draw_h * aspect;
        }
        let img_rect = Rect::from_center_size(pad_rect.center(), Vec2::new(draw_w, draw_h));
        ui.painter().image(
            tex_id,
            img_rect,
            Rect::from_min_max(Pos2::new(0.0, 0.0), Pos2::new(1.0, 1.0)),
            Color32::WHITE,
        );
        ui.painter().rect_stroke(
            img_rect,
            CornerRadius::ZERO,
            Stroke::new(1.0_f32, theme::BORDER_SUBTLE),
            StrokeKind::Outside,
        );

        if *st.compare_mode {
            let split = st.compare_split.clamp(0.0, 1.0);
            let split_x = img_rect.left() + img_rect.width() * split;
            ui.painter().line_segment(
                [Pos2::new(split_x, img_rect.top()), Pos2::new(split_x, img_rect.bottom())],
                Stroke::new(2.0_f32, Color32::from_rgba_unmultiplied(245, 248, 252, 225)),
            );
            let handle_c = Pos2::new(split_x, img_rect.center().y);
            ui.painter().circle_filled(handle_c, 11.0, theme::BG_DOCK);
            ui.painter().circle_stroke(handle_c, 11.0, Stroke::new(1.5_f32, theme::ACCENT_PETROL));
            draw_split_arrows(ui.painter(), handle_c, theme::TEXT_PRIMARY);

            draw_badge_pill(
                ui.painter(),
                Pos2::new(img_rect.left() + 10.0, img_rect.top() + 10.0),
                false,
                "ORIGINAL",
            );
            draw_badge_pill(
                ui.painter(),
                Pos2::new(img_rect.right() - 10.0, img_rect.top() + 10.0),
                true,
                &format!("NTSC · {:.0}%", split * 100.0),
            );

            let img_resp = ui.interact(img_rect, ui.id().with("compare_img"), Sense::click_and_drag());
            if img_resp.dragged() || img_resp.clicked() {
                if let Some(pos) = img_resp.interact_pointer_pos() {
                    if img_rect.width() > 1.0 {
                        *st.compare_split = ((pos.x - img_rect.left()) / img_rect.width()).clamp(0.0, 1.0);
                        act.compare_changed = true;
                    }
                }
            }
        }
    } else {
        let card_w = rect.width().min(380.0);
        let card_rect = Rect::from_center_size(rect.center(), Vec2::new(card_w, 136.0));
        ui.painter().rect_filled(card_rect, CornerRadius::same(10), theme::BG_DOCK);
        ui.painter().rect_stroke(card_rect, CornerRadius::same(10), Stroke::new(1.0_f32, theme::BORDER_SUBTLE), StrokeKind::Inside);
        ui.painter().text(
            Pos2::new(card_rect.center().x, card_rect.top() + 36.0),
            egui::Align2::CENTER_CENTER,
            "Load a Video or Image",
            egui::FontId::proportional(16.0),
            theme::TEXT_PRIMARY,
        );
        ui.painter().text(
            Pos2::new(card_rect.center().x, card_rect.top() + 62.0),
            egui::Align2::CENTER_CENTER,
            "Drag & drop a file onto the canvas or choose a source",
            egui::FontId::proportional(12.0),
            theme::TEXT_MUTED,
        );
        let btn_area = Rect::from_min_max(
            Pos2::new(card_rect.left() + 20.0, card_rect.top() + 84.0),
            Pos2::new(card_rect.right() - 20.0, card_rect.bottom() - 14.0),
        );
        let mut child = ui.new_child(egui::UiBuilder::new().max_rect(btn_area));
        child.horizontal_centered(|ui| {
            let pad = ((ui.available_width() - 186.0) * 0.5).max(0.0);
            ui.add_space(pad);
            let open_btn = egui::Button::new(RichText::new("Open File").color(Color32::WHITE))
                .fill(theme::ACCENT_PETROL);
            if ui.add_sized([92.0, 28.0], open_btn).clicked() {
                act.open_file = true;
            }
            if ui.add_sized([86.0, 28.0], egui::Button::new("Open URL")).clicked() {
                act.open_url = true;
            }
        });
    }

    act
}

pub fn render_bottom_dock(ui: &mut Ui, st: &mut ViewportState<'_>) -> ViewportActions {
    let mut act = ViewportActions::default();

    if st.has_video {
        if timeline_scrubber(ui, st.current_frame, st.total_frames, !st.is_rendering, st.is_rendering) {
            act.scrub_changed = true;
        }
        ui.horizontal(|ui| {
            let tc = format_timecode(*st.current_frame, st.fps);
            ui.label(RichText::new(tc).color(theme::TEXT_PRIMARY).size(11.5).monospace());
            if st.is_rendering {
                egui::Frame::NONE
                    .fill(theme::ACCENT_AMBER.gamma_multiply(0.22))
                    .stroke(Stroke::new(1.0_f32, theme::ACCENT_AMBER.gamma_multiply(0.65)))
                    .corner_radius(CornerRadius::same(4))
                    .inner_margin(egui::Margin::symmetric(6, 1))
                    .show(ui, |ui| {
                        ui.label(
                            RichText::new(if st.is_paused { "PAUSED" } else { "RENDERING" })
                                .color(Color32::from_rgb(0xEB, 0xBE, 0x7A))
                                .size(10.0)
                                .strong(),
                        );
                    });
            }
            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                ui.label(
                    RichText::new(format!("{} / {}", st.current_frame, st.total_frames))
                        .color(theme::TEXT_MUTED)
                        .size(11.5)
                        .monospace(),
                );
            });
        });
        ui.add_space(4.0);
    }

    ui.horizontal(|ui| {
        ui.spacing_mut().item_spacing = Vec2::new(6.0, 6.0);

        if st.has_video {
            let live_fill = if *st.live_play { theme::ACCENT_PETROL } else { theme::BG_SURFACE };
            let live_brd = if *st.live_play { theme::ACCENT_PETROL } else { theme::BORDER_STRONG };
            let live_lbl = if *st.live_play { "Pause" } else { "Live Preview" };
            let live_resp = icon_pill_button(
                ui,
                108.0,
                28.0,
                live_fill,
                if *st.live_play { theme::ACCENT_PETROL } else { theme::BG_SURFACE_HOVER },
                live_brd,
                !st.is_rendering,
                |painter, rect, fg| {
                    let icon_c = Pos2::new(rect.left() + 14.0, rect.center().y);
                    if *st.live_play {
                        draw_pause_icon(painter, icon_c, 10.0, fg);
                    } else {
                        draw_play_icon(painter, icon_c, 10.0, fg);
                    }
                    painter.text(
                        Pos2::new(rect.left() + 26.0, rect.center().y),
                        egui::Align2::LEFT_CENTER,
                        live_lbl,
                        egui::FontId::proportional(12.0),
                        fg,
                    );
                },
            );
            if live_resp.clicked() {
                *st.live_play = !*st.live_play;
                act.toggle_live_play = true;
            }

            let ref_resp = icon_pill_button(
                ui,
                28.0,
                28.0,
                theme::BG_SURFACE,
                theme::BG_SURFACE_HOVER,
                theme::BORDER_SUBTLE,
                !st.is_rendering,
                |painter, rect, fg| {
                    draw_refresh_icon(painter, rect.center(), 13.0, fg);
                },
            )
            .on_hover_text("Re-process frame");
            if ref_resp.clicked() {
                act.refresh_frame = true;
            }

            toggle_chip(ui, st.render_live_view, "Live View", true);
        }

        if toggle_chip(ui, st.effect_on, "Effect", true).changed() {
            act.effect_toggled = true;
        }
        if toggle_chip(ui, st.compare_mode, "Compare", true).changed() {
            act.compare_changed = true;
        }

        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
            if st.is_rendering {
                let stop_resp = icon_pill_button(
                    ui,
                    74.0,
                    28.0,
                    theme::STATUS_ERR,
                    Color32::from_rgb(0xD2, 0x62, 0x5E),
                    theme::STATUS_ERR,
                    true,
                    |painter, rect, fg| {
                        draw_stop_icon(painter, Pos2::new(rect.left() + 14.0, rect.center().y), 11.0, fg);
                        painter.text(
                            Pos2::new(rect.left() + 26.0, rect.center().y),
                            egui::Align2::LEFT_CENTER,
                            "Stop",
                            egui::FontId::proportional(12.0),
                            fg,
                        );
                    },
                );
                if stop_resp.clicked() {
                    act.stop_render = true;
                }

                let pause_lbl = if st.is_paused { "Resume" } else { "Pause" };
                let pause_resp = icon_pill_button(
                    ui,
                    82.0,
                    28.0,
                    theme::BG_SURFACE,
                    theme::BG_SURFACE_HOVER,
                    theme::BORDER_STRONG,
                    true,
                    |painter, rect, fg| {
                        let icon_c = Pos2::new(rect.left() + 14.0, rect.center().y);
                        if st.is_paused {
                            draw_play_icon(painter, icon_c, 10.0, fg);
                        } else {
                            draw_pause_icon(painter, icon_c, 10.0, fg);
                        }
                        painter.text(
                            Pos2::new(rect.left() + 26.0, rect.center().y),
                            egui::Align2::LEFT_CENTER,
                            pause_lbl,
                            egui::FontId::proportional(12.0),
                            fg,
                        );
                    },
                );
                if pause_resp.clicked() {
                    act.toggle_pause = true;
                }
            } else {
                let render_enabled = st.has_video && st.ffmpeg_warning.is_none();
                let cta_fill = if render_enabled {
                    theme::ACCENT_AMBER
                } else {
                    theme::BG_SURFACE
                };
                let cta_border = if render_enabled {
                    theme::ACCENT_AMBER
                } else {
                    theme::BORDER_SUBTLE
                };
                let cta_text = if render_enabled {
                    Color32::WHITE
                } else {
                    theme::TEXT_MUTED
                };
                let cta = egui::Button::new(
                    RichText::new("Render Video").color(cta_text).size(12.5).strong(),
                )
                .fill(cta_fill)
                .stroke(Stroke::new(1.0_f32, cta_border));
                if ui.add_enabled(render_enabled, cta).clicked() {
                    act.render_video = true;
                }
            }
        });
    });

    ui.add_space(4.0);
    ui.horizontal_wrapped(|ui| {
        ui.spacing_mut().item_spacing = Vec2::new(6.0, 6.0);

        egui::Frame::NONE
            .fill(theme::BG_CANVAS)
            .stroke(Stroke::new(1.0_f32, theme::BORDER_SUBTLE))
            .corner_radius(CornerRadius::same(6))
            .inner_margin(egui::Margin::symmetric(8, 2))
            .show(ui, |ui| {
                ui.add_enabled_ui(!st.is_rendering, |ui| {
                    ui.label(RichText::new("Res").color(theme::TEXT_MUTED).size(11.5));
                    let mut h_i32 = *st.render_height as i32;
                    let dv = ui.add_sized(
                        [54.0, 20.0],
                        egui::DragValue::new(&mut h_i32)
                            .range(10..=3000)
                            .speed(12)
                            .suffix("p"),
                    );
                    if dv.changed() {
                        *st.render_height = h_i32.clamp(10, 3000) as u32;
                        act.height_changed = true;
                        act.height_interacting = dv.dragged() || dv.has_focus();
                    }
                    if dv.drag_stopped() || dv.lost_focus() {
                        act.height_committed = true;
                    }
                    if st.has_media && ui.add_sized([36.0, 20.0], egui::Button::new("Orig")).clicked() {
                        *st.render_height = st.orig_wh.1.clamp(10, 3000);
                        act.height_changed = true;
                        act.height_committed = true;
                    }
                });
            });

        toggle_chip(ui, st.upscale_2x, "2x", !st.is_rendering);
        toggle_chip(ui, st.lossless, "Lossless", !st.is_rendering);

        ui.add_enabled_ui(!st.is_rendering && !*st.lossless, |ui| {
            egui::ComboBox::from_id_salt("encoder_combo")
                .height(26.0)
                .selected_text(RichText::new(st.selected_encoder.label()).size(12.0))
                .show_ui(ui, |ui| {
                    for &enc in st.available_encoders {
                        ui.selectable_value(st.selected_encoder, enc, enc.label());
                    }
                });
        });
    });

    ui.add_space(4.0);
    if st.is_rendering {
        let pct = (st.render_progress * 100.0).clamp(0.0, 100.0);
        studio_progress_bar(ui, st.render_progress, st.status_text, &format!("{pct:.0}%"));
    } else {
        ui.add(
            egui::Label::new(RichText::new(st.status_text).color(theme::TEXT_MUTED).size(11.5))
                .truncate(),
        )
        .on_hover_text(st.status_text);
    }

    act
}
