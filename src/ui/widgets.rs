use crate::ui::theme;
use egui::{Color32, CornerRadius, Pos2, Rect, Response, RichText, Sense, Shape, Stroke, StrokeKind, Ui, Vec2};
use std::ops::RangeInclusive;

pub fn format_timecode(frame: u32, fps: f64) -> String {
    let safe_fps = if fps > 0.1 { fps } else { 24.0 };
    let total_secs = (frame as f64) / safe_fps;
    let mins = (total_secs / 60.0).floor() as u32;
    let secs = (total_secs % 60.0).floor() as u32;
    let sub_frames = ((frame as f64) % safe_fps.round().max(1.0)).floor() as u32;
    format!("{mins:02}:{secs:02}.{sub_frames:02}")
}

pub fn draw_play_icon(painter: &egui::Painter, center: Pos2, size: f32, color: Color32) {
    let r = size * 0.5;
    let pts = vec![
        Pos2::new(center.x - r * 0.6, center.y - r * 0.85),
        Pos2::new(center.x + r * 0.9, center.y),
        Pos2::new(center.x - r * 0.6, center.y + r * 0.85),
    ];
    painter.add(Shape::convex_polygon(pts, color, Stroke::NONE));
}

pub fn draw_pause_icon(painter: &egui::Painter, center: Pos2, size: f32, color: Color32) {
    let bar_w = (size * 0.24).max(2.0);
    let bar_h = size * 0.82;
    let gap = size * 0.18;
    let left = Rect::from_center_size(Pos2::new(center.x - gap - bar_w * 0.5, center.y), Vec2::new(bar_w, bar_h));
    let right = Rect::from_center_size(Pos2::new(center.x + gap + bar_w * 0.5, center.y), Vec2::new(bar_w, bar_h));
    painter.rect_filled(left, CornerRadius::same(1), color);
    painter.rect_filled(right, CornerRadius::same(1), color);
}

pub fn draw_stop_icon(painter: &egui::Painter, center: Pos2, size: f32, color: Color32) {
    let side = size * 0.72;
    let rect = Rect::from_center_size(center, Vec2::splat(side));
    painter.rect_filled(rect, CornerRadius::same(1), color);
}

pub fn draw_refresh_icon(painter: &egui::Painter, center: Pos2, size: f32, color: Color32) {
    let r = size * 0.42;
    let steps = 14usize;
    let start_a = -0.35f32;
    let span_a = 4.9f32;
    let mut pts = Vec::with_capacity(steps + 1);
    for i in 0..=steps {
        let a = start_a + span_a * (i as f32 / steps as f32);
        pts.push(Pos2::new(center.x + r * a.cos(), center.y + r * a.sin()));
    }
    painter.add(Shape::line(pts, Stroke::new(1.5_f32, color)));
    let tip = Pos2::new(center.x + r * start_a.cos(), center.y + r * start_a.sin());
    let arrow = vec![
        Pos2::new(tip.x - 4.0, tip.y - 1.5),
        Pos2::new(tip.x + 1.0, tip.y - 3.5),
        Pos2::new(tip.x + 1.5, tip.y + 2.0),
    ];
    painter.add(Shape::convex_polygon(arrow, color, Stroke::NONE));
}

pub fn draw_split_arrows(painter: &egui::Painter, center: Pos2, color: Color32) {
    let left_pts = vec![
        Pos2::new(center.x - 6.0, center.y),
        Pos2::new(center.x - 2.5, center.y - 3.0),
        Pos2::new(center.x - 2.5, center.y + 3.0),
    ];
    let right_pts = vec![
        Pos2::new(center.x + 6.0, center.y),
        Pos2::new(center.x + 2.5, center.y - 3.0),
        Pos2::new(center.x + 2.5, center.y + 3.0),
    ];
    painter.add(Shape::convex_polygon(left_pts, color, Stroke::NONE));
    painter.add(Shape::convex_polygon(right_pts, color, Stroke::NONE));
}

pub fn toggle_switch(ui: &mut Ui, on: &mut bool, label: &str) -> Response {
    ui.horizontal(|ui| {
        let avail_w = ui.available_width();
        ui.set_min_width(avail_w.min(280.0));
        ui.label(RichText::new(label).color(theme::TEXT_SECONDARY).size(12.0));
        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
            let desired_size = Vec2::new(32.0, 17.0);
            let (rect, mut resp) = ui.allocate_exact_size(desired_size, Sense::click());
            if resp.clicked() {
                *on = !*on;
                resp.mark_changed();
            }
            if ui.is_rect_visible(rect) {
                let how_on = ui.ctx().animate_bool_responsive(resp.id, *on);
                let fill = if *on {
                    theme::ACCENT_PETROL
                } else if resp.hovered() {
                    theme::BG_SURFACE_HOVER
                } else {
                    theme::BG_SURFACE
                };
                let border = if *on {
                    theme::ACCENT_PETROL
                } else if resp.hovered() {
                    theme::BORDER_STRONG
                } else {
                    theme::BORDER_SUBTLE
                };
                let radius = rect.height() * 0.5;
                ui.painter().rect_filled(rect, CornerRadius::same(radius as u8), fill);
                ui.painter().rect_stroke(rect, CornerRadius::same(radius as u8), Stroke::new(1.0_f32, border), StrokeKind::Inside);
                let thumb_r = radius - 2.5;
                let min_x = rect.left() + radius;
                let max_x = rect.right() - radius;
                let cx = min_x + (max_x - min_x) * how_on;
                let thumb_col = if *on { Color32::WHITE } else { theme::TEXT_SECONDARY };
                ui.painter().circle_filled(Pos2::new(cx, rect.center().y), thumb_r, thumb_col);
            }
            resp
        })
        .inner
    })
    .inner
}

pub fn toggle_chip(ui: &mut Ui, on: &mut bool, label: &str, enabled: bool) -> Response {
    let font = egui::FontId::proportional(12.0);
    let galley = ui.painter().layout_no_wrap(label.to_string(), font.clone(), theme::TEXT_PRIMARY);
    let desired = Vec2::new(galley.size().x + 28.0, 26.0);
    let sense = if enabled { Sense::click() } else { Sense::hover() };
    let (rect, mut resp) = ui.allocate_exact_size(desired, sense);
    if enabled && resp.clicked() {
        *on = !*on;
        resp.mark_changed();
    }
    if ui.is_rect_visible(rect) {
        let fill = if !enabled {
            theme::BG_SIDEBAR
        } else if *on {
            theme::ACCENT_PETROL.gamma_multiply(0.28)
        } else if resp.hovered() {
            theme::BG_SURFACE_HOVER
        } else {
            theme::BG_SURFACE
        };
        let border = if !enabled {
            theme::BORDER_SUBTLE
        } else if *on {
            theme::ACCENT_PETROL
        } else if resp.hovered() {
            theme::BORDER_STRONG
        } else {
            theme::BORDER_SUBTLE
        };
        let text_col = if !enabled {
            theme::TEXT_MUTED
        } else if *on {
            theme::TEXT_PRIMARY
        } else {
            theme::TEXT_SECONDARY
        };
        let dot_col = if !enabled {
            theme::TEXT_MUTED
        } else if *on {
            theme::ACCENT_PETROL
        } else {
            theme::TEXT_MUTED
        };
        ui.painter().rect_filled(rect, CornerRadius::same(6), fill);
        ui.painter().rect_stroke(rect, CornerRadius::same(6), Stroke::new(1.0_f32, border), StrokeKind::Inside);
        ui.painter().circle_filled(Pos2::new(rect.left() + 11.0, rect.center().y), 3.0, dot_col);
        ui.painter().text(
            Pos2::new(rect.left() + 19.0, rect.center().y),
            egui::Align2::LEFT_CENTER,
            label,
            font,
            text_col,
        );
    }
    resp
}

pub fn segmented_pills<T: Copy + PartialEq>(ui: &mut Ui, current: &mut T, items: &[(T, &str)]) -> bool {
    let mut changed = false;
    let total_w = ui.available_width().max(120.0);
    let count = items.len().max(1) as f32;
    let (outer_rect, _) = ui.allocate_exact_size(Vec2::new(total_w, 28.0), Sense::hover());
    ui.painter().rect_filled(outer_rect, CornerRadius::same(6), theme::BG_CANVAS);
    ui.painter().rect_stroke(outer_rect, CornerRadius::same(6), Stroke::new(1.0_f32, theme::BORDER_SUBTLE), StrokeKind::Inside);

    let inner = outer_rect.shrink(2.0);
    let seg_w = inner.width() / count;
    let font = egui::FontId::proportional(12.0);

    for (idx, (val, label)) in items.iter().enumerate() {
        let seg_rect = Rect::from_min_max(
            Pos2::new(inner.left() + seg_w * (idx as f32), inner.top()),
            Pos2::new(inner.left() + seg_w * ((idx + 1) as f32), inner.bottom()),
        );
        let resp = ui.interact(seg_rect, ui.id().with(("seg", idx, *label)), Sense::click());
        let active = *current == *val;
        if resp.clicked() && !active {
            *current = *val;
            changed = true;
        }
        if active {
            ui.painter().rect_filled(seg_rect, CornerRadius::same(5), theme::ACCENT_PETROL);
            ui.painter().text(seg_rect.center(), egui::Align2::CENTER_CENTER, *label, font.clone(), Color32::WHITE);
        } else {
            if resp.hovered() {
                ui.painter().rect_filled(seg_rect, CornerRadius::same(5), theme::BG_SURFACE);
            }
            let col = if resp.hovered() { theme::TEXT_PRIMARY } else { theme::TEXT_SECONDARY };
            ui.painter().text(seg_rect.center(), egui::Align2::CENTER_CENTER, *label, font.clone(), col);
        }
    }
    changed
}

pub fn studio_slider_f32(
    ui: &mut Ui,
    label: &str,
    val: &mut f32,
    range: RangeInclusive<f32>,
    decimals: usize,
    suffix: &str,
) -> bool {
    let mut changed = false;
    let min_v = *range.start();
    let max_v = *range.end();
    let span = (max_v - min_v).max(1e-6);

    ui.vertical(|ui| {
        ui.spacing_mut().item_spacing.y = 2.0;
        ui.horizontal(|ui| {
            ui.label(RichText::new(label).color(theme::TEXT_SECONDARY).size(12.0));
            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                let speed = (span / 160.0).max(0.001);
                let mut dv = egui::DragValue::new(val)
                    .range(range.clone())
                    .speed(speed)
                    .max_decimals(decimals);
                if !suffix.is_empty() {
                    dv = dv.suffix(suffix);
                }
                if ui.add_sized([68.0, 20.0], dv).changed() {
                    changed = true;
                }
            });
        });

        let w = ui.available_width().max(60.0);
        let (rect, resp) = ui.allocate_exact_size(Vec2::new(w, 16.0), Sense::click_and_drag());
        let pad_x = 6.0_f32;
        let rail = Rect::from_min_max(
            Pos2::new(rect.left() + pad_x, rect.center().y - 2.0),
            Pos2::new((rect.right() - pad_x).max(rect.left() + pad_x + 4.0), rect.center().y + 2.0),
        );
        if (resp.dragged() || resp.clicked()) && rail.width() > 4.0 {
            if let Some(pos) = resp.interact_pointer_pos() {
                let t = ((pos.x - rail.left()) / rail.width()).clamp(0.0, 1.0);
                *val = min_v + span * t;
                changed = true;
            }
        }
        if ui.is_rect_visible(rect) {
            let t = ((*val - min_v) / span).clamp(0.0, 1.0);
            ui.painter().rect_filled(rail, CornerRadius::same(2), theme::BG_CANVAS);
            ui.painter().rect_stroke(rail, CornerRadius::same(2), Stroke::new(1.0_f32, theme::BORDER_SUBTLE), StrokeKind::Inside);

            let knob_x = rail.left() + rail.width() * t;
            let fill = Rect::from_min_max(rail.min, Pos2::new(knob_x, rail.max.y));
            ui.painter().rect_filled(fill, CornerRadius::same(2), theme::ACCENT_PETROL);

            let thumb_r = if resp.hovered() || resp.dragged() { 5.5 } else { 4.2 };
            let thumb_col = if resp.dragged() { Color32::WHITE } else { theme::TEXT_PRIMARY };
            ui.painter().circle_filled(Pos2::new(knob_x, rect.center().y), thumb_r, thumb_col);
            ui.painter().circle_stroke(Pos2::new(knob_x, rect.center().y), thumb_r, Stroke::new(1.2_f32, theme::ACCENT_PETROL));
        }
    });

    changed
}

pub fn studio_slider_i32(
    ui: &mut Ui,
    label: &str,
    val: &mut i32,
    range: RangeInclusive<i32>,
    suffix: &str,
) -> bool {
    let mut changed = false;
    let min_v = *range.start();
    let max_v = *range.end();
    let span = (max_v - min_v).max(1) as f32;

    ui.vertical(|ui| {
        ui.spacing_mut().item_spacing.y = 2.0;
        ui.horizontal(|ui| {
            ui.label(RichText::new(label).color(theme::TEXT_SECONDARY).size(12.0));
            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                let speed = (span / 160.0).max(0.5);
                let mut dv = egui::DragValue::new(val).range(range.clone()).speed(speed);
                if !suffix.is_empty() {
                    dv = dv.suffix(suffix);
                }
                if ui.add_sized([68.0, 20.0], dv).changed() {
                    changed = true;
                }
            });
        });

        let w = ui.available_width().max(60.0);
        let (rect, resp) = ui.allocate_exact_size(Vec2::new(w, 16.0), Sense::click_and_drag());
        let pad_x = 6.0_f32;
        let rail = Rect::from_min_max(
            Pos2::new(rect.left() + pad_x, rect.center().y - 2.0),
            Pos2::new((rect.right() - pad_x).max(rect.left() + pad_x + 4.0), rect.center().y + 2.0),
        );
        if (resp.dragged() || resp.clicked()) && rail.width() > 4.0 {
            if let Some(pos) = resp.interact_pointer_pos() {
                let t = ((pos.x - rail.left()) / rail.width()).clamp(0.0, 1.0);
                *val = min_v + (span * t).round() as i32;
                changed = true;
            }
        }
        if ui.is_rect_visible(rect) {
            let t = ((*val - min_v) as f32 / span).clamp(0.0, 1.0);
            ui.painter().rect_filled(rail, CornerRadius::same(2), theme::BG_CANVAS);
            ui.painter().rect_stroke(rail, CornerRadius::same(2), Stroke::new(1.0_f32, theme::BORDER_SUBTLE), StrokeKind::Inside);

            let knob_x = rail.left() + rail.width() * t;
            let fill = Rect::from_min_max(rail.min, Pos2::new(knob_x, rail.max.y));
            ui.painter().rect_filled(fill, CornerRadius::same(2), theme::ACCENT_PETROL);

            let thumb_r = if resp.hovered() || resp.dragged() { 5.5 } else { 4.2 };
            let thumb_col = if resp.dragged() { Color32::WHITE } else { theme::TEXT_PRIMARY };
            ui.painter().circle_filled(Pos2::new(knob_x, rect.center().y), thumb_r, thumb_col);
            ui.painter().circle_stroke(Pos2::new(knob_x, rect.center().y), thumb_r, Stroke::new(1.2_f32, theme::ACCENT_PETROL));
        }
    });

    changed
}

pub fn timeline_scrubber(
    ui: &mut Ui,
    current_frame: &mut u32,
    total_frames: u32,
    enabled: bool,
    is_rendering: bool,
) -> bool {
    let mut changed = false;
    let max_f = total_frames.saturating_sub(1);
    let w = ui.available_width().max(80.0);
    let sense = if enabled && max_f > 0 {
        Sense::click_and_drag()
    } else {
        Sense::hover()
    };
    let (rect, resp) = ui.allocate_exact_size(Vec2::new(w, 18.0), sense);
    let pad_x = 7.0_f32;
    let rail = Rect::from_min_max(
        Pos2::new(rect.left() + pad_x, rect.center().y - 3.0),
        Pos2::new((rect.right() - pad_x).max(rect.left() + pad_x + 4.0), rect.center().y + 3.0),
    );
    if enabled && max_f > 0 && (resp.dragged() || resp.clicked()) && rail.width() > 4.0 {
        if let Some(pos) = resp.interact_pointer_pos() {
            let t = ((pos.x - rail.left()) / rail.width()).clamp(0.0, 1.0);
            let next = ((max_f as f32) * t).round() as u32;
            if next != *current_frame {
                *current_frame = next;
                changed = true;
            }
        }
    }
    if ui.is_rect_visible(rect) {
        let t = if max_f > 0 {
            ((*current_frame as f32) / (max_f as f32)).clamp(0.0, 1.0)
        } else {
            0.0
        };
        ui.painter().rect_filled(rail, CornerRadius::same(3), theme::BG_CANVAS);
        ui.painter().rect_stroke(rail, CornerRadius::same(3), Stroke::new(1.0_f32, theme::BORDER_SUBTLE), StrokeKind::Inside);

        let kx = rail.left() + rail.width() * t;
        let fill = Rect::from_min_max(rail.min, Pos2::new(kx, rail.max.y));
        let fill_col = if is_rendering {
            theme::ACCENT_AMBER
        } else if enabled {
            theme::ACCENT_PETROL
        } else {
            theme::BORDER_STRONG
        };
        ui.painter().rect_filled(fill, CornerRadius::same(3), fill_col);

        let tr = if resp.hovered() || resp.dragged() { 6.5 } else { 5.0 };
        let thumb_col = if enabled || is_rendering { Color32::WHITE } else { theme::TEXT_MUTED };
        ui.painter().circle_filled(Pos2::new(kx, rect.center().y), tr, thumb_col);
        ui.painter().circle_stroke(Pos2::new(kx, rect.center().y), tr, Stroke::new(1.5_f32, fill_col));
    }
    changed
}

pub fn studio_progress_bar(ui: &mut Ui, progress: f32, left_label: &str, right_label: &str) {
    let pct = progress.clamp(0.0, 1.0);
    ui.horizontal(|ui| {
        ui.label(RichText::new(left_label).color(theme::TEXT_SECONDARY).size(12.0));
        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
            ui.label(
                RichText::new(right_label)
                    .color(theme::TEXT_PRIMARY)
                    .size(12.0)
                    .monospace()
                    .strong(),
            );
        });
    });
    let w = ui.available_width().max(60.0);
    let (rect, _) = ui.allocate_exact_size(Vec2::new(w, 6.0), Sense::hover());
    if ui.is_rect_visible(rect) {
        ui.painter().rect_filled(rect, CornerRadius::same(3), theme::BG_CANVAS);
        ui.painter().rect_stroke(rect, CornerRadius::same(3), Stroke::new(1.0_f32, theme::BORDER_SUBTLE), StrokeKind::Inside);
        if pct > 0.002 {
            let fill = Rect::from_min_max(
                rect.min,
                Pos2::new(rect.left() + rect.width() * pct, rect.max.y),
            );
            ui.painter().rect_filled(fill, CornerRadius::same(3), theme::ACCENT_PETROL);
        }
    }
}

pub fn section_header(ui: &mut Ui, id: &str, title: &str, default_open: bool, add_body: impl FnOnce(&mut Ui)) {
    let state_id = ui.make_persistent_id(id);
    let mut is_open = ui.ctx().data_mut(|d| *d.get_temp_mut_or(state_id, default_open));

    ui.add_space(4.0);
    let w = ui.available_width().max(120.0);
    let (rect, resp) = ui.allocate_exact_size(Vec2::new(w, 28.0), Sense::click());
    if resp.clicked() {
        is_open = !is_open;
        ui.ctx().data_mut(|d| d.insert_temp(state_id, is_open));
    }
    if ui.is_rect_visible(rect) {
        if resp.hovered() {
            ui.painter().rect_filled(rect, CornerRadius::same(6), theme::BG_SURFACE);
        }
        let cx = rect.left() + 10.0;
        let cy = rect.center().y;
        let chev_col = if resp.hovered() || is_open { theme::TEXT_PRIMARY } else { theme::TEXT_MUTED };
        let chev_pts = if is_open {
            vec![
                Pos2::new(cx - 3.5, cy - 2.0),
                Pos2::new(cx + 3.5, cy - 2.0),
                Pos2::new(cx, cy + 2.5),
            ]
        } else {
            vec![
                Pos2::new(cx - 2.0, cy - 3.5),
                Pos2::new(cx + 2.5, cy),
                Pos2::new(cx - 2.0, cy + 3.5),
            ]
        };
        ui.painter().add(Shape::convex_polygon(chev_pts, chev_col, Stroke::NONE));
        ui.painter().text(
            Pos2::new(rect.left() + 22.0, cy),
            egui::Align2::LEFT_CENTER,
            title,
            egui::FontId::proportional(13.0),
            theme::TEXT_PRIMARY,
        );
    }
    if is_open {
        ui.indent(id, |ui| {
            ui.add_space(2.0);
            add_body(ui);
            ui.add_space(6.0);
        });
    }
    let sep_w = ui.available_width().max(40.0);
    let (sep_rect, _) = ui.allocate_exact_size(Vec2::new(sep_w, 1.0), Sense::hover());
    ui.painter().line_segment(
        [sep_rect.left_center(), sep_rect.right_center()],
        Stroke::new(1.0_f32, theme::BORDER_SUBTLE),
    );
}
