use egui::{Color32, CornerRadius, Stroke, Style, Visuals};

pub const BG_CANVAS: Color32 = Color32::from_rgb(0x0E, 0x11, 0x15);
pub const BG_DOCK: Color32 = Color32::from_rgb(0x14, 0x18, 0x1E);
pub const BG_SIDEBAR: Color32 = Color32::from_rgb(0x17, 0x1B, 0x22);
pub const BG_SURFACE: Color32 = Color32::from_rgb(0x1E, 0x24, 0x2D);
pub const BG_SURFACE_HOVER: Color32 = Color32::from_rgb(0x26, 0x2E, 0x3A);
pub const BORDER_SUBTLE: Color32 = Color32::from_rgb(0x28, 0x30, 0x3D);
pub const BORDER_STRONG: Color32 = Color32::from_rgb(0x39, 0x44, 0x56);
pub const ACCENT_PETROL: Color32 = Color32::from_rgb(0x3D, 0x7A, 0x9E);
pub const ACCENT_AMBER: Color32 = Color32::from_rgb(0xC4, 0x83, 0x3F);
pub const TEXT_PRIMARY: Color32 = Color32::from_rgb(0xE6, 0xEB, 0xF2);
pub const TEXT_SECONDARY: Color32 = Color32::from_rgb(0xA3, 0xAE, 0xBC);
pub const TEXT_MUTED: Color32 = Color32::from_rgb(0x6E, 0x79, 0x87);
pub const STATUS_OK: Color32 = Color32::from_rgb(0x4B, 0x94, 0x70);
pub const STATUS_ERR: Color32 = Color32::from_rgb(0xC2, 0x56, 0x52);

pub fn apply_studio_theme(ctx: &egui::Context) {
    let mut style = Style::default();
    style.spacing.item_spacing = egui::vec2(8.0, 6.0);
    style.spacing.button_padding = egui::vec2(10.0, 5.0);
    style.spacing.interact_size = egui::vec2(40.0, 26.0);
    style.spacing.indent = 12.0;
    style.spacing.scroll.bar_width = 6.0;
    style.spacing.scroll.floating_width = 5.0;
    style.spacing.scroll.handle_min_length = 24.0;
    style.spacing.window_margin = egui::Margin::same(14);

    let mut visuals = Visuals::dark();
    visuals.panel_fill = BG_SIDEBAR;
    visuals.window_fill = BG_DOCK;
    visuals.extreme_bg_color = BG_CANVAS;
    visuals.faint_bg_color = BG_SURFACE;
    visuals.window_corner_radius = CornerRadius::same(8);
    visuals.window_stroke = Stroke::new(1.0_f32, BORDER_STRONG);
    visuals.menu_corner_radius = CornerRadius::same(6);
    visuals.popup_shadow = egui::Shadow {
        offset: [0, 6],
        blur: 16,
        spread: 0,
        color: Color32::from_black_alpha(120),
    };
    visuals.window_shadow = visuals.popup_shadow;

    visuals.selection.bg_fill = ACCENT_PETROL;
    visuals.selection.stroke = Stroke::new(1.0_f32, TEXT_PRIMARY);

    visuals.widgets.noninteractive.bg_fill = BG_SURFACE;
    visuals.widgets.noninteractive.weak_bg_fill = BG_SIDEBAR;
    visuals.widgets.noninteractive.bg_stroke = Stroke::new(1.0_f32, BORDER_SUBTLE);
    visuals.widgets.noninteractive.fg_stroke = Stroke::new(1.0_f32, TEXT_PRIMARY);
    visuals.widgets.noninteractive.corner_radius = CornerRadius::same(6);

    visuals.widgets.inactive.bg_fill = BG_SURFACE;
    visuals.widgets.inactive.weak_bg_fill = BG_SURFACE;
    visuals.widgets.inactive.bg_stroke = Stroke::new(1.0_f32, BORDER_SUBTLE);
    visuals.widgets.inactive.fg_stroke = Stroke::new(1.0_f32, TEXT_PRIMARY);
    visuals.widgets.inactive.corner_radius = CornerRadius::same(6);

    visuals.widgets.hovered.bg_fill = BG_SURFACE_HOVER;
    visuals.widgets.hovered.weak_bg_fill = BG_SURFACE_HOVER;
    visuals.widgets.hovered.bg_stroke = Stroke::new(1.0_f32, BORDER_STRONG);
    visuals.widgets.hovered.fg_stroke = Stroke::new(1.0_f32, Color32::WHITE);
    visuals.widgets.hovered.corner_radius = CornerRadius::same(6);

    visuals.widgets.active.bg_fill = ACCENT_PETROL;
    visuals.widgets.active.weak_bg_fill = ACCENT_PETROL;
    visuals.widgets.active.bg_stroke = Stroke::new(1.0_f32, ACCENT_PETROL);
    visuals.widgets.active.fg_stroke = Stroke::new(1.0_f32, Color32::WHITE);
    visuals.widgets.active.corner_radius = CornerRadius::same(6);

    visuals.widgets.open.bg_fill = BG_SURFACE_HOVER;
    visuals.widgets.open.weak_bg_fill = BG_SURFACE_HOVER;
    visuals.widgets.open.bg_stroke = Stroke::new(1.0_f32, ACCENT_PETROL);
    visuals.widgets.open.fg_stroke = Stroke::new(1.0_f32, TEXT_PRIMARY);
    visuals.widgets.open.corner_radius = CornerRadius::same(6);

    style.visuals = visuals;
    ctx.set_style(style);
}
