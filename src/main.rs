#![cfg_attr(not(debug_assertions), windows_subsystem = "windows")]

use ntsc_rust::ui::{NtscStudioApp, StartupOptions};
use std::path::PathBuf;
use std::sync::Arc;

static APP_ICON_PNG: &[u8] = include_bytes!("../assets/app_icon.png");

fn load_app_icon() -> Option<egui::IconData> {
    let img = image::load_from_memory(APP_ICON_PNG).ok()?.to_rgba8();
    let (width, height) = img.dimensions();
    Some(egui::IconData {
        rgba: img.into_raw(),
        width,
        height,
    })
}

fn parse_startup_options() -> StartupOptions {
    let mut opts = StartupOptions::default();
    let mut args = std::env::args().skip(1);
    while let Some(arg) = args.next() {
        if arg == "--preset" {
            if let Some(name) = args.next() {
                opts.preset_name = Some(name);
            }
        } else if arg == "--compare" {
            opts.compare_mode = true;
        } else if !arg.starts_with("--") && opts.open_path.is_none() {
            opts.open_path = Some(PathBuf::from(arg));
        }
    }
    opts
}

fn main() -> eframe::Result<()> {
    let startup = parse_startup_options();
    let mut viewport = egui::ViewportBuilder::default()
        .with_inner_size([1280.0, 800.0])
        .with_min_inner_size([960.0, 640.0])
        .with_drag_and_drop(true);
    if let Some(icon) = load_app_icon() {
        viewport = viewport.with_icon(Arc::new(icon));
    }

    let options = eframe::NativeOptions {
        viewport,
        renderer: eframe::Renderer::Wgpu,
        ..Default::default()
    };

    eframe::run_native(
        "NTSC Rust — Analog & VHS Studio",
        options,
        Box::new(move |cc| Ok(Box::new(NtscStudioApp::new_with_options(cc, startup)))),
    )
}
