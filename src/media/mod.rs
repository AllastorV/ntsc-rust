use std::path::Path;

pub const VIDEO_EXTENSIONS: &[&str] = &[
    "mp4", "mkv", "avi", "webm", "mpg", "mpeg", "gif", "mov", "flv", "wmv", "ts", "m4v", "3gp",
    "ogv", "mxf", "vob", "m2ts", "mts", "f4v", "rm", "rmvb",
];

pub const IMAGE_EXTENSIONS: &[&str] = &[
    "png", "jpg", "jpeg", "webp", "bmp", "tiff", "tif", "tga", "ppm", "pgm", "pbm",
];

pub const IMAGE_SAVE_EXTENSIONS: &[&str] = &["png", "jpg", "jpeg", "bmp", "tiff", "tif", "webp"];

pub fn resize_to_height(w: u32, h: u32, target_h: u32) -> (u32, u32) {
    if w == 0 || h == 0 || target_h == 0 {
        return (w.max(2) / 2 * 2, h.max(2) / 2 * 2);
    }
    let rh = (target_h / 2 * 2).max(2);
    let k = (rh as f64) / (h as f64);
    let rw = (((w as f64) * k) as u32 / 2 * 2).max(2);
    (rw, rh)
}

pub fn is_video_path(path: &Path) -> bool {
    path.extension()
        .and_then(|e| e.to_str())
        .map(|ext| VIDEO_EXTENSIONS.contains(&ext.to_ascii_lowercase().as_str()))
        .unwrap_or(false)
}

pub fn is_image_path(path: &Path) -> bool {
    path.extension()
        .and_then(|e| e.to_str())
        .map(|ext| IMAGE_EXTENSIONS.contains(&ext.to_ascii_lowercase().as_str()))
        .unwrap_or(false)
}

pub mod export;
pub mod ffmpeg;
pub mod image_io;
pub mod stream;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn resize_to_height_always_returns_even_dimensions() {
        let (w, h) = resize_to_height(640, 480, 241);
        assert_eq!(w % 2, 0);
        assert_eq!(h % 2, 0);
    }
}
