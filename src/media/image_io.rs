use image::codecs::jpeg::JpegEncoder;
use image::imageops::FilterType;
use image::{DynamicImage, ImageBuffer, ImageFormat, Rgba};
use std::fs::File;
use std::io::{BufWriter, Read};
use std::path::Path;

pub fn load_image_rgba(path: &Path) -> Result<(Vec<u8>, u32, u32), String> {
    let img = image::open(path).map_err(|e| format!("Failed to open image: {e}"))?;
    let rgba = img.to_rgba8();
    let (w, h) = rgba.dimensions();
    Ok((rgba.into_raw(), w, h))
}

pub fn load_image_from_url(url: &str) -> Result<(Vec<u8>, u32, u32), String> {
    let resp = ureq::get(url)
        .timeout(std::time::Duration::from_secs(10))
        .call()
        .map_err(|e| format!("URL request failed: {e}"))?;
    let mut bytes = Vec::new();
    resp.into_reader()
        .take(32 * 1024 * 1024)
        .read_to_end(&mut bytes)
        .map_err(|e| format!("Failed reading image bytes: {e}"))?;
    let img = image::load_from_memory(&bytes).map_err(|e| format!("Decode failed: {e}"))?;
    let rgba = img.to_rgba8();
    let (w, h) = rgba.dimensions();
    Ok((rgba.into_raw(), w, h))
}

pub fn resize_rgba_bilinear(src: &[u8], sw: u32, sh: u32, dw: u32, dh: u32) -> Vec<u8> {
    if sw == dw && sh == dh {
        return src.to_vec();
    }
    let Some(buf) = ImageBuffer::<Rgba<u8>, Vec<u8>>::from_raw(sw, sh, src.to_vec()) else {
        return src.to_vec();
    };
    image::imageops::resize(&buf, dw.max(1), dh.max(1), FilterType::Triangle).into_raw()
}

pub fn save_image_rgba(
    path: &Path,
    rgba: &[u8],
    w: u32,
    h: u32,
    upscale_2x: bool,
) -> Result<(), String> {
    let buf = ImageBuffer::<Rgba<u8>, Vec<u8>>::from_raw(w, h, rgba.to_vec())
        .ok_or_else(|| "Invalid RGBA buffer size".to_string())?;
    let final_buf = if upscale_2x {
        image::imageops::resize(&buf, w * 2, h * 2, FilterType::Nearest)
    } else {
        buf
    };

    let ext = path
        .extension()
        .and_then(|e| e.to_str())
        .map(|s| s.to_ascii_lowercase())
        .unwrap_or_else(|| "png".to_string());

    match ext.as_str() {
        "jpg" | "jpeg" => {
            let rgb = DynamicImage::ImageRgba8(final_buf).to_rgb8();
            let file = File::create(path).map_err(|e| format!("Create file failed: {e}"))?;
            let mut writer = BufWriter::new(file);
            let encoder = JpegEncoder::new_with_quality(&mut writer, 95);
            rgb.write_with_encoder(encoder)
                .map_err(|e| format!("JPEG encode failed: {e}"))
        }
        "bmp" => DynamicImage::ImageRgba8(final_buf)
            .save_with_format(path, ImageFormat::Bmp)
            .map_err(|e| format!("BMP save failed: {e}")),
        "tiff" | "tif" => DynamicImage::ImageRgba8(final_buf)
            .save_with_format(path, ImageFormat::Tiff)
            .map_err(|e| format!("TIFF save failed: {e}")),
        "webp" => DynamicImage::ImageRgba8(final_buf)
            .save_with_format(path, ImageFormat::WebP)
            .map_err(|e| format!("WebP save failed: {e}")),
        _ => DynamicImage::ImageRgba8(final_buf)
            .save_with_format(path, ImageFormat::Png)
            .map_err(|e| format!("PNG save failed: {e}")),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn image_roundtrip_5_formats_and_2x_nearest_upscale() {
        let dir = std::env::temp_dir().join("ntsc_rust_img_test");
        let _ = std::fs::create_dir_all(&dir);
        let rgba = vec![
            255, 0, 0, 255, 0, 255, 0, 255, 0, 0, 255, 255, 255, 255, 0, 255,
        ];
        for ext in ["png", "jpg", "bmp", "tiff", "webp"] {
            let p = dir.join(format!("out.{ext}"));
            save_image_rgba(&p, &rgba, 2, 2, true).unwrap();
            let (_, w, h) = load_image_rgba(&p).unwrap();
            assert_eq!((w, h), (4, 4));
        }
        let _ = std::fs::remove_dir_all(&dir);
    }
}
