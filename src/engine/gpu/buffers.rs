use crate::engine::params::NtscParams;
use crate::engine::NTSC_RATE;
use bytemuck::{Pod, Zeroable};
use std::f64::consts::PI;

pub const UNIFORM_STRIDE: usize = 256;
pub const MAX_MAIN_SLOTS: usize = 64;
pub const MAX_FFT_SLOTS: usize = 256;

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
pub struct FftUniform {
    pub w: u32,
    pub fh: u32,
    pub w_fft: u32,
    pub h_fft: u32,
    pub n_fft: u32,
    pub batch_count: u32,
    pub stage: u32,
    pub channel: u32,
    pub dir: f32,
    pub inv_scale: f32,
    pub ccol: u32,
    pub crow: u32,
    pub band_lo: u32,
    pub band_hi: u32,
    pub start_col: u32,
    pub stop_col: u32,
    pub noise_val: f32,
    pub seed_base: u32,
    pub src_in_b: u32,
    pub use_2d: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
pub struct GpuParamsUniform {
    pub orig_w: u32,
    pub padded_w: u32,
    pub height: u32,
    pub field_height: u32,
    pub field: u32,
    pub fieldno: u32,
    pub frame_index: u32,
    pub seed: u32,

    pub black_line_cut: u32,
    pub interlaced: u32,
    pub color_bleed_horiz: i32,
    pub color_bleed_vert: i32,

    pub scanline_phase_shift: i32,
    pub scanline_phase_offset: i32,
    pub subcarrier_amp: i32,
    pub subcarrier_amp_back: i32,

    pub composite_preemphasis: f32,
    pub preemphasis_alpha: f32,
    pub video_noise: i32,
    pub head_switching_speed: i32,

    pub output_ntsc: u32,
    pub vhs_edge_wave: i32,
    pub vhs_luma_alpha: f32,
    pub vhs_chroma_alpha: f32,

    pub vhs_chroma_delay: u32,
    pub vhs_sharpen_alpha: f32,
    pub vhs_out_sharpen: f32,
    pub vhs_chroma_vert_blend: u32,

    pub video_chroma_noise: i32,
    pub video_chroma_phase_noise: i32,
    pub video_chroma_loss: i32,
    pub compare_enabled: u32,

    pub compare_split: f32,
    pub iir_alpha: f32,
    pub iir_reset: f32,
    pub iir_delay: u32,

    pub src_frame_offset_u32: u32,
    pub lanczos_src_w: u32,
    pub lanczos_src_h: u32,
    pub lanczos_dst_w: u32,

    pub lanczos_dst_h: u32,
    pub channel_select: u32,
    pub pad0: u32,
    pub pad1: u32,
}

fn lp_alpha_f32(hz: f64) -> f32 {
    if hz <= 0.0 {
        return 1.0;
    }
    let dt = 1.0 / NTSC_RATE;
    let tau = 1.0 / (hz * 2.0 * PI);
    (dt / (tau + dt)) as f32
}

impl GpuParamsUniform {
    pub fn from_job(
        orig_w: u32,
        padded_w: u32,
        height: u32,
        field: u32,
        fieldno: u32,
        frame_index: u32,
        p: &NtscParams,
        compare_split: Option<f32>,
    ) -> Self {
        let field_height = (height.saturating_sub(field) + 1) / 2;
        let speed = p._output_vhs_tape_speed;
        Self {
            orig_w,
            padded_w,
            height,
            field_height,
            field,
            fieldno,
            frame_index,
            seed: p.seed,
            black_line_cut: u32::from(p._black_line_cut),
            interlaced: u32::from(p.interlaced),
            color_bleed_horiz: p._color_bleed_horiz,
            color_bleed_vert: p._color_bleed_vert,
            scanline_phase_shift: p._video_scanline_phase_shift,
            scanline_phase_offset: p._video_scanline_phase_shift_offset,
            subcarrier_amp: p._subcarrier_amplitude,
            subcarrier_amp_back: p._subcarrier_amplitude_back,
            composite_preemphasis: p._composite_preemphasis,
            preemphasis_alpha: lp_alpha_f32(p._composite_preemphasis_cut as f64),
            video_noise: p._video_noise,
            head_switching_speed: p._head_switching_speed,
            output_ntsc: u32::from(p._output_ntsc),
            vhs_edge_wave: p._vhs_edge_wave,
            vhs_luma_alpha: lp_alpha_f32(speed.luma_cut()),
            vhs_chroma_alpha: lp_alpha_f32(speed.chroma_cut()),
            vhs_chroma_delay: speed.chroma_delay() as u32,
            vhs_sharpen_alpha: lp_alpha_f32(speed.luma_cut() * 4.0),
            vhs_out_sharpen: p._vhs_out_sharpen,
            vhs_chroma_vert_blend: u32::from(p._vhs_chroma_vert_blend && p._output_ntsc),
            video_chroma_noise: p._video_chroma_noise,
            video_chroma_phase_noise: p._video_chroma_phase_noise,
            video_chroma_loss: p._video_chroma_loss,
            compare_enabled: u32::from(compare_split.is_some()),
            compare_split: compare_split.unwrap_or(0.5).clamp(0.0, 1.0),
            iir_alpha: 0.0,
            iir_reset: 0.0,
            iir_delay: 0,
            src_frame_offset_u32: 0,
            lanczos_src_w: padded_w,
            lanczos_src_h: field_height,
            lanczos_dst_w: (padded_w / 2).max(1),
            lanczos_dst_h: (field_height / 2).max(1),
            channel_select: 0,
            pad0: 0,
            pad1: 0,
        }
    }
}

pub struct VramPool {
    pub orig_w: u32,
    pub padded_w: u32,
    pub height: u32,
    pub w_fft: u32,
    pub h_fft: u32,
    pub src_rgba: wgpu::Buffer,
    pub plane_y: wgpu::Buffer,
    pub plane_i: wgpu::Buffer,
    pub plane_q: wgpu::Buffer,
    pub tmp_a: wgpu::Buffer,
    pub tmp_b: wgpu::Buffer,
    pub dst_rgba: wgpu::Buffer,
    pub fft_a: wgpu::Buffer,
    pub fft_b: wgpu::Buffer,
    pub fft_mask: wgpu::Buffer,
    pub uniform_buf: wgpu::Buffer,
    pub fft_uniform_buf: wgpu::Buffer,
    pub out_texture: wgpu::Texture,
    pub out_storage_view: wgpu::TextureView,
    pub out_srgb_view: wgpu::TextureView,
    pub staging: [wgpu::Buffer; 2],
    pub staging_slot: usize,
}

impl VramPool {
    pub fn new(device: &wgpu::Device, orig_w: u32, padded_w: u32, height: u32) -> Self {
        let orig_pixels = (orig_w * height).max(1) as u64;
        let pad_pixels = (padded_w * height).max(1) as u64;
        let fh = ((height + 1) / 2).max(1);
        let field_pixels = (padded_w * fh).max(1) as u64;
        let w_fft = padded_w.max(2).next_power_of_two();
        let h_fft = fh.max(2).next_power_of_two();
        let fft_elems = (w_fft as u64) * (h_fft as u64);

        let make_buf = |label: &str, size: u64, usage: wgpu::BufferUsages| {
            device.create_buffer(&wgpu::BufferDescriptor {
                label: Some(label),
                size: size.max(16),
                usage,
                mapped_at_creation: false,
            })
        };

        let rw = wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC | wgpu::BufferUsages::COPY_DST;
        let src_rgba = make_buf(
            "src_rgba",
            (pad_pixels * 2 + orig_pixels) * 4,
            wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
        );
        let plane_y = make_buf("plane_y", field_pixels * 4, rw);
        let plane_i = make_buf("plane_i", field_pixels * 4, rw);
        let plane_q = make_buf("plane_q", field_pixels * 4, rw);
        let tmp_a = make_buf("tmp_a", field_pixels * 4, rw);
        let tmp_b = make_buf("tmp_b", field_pixels * 4, rw);
        let dst_rgba = make_buf("dst_rgba", orig_pixels * 4, rw);
        let fft_a = make_buf("fft_a", fft_elems * 8, rw);
        let fft_b = make_buf("fft_b", fft_elems * 8, rw);
        let fft_mask = make_buf(
            "fft_mask",
            (w_fft as u64) * 4,
            wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
        );
        let uniform_buf = make_buf(
            "params_uniform",
            (MAX_MAIN_SLOTS * UNIFORM_STRIDE) as u64,
            wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        );
        let fft_uniform_buf = make_buf(
            "fft_uniform",
            (MAX_FFT_SLOTS * UNIFORM_STRIDE) as u64,
            wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        );

        let out_texture = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("out_texture"),
            size: wgpu::Extent3d {
                width: orig_w.max(1),
                height: height.max(1),
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba8Unorm,
            usage: wgpu::TextureUsages::TEXTURE_BINDING
                | wgpu::TextureUsages::STORAGE_BINDING
                | wgpu::TextureUsages::COPY_SRC,
            view_formats: &[wgpu::TextureFormat::Rgba8UnormSrgb],
        });
        let out_storage_view = out_texture.create_view(&wgpu::TextureViewDescriptor {
            format: Some(wgpu::TextureFormat::Rgba8Unorm),
            usage: Some(wgpu::TextureUsages::STORAGE_BINDING),
            ..Default::default()
        });
        let out_srgb_view = out_texture.create_view(&wgpu::TextureViewDescriptor {
            format: Some(wgpu::TextureFormat::Rgba8UnormSrgb),
            usage: Some(wgpu::TextureUsages::TEXTURE_BINDING),
            ..Default::default()
        });

        let staging_usage = wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST;
        let staging = [
            make_buf("staging_0", orig_pixels * 4, staging_usage),
            make_buf("staging_1", orig_pixels * 4, staging_usage),
        ];

        Self {
            orig_w,
            padded_w,
            height,
            w_fft,
            h_fft,
            src_rgba,
            plane_y,
            plane_i,
            plane_q,
            tmp_a,
            tmp_b,
            dst_rgba,
            fft_a,
            fft_b,
            fft_mask,
            uniform_buf,
            fft_uniform_buf,
            out_texture,
            out_storage_view,
            out_srgb_view,
            staging,
            staging_slot: 0,
        }
    }
}
