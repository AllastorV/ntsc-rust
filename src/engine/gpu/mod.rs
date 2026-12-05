pub mod buffers;

use crate::engine::cpu::{expand_to_4width_rgba, CpuProcessor};
use crate::engine::params::NtscParams;
use crate::engine::ring_pattern::{build_ringing1_row_bounds, build_ringing2_mask, load_ring_pattern};
use crate::engine::{FrameJob, NTSC_RATE};
use buffers::{
    FftUniform, GpuParamsUniform, VramPool, MAX_FFT_SLOTS, MAX_MAIN_SLOTS, UNIFORM_STRIDE,
};
use std::f64::consts::PI;
use std::num::NonZeroU64;
use std::sync::Arc;

const SHADER_COLOR_AND_BLEED: &str = include_str!("shaders/color_and_bleed.wgsl");
const SHADER_SCANLINE_IIR: &str = include_str!("shaders/scanline_iir.wgsl");
const SHADER_SUBCARRIER: &str = include_str!("shaders/subcarrier.wgsl");
const SHADER_CHROMA_LANCZOS: &str = include_str!("shaders/chroma_lanczos.wgsl");
const SHADER_FFT_RINGING: &str = include_str!("shaders/fft_ringing.wgsl");
const SHADER_BLIT: &str = r#"
struct BlitParams {
    width: u32,
    height: u32,
    pad0: u32,
    pad1: u32,
}
@group(0) @binding(0) var<storage, read> src_rgba: array<u32>;
@group(0) @binding(1) var out_tex: texture_storage_2d<rgba8unorm, write>;
@group(0) @binding(2) var<uniform> bp: BlitParams;

@compute @workgroup_size(16, 16, 1)
fn blit_to_texture(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= bp.width || gid.y >= bp.height) {
        return;
    }
    let px = src_rgba[gid.y * bp.width + gid.x];
    let r = f32(px & 0xFFu) / 255.0;
    let g = f32((px >> 8u) & 0xFFu) / 255.0;
    let b = f32((px >> 16u) & 0xFFu) / 255.0;
    let a = f32((px >> 24u) & 0xFFu) / 255.0;
    textureStore(out_tex, vec2<i32>(i32(gid.x), i32(gid.y)), vec4<f32>(r, g, b, a));
}
"#;

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct BlitParams {
    width: u32,
    height: u32,
    pad0: u32,
    pad1: u32,
}

fn lp_alpha(hz: f64) -> f32 {
    if hz <= 0.0 {
        return 1.0;
    }
    let dt = 1.0 / NTSC_RATE;
    let tau = 1.0 / (hz * 2.0 * PI);
    (dt / (tau + dt)) as f32
}

struct MainBatch<'a> {
    pipes: Vec<(&'a wgpu::ComputePipeline, u32, u32)>,
    uniform_bytes: Vec<u8>,
}

impl<'a> MainBatch<'a> {
    fn new() -> Self {
        Self {
            pipes: Vec::with_capacity(MAX_MAIN_SLOTS),
            uniform_bytes: Vec::with_capacity(MAX_MAIN_SLOTS * UNIFORM_STRIDE),
        }
    }

    fn push(&mut self, pipe: &'a wgpu::ComputePipeline, u: &GpuParamsUniform, gx: u32, gy: u32) {
        let idx = self.pipes.len();
        assert!(idx < MAX_MAIN_SLOTS);
        let mut slot = [0u8; UNIFORM_STRIDE];
        let raw = bytemuck::bytes_of(u);
        slot[..raw.len()].copy_from_slice(raw);
        self.uniform_bytes.extend_from_slice(&slot);
        self.pipes.push((pipe, gx.max(1), gy.max(1)));
    }

    fn flush(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        pool: &VramPool,
        bg0: &wgpu::BindGroup,
        bg1: &wgpu::BindGroup,
    ) {
        if self.pipes.is_empty() {
            return;
        }
        queue.write_buffer(&pool.uniform_buf, 0, &self.uniform_bytes);
        let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
        {
            let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor::default());
            pass.set_bind_group(0, bg0, &[]);
            for (i, (pipe, gx, gy)) in self.pipes.iter().enumerate() {
                let offset = (i * UNIFORM_STRIDE) as u32;
                pass.set_pipeline(pipe);
                pass.set_bind_group(1, bg1, &[offset]);
                pass.dispatch_workgroups(*gx, *gy, 1);
            }
        }
        queue.submit(Some(enc.finish()));
        self.pipes.clear();
        self.uniform_bytes.clear();
    }
}

struct FftBatch<'a> {
    pipes: Vec<(&'a wgpu::ComputePipeline, u32, u32)>,
    uniform_bytes: Vec<u8>,
}

impl<'a> FftBatch<'a> {
    fn new() -> Self {
        Self {
            pipes: Vec::with_capacity(MAX_FFT_SLOTS),
            uniform_bytes: Vec::with_capacity(MAX_FFT_SLOTS * UNIFORM_STRIDE),
        }
    }

    fn push(&mut self, pipe: &'a wgpu::ComputePipeline, u: &FftUniform, gx: u32, gy: u32) {
        let idx = self.pipes.len();
        assert!(idx < MAX_FFT_SLOTS);
        let mut slot = [0u8; UNIFORM_STRIDE];
        let raw = bytemuck::bytes_of(u);
        slot[..raw.len()].copy_from_slice(raw);
        self.uniform_bytes.extend_from_slice(&slot);
        self.pipes.push((pipe, gx.max(1), gy.max(1)));
    }

    fn flush(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        pool: &VramPool,
        bg_fft0: &wgpu::BindGroup,
        bg_fft1: &wgpu::BindGroup,
    ) {
        if self.pipes.is_empty() {
            return;
        }
        queue.write_buffer(&pool.fft_uniform_buf, 0, &self.uniform_bytes);
        let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
        {
            let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor::default());
            pass.set_bind_group(0, bg_fft0, &[]);
            for (i, (pipe, gx, gy)) in self.pipes.iter().enumerate() {
                let offset = (i * UNIFORM_STRIDE) as u32;
                pass.set_pipeline(pipe);
                pass.set_bind_group(1, bg_fft1, &[offset]);
                pass.dispatch_workgroups(*gx, *gy, 1);
            }
        }
        queue.submit(Some(enc.finish()));
        self.pipes.clear();
        self.uniform_bytes.clear();
    }
}

pub struct GpuProcessor {
    device: Arc<wgpu::Device>,
    queue: Arc<wgpu::Queue>,
    adapter_name: String,
    cpu_fallback: CpuProcessor,
    ring_pattern: Vec<f32>,
    pool: Option<VramPool>,
    bg0: Option<wgpu::BindGroup>,
    bg1: Option<wgpu::BindGroup>,
    bg_fft0: Option<wgpu::BindGroup>,
    bg_fft1: Option<wgpu::BindGroup>,
    blit_bg: Option<wgpu::BindGroup>,
    blit_uniform: wgpu::Buffer,
    bgl0: wgpu::BindGroupLayout,
    bgl1: wgpu::BindGroupLayout,
    bgl_fft0: wgpu::BindGroupLayout,
    bgl_fft1: wgpu::BindGroupLayout,
    blit_bgl: wgpu::BindGroupLayout,

    p_rgba_to_yiq: wgpu::ComputePipeline,
    p_copy_iq: wgpu::ComputePipeline,
    p_color_bleed: wgpu::ComputePipeline,
    p_yiq_to_rgba: wgpu::ComputePipeline,
    p_finalize: wgpu::ComputePipeline,

    p_iir_3stage: wgpu::ComputePipeline,
    p_preemphasis: wgpu::ComputePipeline,
    p_video_noise: wgpu::ComputePipeline,
    p_chroma_noise: wgpu::ComputePipeline,
    p_phase_noise_rows: wgpu::ComputePipeline,
    p_phase_noise_apply: wgpu::ComputePipeline,
    p_head_switching: wgpu::ComputePipeline,
    p_edge_wave_rows: wgpu::ComputePipeline,
    p_edge_wave_copy_ch: wgpu::ComputePipeline,
    p_edge_wave_apply_ch: wgpu::ComputePipeline,
    p_vhs_luma_lp: wgpu::ComputePipeline,
    p_vhs_sharpen: wgpu::ComputePipeline,
    p_vhs_vert_blend: wgpu::ComputePipeline,
    p_chroma_loss: wgpu::ComputePipeline,

    p_chroma_into_luma: wgpu::ComputePipeline,
    p_copy_y_tmp: wgpu::ComputePipeline,
    p_chroma_from_luma_demod: wgpu::ComputePipeline,
    p_chroma_from_luma_decode: wgpu::ComputePipeline,

    p_lanczos_down_h: wgpu::ComputePipeline,
    p_lanczos_down_v: wgpu::ComputePipeline,
    p_lanczos_up_v: wgpu::ComputePipeline,
    p_lanczos_up_h: wgpu::ComputePipeline,

    p_fft_load: wgpu::ComputePipeline,
    p_fft_stockham: wgpu::ComputePipeline,
    p_fft_mask_1d: wgpu::ComputePipeline,
    p_fft_transpose_to_cols: wgpu::ComputePipeline,
    p_fft_mask_2d: wgpu::ComputePipeline,
    p_fft_transpose_to_rows: wgpu::ComputePipeline,
    p_fft_store: wgpu::ComputePipeline,

    p_blit: wgpu::ComputePipeline,
}

impl GpuProcessor {
    pub fn supports_limits(limits: &wgpu::Limits) -> bool {
        limits.max_storage_buffers_per_shader_stage >= 7
            && limits.max_compute_invocations_per_workgroup >= 256
            && limits.max_compute_workgroup_size_x >= 64
            && limits.max_compute_workgroup_size_y >= 1
            && limits.max_compute_workgroups_per_dimension >= 4096
    }

    pub fn try_standalone() -> Option<Self> {
        let instance = wgpu::Instance::default();
        let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
            power_preference: wgpu::PowerPreference::HighPerformance,
            compatible_surface: None,
            force_fallback_adapter: false,
        }))?;
        let limits = adapter.limits();
        if !Self::supports_limits(&limits) {
            return None;
        }
        let name = adapter.get_info().name;
        let (device, queue) = pollster::block_on(adapter.request_device(
            &wgpu::DeviceDescriptor {
                label: Some("ntsc_gpu_device"),
                required_features: wgpu::Features::empty(),
                required_limits: limits,
                memory_hints: wgpu::MemoryHints::Performance,
            },
            None,
        ))
        .ok()?;
        Self::try_with_adapter_name(Arc::new(device), Arc::new(queue), name)
    }

    pub fn try_with_adapter_name(
        device: Arc<wgpu::Device>,
        queue: Arc<wgpu::Queue>,
        adapter_name: String,
    ) -> Option<Self> {
        if !Self::supports_limits(&device.limits()) {
            return None;
        }
        Some(Self::with_adapter_name(device, queue, adapter_name))
    }

    pub fn new(device: Arc<wgpu::Device>, queue: Arc<wgpu::Queue>) -> Self {
        Self::with_adapter_name(device, queue, "GPU".to_string())
    }

    pub fn with_adapter_name(
        device: Arc<wgpu::Device>,
        queue: Arc<wgpu::Queue>,
        adapter_name: String,
    ) -> Self {
        let mk_storage = |binding: u32, read_only: bool| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: wgpu::ShaderStages::COMPUTE,
            ty: wgpu::BindingType::Buffer {
                ty: wgpu::BufferBindingType::Storage { read_only },
                has_dynamic_offset: false,
                min_binding_size: None,
            },
            count: None,
        };
        let bgl0 = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("ntsc_bgl0"),
            entries: &[
                mk_storage(0, true),
                mk_storage(1, false),
                mk_storage(2, false),
                mk_storage(3, false),
                mk_storage(4, false),
                mk_storage(5, false),
                mk_storage(6, false),
            ],
        });
        let bgl1 = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("ntsc_bgl1"),
            entries: &[wgpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: wgpu::ShaderStages::COMPUTE,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Uniform,
                    has_dynamic_offset: true,
                    min_binding_size: NonZeroU64::new(std::mem::size_of::<GpuParamsUniform>() as u64),
                },
                count: None,
            }],
        });
        let bgl_fft0 = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("ntsc_bgl_fft0"),
            entries: &[
                mk_storage(0, false),
                mk_storage(1, false),
                mk_storage(2, false),
                mk_storage(3, false),
                mk_storage(4, false),
                mk_storage(5, true),
            ],
        });
        let bgl_fft1 = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("ntsc_bgl_fft1"),
            entries: &[wgpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: wgpu::ShaderStages::COMPUTE,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Uniform,
                    has_dynamic_offset: true,
                    min_binding_size: NonZeroU64::new(std::mem::size_of::<FftUniform>() as u64),
                },
                count: None,
            }],
        });
        let blit_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("ntsc_blit_bgl"),
            entries: &[
                mk_storage(0, true),
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::StorageTexture {
                        access: wgpu::StorageTextureAccess::WriteOnly,
                        format: wgpu::TextureFormat::Rgba8Unorm,
                        view_dimension: wgpu::TextureViewDimension::D2,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
            ],
        });

        let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("ntsc_compute_layout"),
            bind_group_layouts: &[&bgl0, &bgl1],
            push_constant_ranges: &[],
        });
        let fft_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("ntsc_fft_layout"),
            bind_group_layouts: &[&bgl_fft0, &bgl_fft1],
            push_constant_ranges: &[],
        });
        let blit_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("ntsc_blit_layout"),
            bind_group_layouts: &[&blit_bgl],
            push_constant_ranges: &[],
        });

        let m_color = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("color_and_bleed"),
            source: wgpu::ShaderSource::Wgsl(SHADER_COLOR_AND_BLEED.into()),
        });
        let m_iir = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("scanline_iir"),
            source: wgpu::ShaderSource::Wgsl(SHADER_SCANLINE_IIR.into()),
        });
        let m_sub = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("subcarrier"),
            source: wgpu::ShaderSource::Wgsl(SHADER_SUBCARRIER.into()),
        });
        let m_lan = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("chroma_lanczos"),
            source: wgpu::ShaderSource::Wgsl(SHADER_CHROMA_LANCZOS.into()),
        });
        let m_fft = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("fft_ringing"),
            source: wgpu::ShaderSource::Wgsl(SHADER_FFT_RINGING.into()),
        });
        let m_blit = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("blit"),
            source: wgpu::ShaderSource::Wgsl(SHADER_BLIT.into()),
        });

        let mk_pipe = |module: &wgpu::ShaderModule, entry: &str| {
            device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some(entry),
                layout: Some(&layout),
                module,
                entry_point: Some(entry),
                compilation_options: Default::default(),
                cache: None,
            })
        };
        let mk_fft_pipe = |entry: &str| {
            device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some(entry),
                layout: Some(&fft_layout),
                module: &m_fft,
                entry_point: Some(entry),
                compilation_options: Default::default(),
                cache: None,
            })
        };

        let p_blit = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("blit_to_texture"),
            layout: Some(&blit_layout),
            module: &m_blit,
            entry_point: Some("blit_to_texture"),
            compilation_options: Default::default(),
            cache: None,
        });
        let blit_uniform = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("blit_uniform"),
            size: std::mem::size_of::<BlitParams>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        Self {
            p_rgba_to_yiq: mk_pipe(&m_color, "rgba_to_yiq_field"),
            p_copy_iq: mk_pipe(&m_color, "copy_iq_to_tmp"),
            p_color_bleed: mk_pipe(&m_color, "apply_color_bleed"),
            p_yiq_to_rgba: mk_pipe(&m_color, "yiq_to_rgba_field"),
            p_finalize: mk_pipe(&m_color, "finalize_progressive_and_compare"),

            p_iir_3stage: mk_pipe(&m_iir, "iir_3stage_shifted"),
            p_preemphasis: mk_pipe(&m_iir, "preemphasis_1stage"),
            p_video_noise: mk_pipe(&m_iir, "video_noise_y"),
            p_chroma_noise: mk_pipe(&m_iir, "video_chroma_noise_iq"),
            p_phase_noise_rows: mk_pipe(&m_iir, "video_chroma_phase_noise"),
            p_phase_noise_apply: mk_pipe(&m_iir, "video_chroma_phase_noise_apply"),
            p_head_switching: mk_pipe(&m_iir, "vhs_head_switching_y"),
            p_edge_wave_rows: mk_pipe(&m_iir, "vhs_edge_wave_pass"),
            p_edge_wave_copy_ch: mk_pipe(&m_iir, "vhs_edge_wave_copy_ch"),
            p_edge_wave_apply_ch: mk_pipe(&m_iir, "vhs_edge_wave_apply_ch"),
            p_vhs_luma_lp: mk_pipe(&m_iir, "vhs_luma_lp_sharpen"),
            p_vhs_sharpen: mk_pipe(&m_iir, "vhs_sharpen_y"),
            p_vhs_vert_blend: mk_pipe(&m_iir, "vhs_chroma_vert_blend"),
            p_chroma_loss: mk_pipe(&m_iir, "vhs_chroma_loss"),

            p_chroma_into_luma: mk_pipe(&m_sub, "chroma_into_luma"),
            p_copy_y_tmp: mk_pipe(&m_sub, "copy_y_to_tmp"),
            p_chroma_from_luma_demod: mk_pipe(&m_sub, "chroma_from_luma_demod"),
            p_chroma_from_luma_decode: mk_pipe(&m_sub, "chroma_from_luma_decode_iq"),

            p_lanczos_down_h: mk_pipe(&m_lan, "lanczos_down_h"),
            p_lanczos_down_v: mk_pipe(&m_lan, "lanczos_down_v"),
            p_lanczos_up_v: mk_pipe(&m_lan, "lanczos_up_v"),
            p_lanczos_up_h: mk_pipe(&m_lan, "lanczos_up_h"),

            p_fft_load: mk_fft_pipe("load_plane_to_fft"),
            p_fft_stockham: mk_fft_pipe("stockham_step"),
            p_fft_mask_1d: mk_fft_pipe("apply_1d_mask"),
            p_fft_transpose_to_cols: mk_fft_pipe("transpose_to_cols"),
            p_fft_mask_2d: mk_fft_pipe("apply_2d_noise_mask"),
            p_fft_transpose_to_rows: mk_fft_pipe("transpose_to_rows"),
            p_fft_store: mk_fft_pipe("store_fft_to_plane"),

            p_blit,
            device,
            queue,
            adapter_name,
            cpu_fallback: CpuProcessor::new(),
            ring_pattern: load_ring_pattern(),
            pool: None,
            bg0: None,
            bg1: None,
            bg_fft0: None,
            bg_fft1: None,
            blit_bg: None,
            blit_uniform,
            bgl0,
            bgl1,
            bgl_fft0,
            bgl_fft1,
            blit_bgl,
        }
    }

    pub fn adapter_name(&self) -> &str {
        &self.adapter_name
    }

    pub fn ensure_output_texture(&mut self, width: u32, height: u32) -> &wgpu::TextureView {
        let padded_w = if width % 4 == 0 { width } else { width + (4 - (width % 4)) };
        self.ensure_pool(width, padded_w, height);
        &self.pool.as_ref().unwrap().out_srgb_view
    }

    fn ensure_pool(&mut self, orig_w: u32, padded_w: u32, height: u32) {
        let need_alloc = match &self.pool {
            Some(p) => p.orig_w != orig_w || p.padded_w != padded_w || p.height != height,
            None => true,
        };
        if !need_alloc {
            return;
        }
        let pool = VramPool::new(&self.device, orig_w, padded_w, height);
        let bg0 = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("ntsc_bg0"),
            layout: &self.bgl0,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: pool.src_rgba.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: pool.plane_y.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 2, resource: pool.plane_i.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 3, resource: pool.plane_q.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 4, resource: pool.tmp_a.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 5, resource: pool.tmp_b.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 6, resource: pool.dst_rgba.as_entire_binding() },
            ],
        });
        let bg1 = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("ntsc_bg1"),
            layout: &self.bgl1,
            entries: &[wgpu::BindGroupEntry {
                binding: 0,
                resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                    buffer: &pool.uniform_buf,
                    offset: 0,
                    size: NonZeroU64::new(std::mem::size_of::<GpuParamsUniform>() as u64),
                }),
            }],
        });
        let bg_fft0 = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("ntsc_bg_fft0"),
            layout: &self.bgl_fft0,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: pool.plane_y.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: pool.plane_i.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 2, resource: pool.plane_q.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 3, resource: pool.fft_a.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 4, resource: pool.fft_b.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 5, resource: pool.fft_mask.as_entire_binding() },
            ],
        });
        let bg_fft1 = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("ntsc_bg_fft1"),
            layout: &self.bgl_fft1,
            entries: &[wgpu::BindGroupEntry {
                binding: 0,
                resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                    buffer: &pool.fft_uniform_buf,
                    offset: 0,
                    size: NonZeroU64::new(std::mem::size_of::<FftUniform>() as u64),
                }),
            }],
        });
        let blit_bg = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("ntsc_blit_bg"),
            layout: &self.blit_bgl,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: pool.dst_rgba.as_entire_binding() },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::TextureView(&pool.out_storage_view),
                },
                wgpu::BindGroupEntry { binding: 2, resource: self.blit_uniform.as_entire_binding() },
            ],
        });
        self.queue.write_buffer(
            &self.blit_uniform,
            0,
            bytemuck::bytes_of(&BlitParams {
                width: orig_w.max(1),
                height: height.max(1),
                pad0: 0,
                pad1: 0,
            }),
        );
        self.pool = Some(pool);
        self.bg0 = Some(bg0);
        self.bg1 = Some(bg1);
        self.bg_fft0 = Some(bg_fft0);
        self.bg_fft1 = Some(bg_fft1);
        self.blit_bg = Some(blit_bg);
    }

    fn run_ringing(
        &self,
        padded_w: u32,
        fh: u32,
        field: u32,
        frame_index: u32,
        p: &NtscParams,
    ) {
        let pool = self.pool.as_ref().unwrap();
        let w_fft = pool.w_fft;
        let h_fft = pool.h_fft;
        let use_2d = !p._enable_ringing2 && p._freq_noise_size > 0.0;

        if !use_2d {
            let mask = if p._enable_ringing2 {
                build_ringing2_mask(
                    &self.ring_pattern,
                    w_fft as usize,
                    p._ringing_shift,
                    p._ringing_power,
                )
            } else {
                let half_band = build_ringing1_row_bounds(w_fft as usize, p._ringing);
                let ccol = (w_fft as usize) / 2;
                let mut m = vec![0.0f32; w_fft as usize];
                let lo = ccol.saturating_sub(half_band);
                let hi = (ccol + half_band).min(w_fft as usize);
                for v in &mut m[lo..hi] {
                    *v = 1.0;
                }
                m
            };
            self.queue.write_buffer(&pool.fft_mask, 0, bytemuck::cast_slice(&mask));
        }

        let stages_x = w_fft.trailing_zeros();
        let stages_y = h_fft.trailing_zeros();
        let crow = h_fft / 2;
        let ccol = w_fft / 2;
        let mask_h = ((1.0 + p._ringing.clamp(0.0, 1.0) * (crow as f32)) as u32).min(crow);
        let band_lo = ccol.saturating_sub(mask_h);
        let band_hi = (ccol + mask_h).min(w_fft);
        let noise_sz = p._freq_noise_size.clamp(0.0, 2.0);
        let noise_val = p._freq_noise_amplitude as f32;
        let start_col = ((ccol as f32) - (1.0 - noise_sz) * (ccol as f32)).max(0.0) as u32;
        let stop_col = ((ccol as f32) + (1.0 - noise_sz) * (ccol as f32)).min(w_fft as f32) as u32;
        let inv_scale = if use_2d {
            1.0 / ((w_fft * h_fft) as f32)
        } else {
            1.0 / (w_fft as f32)
        };

        let mut batch = FftBatch::new();
        for ch_idx in 0..3u32 {
            let seed_base = p.seed ^ (frame_index.wrapping_mul(31) ^ (field * 17) ^ (ch_idx * 97));
            let mut u = FftUniform {
                w: padded_w,
                fh,
                w_fft,
                h_fft,
                n_fft: w_fft,
                batch_count: if use_2d { h_fft } else { fh },
                stage: 0,
                channel: ch_idx,
                dir: 1.0,
                inv_scale,
                ccol,
                crow,
                band_lo,
                band_hi,
                start_col,
                stop_col,
                noise_val,
                seed_base,
                src_in_b: 0,
                use_2d: u32::from(use_2d),
            };

            let load_h = if use_2d { h_fft } else { fh };
            batch.push(&self.p_fft_load, &u, (w_fft + 15) / 16, (load_h + 15) / 16);
            let mut in_b = 0u32;

            let gx_x = ((w_fft / 2) + 63) / 64;
            let gy_x = u.batch_count;
            for st in 0..stages_x {
                u.stage = st;
                u.dir = 1.0;
                u.src_in_b = in_b;
                batch.push(&self.p_fft_stockham, &u, gx_x, gy_x);
                in_b ^= 1;
            }

            if !use_2d {
                u.src_in_b = in_b;
                batch.push(&self.p_fft_mask_1d, &u, (w_fft + 15) / 16, (fh + 15) / 16);
            } else {
                u.src_in_b = in_b;
                batch.push(
                    &self.p_fft_transpose_to_cols,
                    &u,
                    (w_fft + 15) / 16,
                    (h_fft + 15) / 16,
                );
                in_b ^= 1;

                u.n_fft = h_fft;
                u.batch_count = w_fft;
                let gx_y = ((h_fft / 2) + 63) / 64;
                let gy_y = w_fft;
                for st in 0..stages_y {
                    u.stage = st;
                    u.dir = 1.0;
                    u.src_in_b = in_b;
                    batch.push(&self.p_fft_stockham, &u, gx_y, gy_y);
                    in_b ^= 1;
                }

                u.src_in_b = in_b;
                batch.push(&self.p_fft_mask_2d, &u, (h_fft + 15) / 16, (w_fft + 15) / 16);

                for st in 0..stages_y {
                    u.stage = st;
                    u.dir = -1.0;
                    u.src_in_b = in_b;
                    batch.push(&self.p_fft_stockham, &u, gx_y, gy_y);
                    in_b ^= 1;
                }

                u.src_in_b = in_b;
                batch.push(
                    &self.p_fft_transpose_to_rows,
                    &u,
                    (w_fft + 15) / 16,
                    (h_fft + 15) / 16,
                );
                in_b ^= 1;

                u.n_fft = w_fft;
                u.batch_count = h_fft;
            }

            for st in 0..stages_x {
                u.stage = st;
                u.dir = -1.0;
                u.src_in_b = in_b;
                batch.push(&self.p_fft_stockham, &u, gx_x, gy_x);
                in_b ^= 1;
            }

            u.src_in_b = in_b;
            batch.push(&self.p_fft_store, &u, (padded_w + 15) / 16, (fh + 15) / 16);
        }

        batch.flush(
            &self.device,
            &self.queue,
            pool,
            self.bg_fft0.as_ref().unwrap(),
            self.bg_fft1.as_ref().unwrap(),
        );
    }

    fn run_field(
        &self,
        padded_w: u32,
        height: u32,
        orig_w: u32,
        field: u32,
        fieldno: u32,
        frame_index: u32,
        p: &NtscParams,
        src_offset_u32: u32,
    ) {
        let mut u = GpuParamsUniform::from_job(orig_w, padded_w, height, field, fieldno, frame_index, p, None);
        u.src_frame_offset_u32 = src_offset_u32;
        let fh = u.field_height;
        if fh == 0 {
            return;
        }
        let gx16 = (padded_w + 15) / 16;
        let gy16 = (fh + 15) / 16;
        let row_gx = (fh + 63) / 64;
        let pool = self.pool.as_ref().unwrap();
        let bg0 = self.bg0.as_ref().unwrap();
        let bg1 = self.bg1.as_ref().unwrap();

        let mut batch = MainBatch::new();
        batch.push(&self.p_rgba_to_yiq, &u, gx16, gy16);

        if p._color_bleed_before && (p._color_bleed_horiz != 0 || p._color_bleed_vert != 0) {
            batch.push(&self.p_copy_iq, &u, gx16, gy16);
            batch.push(&self.p_color_bleed, &u, gx16, gy16);
        }

        if p._composite_in_chroma_lowpass {
            u.channel_select = 1;
            u.iir_alpha = lp_alpha(1_300_000.0);
            u.iir_reset = 0.0;
            u.iir_delay = 2;
            batch.push(&self.p_iir_3stage, &u, row_gx, 1);
            u.channel_select = 2;
            u.iir_alpha = lp_alpha(600_000.0);
            u.iir_delay = 4;
            batch.push(&self.p_iir_3stage, &u, row_gx, 1);
        }

        if (p._ringing - 1.0).abs() > 1e-6 {
            batch.flush(&self.device, &self.queue, pool, bg0, bg1);
            self.run_ringing(padded_w, fh, field, frame_index, p);
        }

        u.channel_select = 0;
        batch.push(&self.p_chroma_into_luma, &u, gx16, gy16);

        if p._composite_preemphasis != 0.0 && p._composite_preemphasis_cut > 0.0 {
            batch.push(&self.p_preemphasis, &u, row_gx, 1);
        }

        if p._video_noise != 0 {
            batch.push(&self.p_video_noise, &u, row_gx, 1);
        }

        if p._vhs_head_switching {
            batch.push(&self.p_head_switching, &u, 1, 1);
        }

        if !p._nocolor_subcarrier {
            u.channel_select = 0;
            batch.push(&self.p_copy_y_tmp, &u, gx16, gy16);
            batch.push(&self.p_chroma_from_luma_demod, &u, gx16, gy16);
            batch.push(&self.p_chroma_from_luma_decode, &u, gx16, gy16);
        }

        if p._video_chroma_noise != 0 {
            batch.push(&self.p_chroma_noise, &u, row_gx, 1);
        }

        if p._video_chroma_phase_noise != 0 {
            batch.push(&self.p_phase_noise_rows, &u, 1, 1);
            batch.push(&self.p_phase_noise_apply, &u, gx16, gy16);
        }

        if p._emulating_vhs {
            if p._vhs_edge_wave != 0 {
                batch.push(&self.p_edge_wave_rows, &u, 1, 1);
                for ch in 0..3u32 {
                    u.channel_select = ch;
                    batch.push(&self.p_edge_wave_copy_ch, &u, gx16, gy16);
                    batch.push(&self.p_edge_wave_apply_ch, &u, gx16, gy16);
                }
                u.channel_select = 0;
            }
            batch.push(&self.p_vhs_luma_lp, &u, row_gx, 1);
            let speed = p._output_vhs_tape_speed;
            u.iir_alpha = lp_alpha(speed.chroma_cut());
            u.iir_reset = 0.0;
            u.iir_delay = speed.chroma_delay() as u32;
            u.channel_select = 1;
            batch.push(&self.p_iir_3stage, &u, row_gx, 1);
            u.channel_select = 2;
            batch.push(&self.p_iir_3stage, &u, row_gx, 1);
            if p._vhs_chroma_vert_blend && p._output_ntsc && fh > 2 {
                batch.push(&self.p_copy_iq, &u, gx16, gy16);
                batch.push(&self.p_vhs_vert_blend, &u, gx16, gy16);
            }
            batch.push(&self.p_vhs_sharpen, &u, row_gx, 1);
            if !p._vhs_svideo_out {
                u.channel_select = 0;
                batch.push(&self.p_chroma_into_luma, &u, gx16, gy16);
                u.channel_select = 1;
                batch.push(&self.p_copy_y_tmp, &u, gx16, gy16);
                batch.push(&self.p_chroma_from_luma_demod, &u, gx16, gy16);
                batch.push(&self.p_chroma_from_luma_decode, &u, gx16, gy16);
            }
        }

        if p._video_chroma_loss != 0 {
            batch.push(&self.p_chroma_loss, &u, row_gx, 1);
        }

        if p._composite_out_chroma_lowpass {
            if p._composite_out_chroma_lowpass_lite {
                u.iir_alpha = lp_alpha(2_600_000.0);
                u.iir_reset = 0.0;
                u.iir_delay = 1;
                u.channel_select = 1;
                batch.push(&self.p_iir_3stage, &u, row_gx, 1);
                u.channel_select = 2;
                batch.push(&self.p_iir_3stage, &u, row_gx, 1);
            } else {
                u.iir_alpha = lp_alpha(1_300_000.0);
                u.iir_reset = 0.0;
                u.iir_delay = 2;
                u.channel_select = 1;
                batch.push(&self.p_iir_3stage, &u, row_gx, 1);
                u.iir_alpha = lp_alpha(600_000.0);
                u.iir_delay = 4;
                u.channel_select = 2;
                batch.push(&self.p_iir_3stage, &u, row_gx, 1);
            }
        }

        if !p._color_bleed_before && (p._color_bleed_horiz != 0 || p._color_bleed_vert != 0) {
            batch.push(&self.p_copy_iq, &u, gx16, gy16);
            batch.push(&self.p_color_bleed, &u, gx16, gy16);
        }

        let dw = (padded_w / 2).max(1);
        let dh = (fh / 2).max(1);
        u.lanczos_src_w = padded_w;
        u.lanczos_src_h = fh;
        u.lanczos_dst_w = dw;
        u.lanczos_dst_h = dh;
        batch.push(&self.p_lanczos_down_h, &u, (dw + 15) / 16, (fh + 15) / 16);
        batch.push(&self.p_lanczos_down_v, &u, (dw + 15) / 16, (dh + 15) / 16);
        batch.push(&self.p_lanczos_up_v, &u, (dw + 15) / 16, (fh + 15) / 16);
        batch.push(&self.p_lanczos_up_h, &u, gx16, gy16);

        batch.push(&self.p_yiq_to_rgba, &u, (orig_w + 15) / 16, gy16);
        batch.flush(&self.device, &self.queue, pool, bg0, bg1);
    }

    fn fits_device_limits(&self, padded_w: u32, height: u32) -> bool {
        let fh = ((height + 1) / 2).max(1);
        let w_fft = padded_w.max(2).next_power_of_two() as u64;
        let h_fft = fh.max(2).next_power_of_two() as u64;
        let fft_bytes = w_fft * h_fft * 8;
        let max_bind = self.device.limits().max_storage_buffer_binding_size as u64;
        fft_bytes <= max_bind
    }

    fn execute_frame(&mut self, job: &FrameJob<'_>) {
        let w = job.width;
        let h = job.height;
        if w == 0 || h == 0 {
            return;
        }
        let (pad1, padded_w) = expand_to_4width_rgba(job.frame1, w, h);
        self.ensure_pool(w, padded_w, h);
        if !self.fits_device_limits(padded_w, h) {
            let cpu_out = self.cpu_fallback.process_rgba(job);
            let pool = self.pool.as_ref().unwrap();
            self.queue.write_buffer(&pool.dst_rgba, 0, &cpu_out);
            return;
        }
        {
            let pool = self.pool.as_ref().unwrap();
            self.queue.write_buffer(&pool.src_rgba, 0, &pad1);
            let pad_bytes = (padded_w * h * 4) as u64;
            if job.params.interlaced {
                if let Some(f2) = job.frame2 {
                    let (pad2, _) = expand_to_4width_rgba(f2, w, h);
                    self.queue.write_buffer(&pool.src_rgba, pad_bytes, &pad2);
                } else {
                    self.queue.write_buffer(&pool.src_rgba, pad_bytes, &pad1);
                }
            }
            if job.compare_split.is_some() {
                self.queue.write_buffer(&pool.src_rgba, pad_bytes * 2, job.frame1);
            }
        }

        let f0_no = if job.params.interlaced { job.frame_index * 2 } else { 1 };
        self.run_field(padded_w, h, w, 0, f0_no, job.frame_index, job.params, 0);

        if job.params.interlaced {
            self.run_field(padded_w, h, w, 1, job.frame_index * 2 + 1, job.frame_index, job.params, padded_w * h);
        }

        let u_fin = GpuParamsUniform::from_job(w, padded_w, h, 0, 1, job.frame_index, job.params, job.compare_split);
        let pool = self.pool.as_ref().unwrap();
        let mut batch = MainBatch::new();
        batch.push(&self.p_finalize, &u_fin, (w + 15) / 16, (h + 15) / 16);
        batch.flush(
            &self.device,
            &self.queue,
            pool,
            self.bg0.as_ref().unwrap(),
            self.bg1.as_ref().unwrap(),
        );
    }

    pub fn process_to_texture(&mut self, job: &FrameJob<'_>) {
        self.execute_frame(job);
        if self.pool.is_none() {
            return;
        }
        let mut enc = self.device.create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
        {
            let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor::default());
            pass.set_pipeline(&self.p_blit);
            pass.set_bind_group(0, self.blit_bg.as_ref().unwrap(), &[]);
            pass.dispatch_workgroups((job.width + 15) / 16, (job.height + 15) / 16, 1);
        }
        self.queue.submit(Some(enc.finish()));
    }

    pub fn process_to_rgba(&mut self, job: &FrameJob<'_>) -> Vec<u8> {
        if job.width == 0 || job.height == 0 {
            return Vec::new();
        }
        self.execute_frame(job);
        let pool = self.pool.as_mut().unwrap();
        let slot = pool.staging_slot;
        pool.staging_slot ^= 1;
        let byte_len = (job.width * job.height * 4) as u64;

        let mut enc = self.device.create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
        enc.copy_buffer_to_buffer(&pool.dst_rgba, 0, &pool.staging[slot], 0, byte_len);
        self.queue.submit(Some(enc.finish()));

        let slice = pool.staging[slot].slice(0..byte_len);
        let (tx, rx) = crossbeam_channel::bounded(1);
        slice.map_async(wgpu::MapMode::Read, move |res| {
            let _ = tx.send(res);
        });
        self.device.poll(wgpu::Maintain::Wait);
        rx.recv().unwrap().unwrap();
        let data = slice.get_mapped_range().to_vec();
        pool.staging[slot].unmap();
        data
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::engine::cpu::CpuProcessor;
    use crate::engine::params::{builtin_presets, NtscParams};
    use crate::engine::FrameJob;

    #[test]
    fn gpu_matches_cpu_on_non_fft_vhs_and_subcarrier_stages() {
        let mut gpu = GpuProcessor::try_standalone().expect("GPU adapter required");
        let cpu = CpuProcessor::new();
        let (w, h) = (192, 108);
        let frame: Vec<u8> = (0..(w * h * 4)).map(|i| ((i * 37) % 251) as u8).collect();
        let mut p = NtscParams::default();
        p._ringing = 1.0;
        p._emulating_vhs = true;
        p._vhs_head_switching = true;
        p._head_switching_speed = 15;
        p._composite_preemphasis = 2.0;
        p._video_noise = 800;
        p._video_chroma_noise = 1200;
        p._video_chroma_phase_noise = 12;
        p._video_chroma_loss = 150;
        p._color_bleed_horiz = 3;
        p._color_bleed_vert = 2;
        let job = FrameJob {
            frame1: &frame,
            frame2: None,
            width: w,
            height: h,
            frame_index: 7,
            params: &p,
            compare_split: Some(0.4),
        };
        let cpu_out = cpu.process_rgba(&job);
        let gpu_out = gpu.process_to_rgba(&job);
        let max_diff = cpu_out
            .iter()
            .zip(&gpu_out)
            .map(|(&a, &b)| a.abs_diff(b))
            .max()
            .unwrap();
        assert!(max_diff <= 3, "max channel diff {max_diff}");
    }

    #[test]
    fn gpu_handles_odd_widths_and_rapid_resizes() {
        let mut gpu = GpuProcessor::try_standalone().expect("GPU adapter required");
        let p = NtscParams::default();
        for (w, h) in [(323, 241), (641, 361), (128, 72), (323, 241), (64, 2)] {
            let frame = vec![110u8; (w * h * 4) as usize];
            let mut p_test = p.clone();
            if h <= 2 {
                p_test._vhs_head_switching = true;
                p_test._head_switching_speed = 25;
            }
            let out = gpu.process_to_rgba(&FrameJob {
                frame1: &frame,
                frame2: None,
                width: w,
                height: h,
                frame_index: 0,
                params: &p_test,
                compare_split: None,
            });
            assert_eq!(out.len(), (w * h * 4) as usize);
        }
    }

    #[test]
    fn gpu_matches_cpu_across_all_4_builtin_presets_and_ringing1_noise() {
        let mut gpu = GpuProcessor::try_standalone().expect("GPU adapter required");
        let cpu = CpuProcessor::new();
        let (w, h) = (320, 240);
        let mut frame = vec![0u8; (w * h * 4) as usize];
        for y in 0..h {
            for x in 0..w {
                let idx = ((y * w + x) * 4) as usize;
                let bar = if (x / 8) % 2 == 0 { 230 } else { 30 };
                frame[idx] = bar;
                frame[idx + 1] = ((y * 5) % 255) as u8;
                frame[idx + 2] = (((x + y) * 2) % 255) as u8;
                frame[idx + 3] = 255;
            }
        }
        for (name, p) in builtin_presets() {
            let job = FrameJob {
                frame1: &frame,
                frame2: None,
                width: w,
                height: h,
                frame_index: 3,
                params: &p,
                compare_split: None,
            };
            let cpu_out = cpu.process_rgba(&job);
            let gpu_out = gpu.process_to_rgba(&job);
            let mae: f64 = cpu_out
                .iter()
                .zip(&gpu_out)
                .map(|(&a, &b)| (a as i32 - b as i32).abs() as f64)
                .sum::<f64>()
                / cpu_out.len() as f64;
            assert!(mae < 2.0, "preset {name} MAE {mae}");
        }
        let mut r1 = NtscParams::default();
        r1._ringing = 0.45;
        r1._enable_ringing2 = false;
        r1._freq_noise_size = 0.8;
        r1._freq_noise_amplitude = 2;
        let job = FrameJob {
            frame1: &frame,
            frame2: None,
            width: w,
            height: h,
            frame_index: 1,
            params: &r1,
            compare_split: None,
        };
        let cpu_out = cpu.process_rgba(&job);
        let gpu_out = gpu.process_to_rgba(&job);
        let mae: f64 = cpu_out
            .iter()
            .zip(&gpu_out)
            .map(|(&a, &b)| (a as i32 - b as i32).abs() as f64)
            .sum::<f64>()
            / cpu_out.len() as f64;
        assert!(mae < 2.5, "ringing1 2D noise MAE {mae}");
    }

    #[test]
    fn gpu_interlaced_vhs_edge_wave_does_not_corrupt_top_rows() {
        let mut gpu = GpuProcessor::try_standalone().expect("GPU adapter required");
        let cpu = CpuProcessor::new();
        let (w, h) = (160, 120);
        let f1 = vec![180u8; (w * h * 4) as usize];
        let f2 = vec![160u8; (w * h * 4) as usize];
        let mut p = NtscParams::default();
        p.interlaced = true;
        p._emulating_vhs = true;
        p._vhs_edge_wave = 5;
        p._video_noise = 0;
        p._ringing = 1.0;
        let job = FrameJob {
            frame1: &f1,
            frame2: Some(&f2),
            width: w,
            height: h,
            frame_index: 2,
            params: &p,
            compare_split: None,
        };
        let cpu_out = cpu.process_rgba(&job);
        let gpu_out = gpu.process_to_rgba(&job);
        let max_row0_diff = cpu_out[..(w as usize * 4)]
            .iter()
            .zip(&gpu_out[..(w as usize * 4)])
            .map(|(&a, &b)| a.abs_diff(b))
            .max()
            .unwrap();
        assert!(max_row0_diff <= 4, "row 0 corrupted: diff {max_row0_diff}");
    }

    #[test]
    fn gpu_4k_2d_fft_and_downlevel_limits_do_not_panic() {
        assert!(!GpuProcessor::supports_limits(&wgpu::Limits::downlevel_webgl2_defaults()));
        let mut gpu = GpuProcessor::try_standalone().expect("GPU adapter required");
        let (w, h) = (3840, 2160);
        let frame = vec![120u8; (w * h * 4) as usize];
        let mut p = NtscParams::default();
        p._ringing = 0.45;
        p._enable_ringing2 = false;
        p._freq_noise_size = 0.8;
        p._freq_noise_amplitude = 2;
        let out = gpu.process_to_rgba(&FrameJob {
            frame1: &frame,
            frame2: None,
            width: w,
            height: h,
            frame_index: 0,
            params: &p,
            compare_split: None,
        });
        assert_eq!(out.len(), (w * h * 4) as usize);
    }

    #[test]
    fn gpu_rgm_head_switching_bottom_edge_matches_cpu_at_600p_and_720p() {
        let mut gpu = GpuProcessor::try_standalone().expect("GPU adapter required");
        let cpu = CpuProcessor::new();
        let (_, rgm) = builtin_presets()
            .into_iter()
            .find(|(n, _)| n == "RGM")
            .unwrap();
        let mut no_hs = rgm.clone();
        no_hs._vhs_head_switching = false;
        for (w, h) in [(1066u32, 600u32), (1280u32, 720u32)] {
            let mut frame = vec![0u8; (w * h * 4) as usize];
            for y in 0..h {
                for x in 0..w {
                    let idx = ((y * w + x) * 4) as usize;
                    frame[idx] = ((x * 5) % 251) as u8;
                    frame[idx + 1] = ((y * 7) % 251) as u8;
                    frame[idx + 2] = 170;
                    frame[idx + 3] = 255;
                }
            }
            let gpu_hs = gpu.process_to_rgba(&FrameJob {
                frame1: &frame,
                frame2: None,
                width: w,
                height: h,
                frame_index: 0,
                params: &rgm,
                compare_split: None,
            });
            let cpu_hs = cpu.process_rgba(&FrameJob {
                frame1: &frame,
                frame2: None,
                width: w,
                height: h,
                frame_index: 0,
                params: &rgm,
                compare_split: None,
            });
            let mae: f64 = gpu_hs
                .iter()
                .zip(&cpu_hs)
                .map(|(&a, &b)| (a as i32 - b as i32).abs() as f64)
                .sum::<f64>()
                / gpu_hs.len() as f64;
            assert!(mae < 1.5, "{w}x{h} GPU vs CPU MAE {mae}");

            let gpu_no_hs = gpu.process_to_rgba(&FrameJob {
                frame1: &frame,
                frame2: None,
                width: w,
                height: h,
                frame_index: 0,
                params: &no_hs,
                compare_split: None,
            });
            let split_row = (h * 90) / 100;
            let top_diff = gpu_hs[..(split_row * w * 4) as usize]
                .iter()
                .zip(&gpu_no_hs[..(split_row * w * 4) as usize])
                .map(|(&a, &b)| a.abs_diff(b))
                .max()
                .unwrap_or(0);
            let bot_diff = gpu_hs[(split_row * w * 4) as usize..]
                .iter()
                .zip(&gpu_no_hs[(split_row * w * 4) as usize..])
                .map(|(&a, &b)| a.abs_diff(b))
                .max()
                .unwrap_or(0);
            assert_eq!(top_diff, 0, "{w}x{h} GPU head switching leaked into top 90%");
            assert!(bot_diff > 10, "{w}x{h} GPU head switching missing in bottom 10%");
        }
    }
}
