pub const NTSC_RATE: f64 = 315_000_000.0 / 88.0 * 4.0;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BackendKind {
    Gpu,
    Cpu,
}

#[derive(Clone, Copy)]
pub struct FrameJob<'a> {
    pub frame1: &'a [u8],
    pub frame2: Option<&'a [u8]>,
    pub width: u32,
    pub height: u32,
    pub frame_index: u32,
    pub params: &'a params::NtscParams,
    pub compare_split: Option<f32>,
}

pub mod cpu;
pub mod gpu;
pub mod params;
pub mod prng;
pub mod ring_pattern;
