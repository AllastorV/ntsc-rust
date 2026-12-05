struct GpuParams {
    orig_w: u32,
    padded_w: u32,
    height: u32,
    field_height: u32,
    field: u32,
    fieldno: u32,
    frame_index: u32,
    seed: u32,

    black_line_cut: u32,
    interlaced: u32,
    color_bleed_horiz: i32,
    color_bleed_vert: i32,

    scanline_phase_shift: i32,
    scanline_phase_offset: i32,
    subcarrier_amp: i32,
    subcarrier_amp_back: i32,

    composite_preemphasis: f32,
    preemphasis_alpha: f32,
    video_noise: i32,
    head_switching_speed: i32,

    output_ntsc: u32,
    vhs_edge_wave: i32,
    vhs_luma_alpha: f32,
    vhs_chroma_alpha: f32,

    vhs_chroma_delay: u32,
    vhs_sharpen_alpha: f32,
    vhs_out_sharpen: f32,
    vhs_chroma_vert_blend: u32,

    video_chroma_noise: i32,
    video_chroma_phase_noise: i32,
    video_chroma_loss: i32,
    compare_enabled: u32,

    compare_split: f32,
    iir_alpha: f32,
    iir_reset: f32,
    iir_delay: u32,

    src_frame_offset_u32: u32,
    lanczos_src_w: u32,
    lanczos_src_h: u32,
    lanczos_dst_w: u32,

    lanczos_dst_h: u32,
    channel_select: u32,
    pad0: u32,
    pad1: u32,
}

@group(0) @binding(0) var<storage, read> src_rgba: array<u32>;
@group(0) @binding(1) var<storage, read_write> plane_y: array<i32>;
@group(0) @binding(2) var<storage, read_write> plane_i: array<i32>;
@group(0) @binding(3) var<storage, read_write> plane_q: array<i32>;
@group(0) @binding(4) var<storage, read_write> tmp_a: array<i32>;
@group(0) @binding(5) var<storage, read_write> tmp_b: array<i32>;
@group(0) @binding(6) var<storage, read_write> dst_rgba: array<u32>;
@group(1) @binding(0) var<uniform> params: GpuParams;

fn chroma_luma_xi(y: u32) -> u32 {
    let off = u32(max(params.scanline_phase_offset, 0));
    let fn_u = params.fieldno;
    if (params.scanline_phase_shift == 90) {
        return (fn_u + off + (y >> 1u)) & 3u;
    } else if (params.scanline_phase_shift == 180) {
        return (((fn_u + y) & 2u) + off) & 3u;
    } else if (params.scanline_phase_shift == 270) {
        return (fn_u + off) & 3u;
    }
    return off & 3u;
}

@compute @workgroup_size(16, 16, 1)
fn chroma_into_luma(@builtin(global_invocation_id) gid: vec3<u32>) {
    let x = gid.x;
    let row_idx = gid.y;
    if (x >= params.padded_w || row_idx >= params.field_height) {
        return;
    }
    let y = params.field + row_idx * 2u;
    let xi = chroma_luma_xi(y);
    let phase = (xi + x) & 3u;
    var um = 0;
    var vm = 0;
    if (phase == 0u) { um = 1; }
    else if (phase == 1u) { vm = 1; }
    else if (phase == 2u) { um = -1; }
    else { vm = -1; }
    let amp = select(params.subcarrier_amp, params.subcarrier_amp_back, params.channel_select != 0u);
    let idx = row_idx * params.padded_w + x;
    let chroma = plane_i[idx] * amp * um + plane_q[idx] * amp * vm;
    plane_y[idx] += chroma / 50;
    plane_i[idx] = 0;
    plane_q[idx] = 0;
}

@compute @workgroup_size(16, 16, 1)
fn copy_y_to_tmp(@builtin(global_invocation_id) gid: vec3<u32>) {
    let x = gid.x;
    let row_idx = gid.y;
    if (x >= params.padded_w || row_idx >= params.field_height) {
        return;
    }
    let idx = row_idx * params.padded_w + x;
    tmp_a[idx] = plane_y[idx];
}

@compute @workgroup_size(16, 16, 1)
fn chroma_from_luma_demod(@builtin(global_invocation_id) gid: vec3<u32>) {
    let x = gid.x;
    let row_idx = gid.y;
    let w = params.padded_w;
    if (x >= w || row_idx >= params.field_height || w < 4u) {
        return;
    }
    let off = row_idx * w;
    let ym1 = select(0, tmp_a[off + x - 1u], x >= 1u);
    let y0 = tmp_a[off + x];
    let yp1 = select(0, tmp_a[off + x + 1u], x + 1u < w);
    let yp2 = select(0, tmp_a[off + x + 2u], x + 2u < w);
    let acc4 = (ym1 + y0 + yp1 + yp2) / 4;
    plane_y[off + x] = acc4;

    let y = params.field + row_idx * 2u;
    let xi = chroma_luma_xi(y);
    let x_val = (4u - xi) & 3u;
    let phase2 = (x_val + 2u) % 4u;
    let phase3 = (x_val + 3u) % 4u;
    var ch = yp2 - acc4;
    let cp = x % 4u;
    if (cp == phase2 || cp == phase3) {
        ch = -ch;
    }
    let amp = max(select(params.subcarrier_amp_back, params.subcarrier_amp, params.channel_select != 0u), 1);
    let scale = 50.0 / f32(amp);
    tmp_b[off + x] = i32(f32(ch) * scale);
}

@compute @workgroup_size(16, 16, 1)
fn chroma_from_luma_decode_iq(@builtin(global_invocation_id) gid: vec3<u32>) {
    let x = gid.x;
    let row_idx = gid.y;
    let w = params.padded_w;
    if (x >= w || row_idx >= params.field_height || w < 4u) {
        return;
    }
    let off = row_idx * w;
    let y = params.field + row_idx * 2u;
    let xi = chroma_luma_xi(y);
    if (x >= w - 2u) {
        plane_i[off + x] = 0;
        plane_q[off + x] = 0;
        return;
    }
    if ((x & 1u) == 0u) {
        let idx_i = xi + x;
        let idx_q = xi + 1u + x;
        plane_i[off + x] = select(0, -tmp_b[off + idx_i], idx_i < w);
        plane_q[off + x] = select(0, -tmp_b[off + idx_q], idx_q < w);
    } else {
        let i_l = xi + (x - 1u);
        let i_r = xi + (x + 1u);
        let q_l = xi + 1u + (x - 1u);
        let q_r = xi + 1u + (x + 1u);
        let vi_l = select(0, -tmp_b[off + i_l], i_l < w);
        let vi_r = select(0, -tmp_b[off + i_r], i_r < w);
        let vq_l = select(0, -tmp_b[off + q_l], q_l < w);
        let vq_r = select(0, -tmp_b[off + q_r], q_r < w);
        plane_i[off + x] = (vi_l + vi_r) >> 1;
        plane_q[off + x] = (vq_l + vq_r) >> 1;
    }
}
