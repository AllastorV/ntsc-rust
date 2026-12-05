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

fn lanczos4_w(x: f32) -> f32 {
    let ax = abs(x);
    if (ax < 1e-5) {
        return 1.0;
    }
    if (ax >= 4.0) {
        return 0.0;
    }
    let px = 3.14159265 * x;
    return (sin(px) / px) * (sin(px * 0.25) / (px * 0.25));
}

@compute @workgroup_size(16, 16, 1)
fn lanczos_down_h(@builtin(global_invocation_id) gid: vec3<u32>) {
    let dx = gid.x;
    let y = gid.y;
    let sw = params.lanczos_src_w;
    let dw = params.lanczos_dst_w;
    if (dx >= dw || y >= params.lanczos_src_h) {
        return;
    }
    let scale = f32(sw) / f32(dw);
    let support = select(4.0, 4.0 * scale, scale > 1.0);
    let fscale = select(1.0, 1.0 / scale, scale > 1.0);
    let center = (f32(dx) + 0.5) * scale - 0.5;
    let left = i32(ceil(center - support));
    let right = i32(floor(center + support));
    var sum_i = 0.0;
    var sum_q = 0.0;
    var wsum = 0.0;
    for (var sx = left; sx <= right; sx++) {
        let cx = u32(clamp(sx, 0, i32(sw) - 1));
        let w = lanczos4_w((center - f32(sx)) * fscale);
        let idx = y * sw + cx;
        sum_i += f32(plane_i[idx]) * w;
        sum_q += f32(plane_q[idx]) * w;
        wsum += w;
    }
    let out_idx = y * dw + dx;
    tmp_a[out_idx] = i32(round(sum_i / max(wsum, 1e-6)));
    tmp_b[out_idx] = i32(round(sum_q / max(wsum, 1e-6)));
}

@compute @workgroup_size(16, 16, 1)
fn lanczos_down_v(@builtin(global_invocation_id) gid: vec3<u32>) {
    let x = gid.x;
    let dy = gid.y;
    let dw = params.lanczos_dst_w;
    let sh = params.lanczos_src_h;
    let dh = params.lanczos_dst_h;
    if (x >= dw || dy >= dh) {
        return;
    }
    let scale = f32(sh) / f32(dh);
    let support = select(4.0, 4.0 * scale, scale > 1.0);
    let fscale = select(1.0, 1.0 / scale, scale > 1.0);
    let center = (f32(dy) + 0.5) * scale - 0.5;
    let left = i32(ceil(center - support));
    let right = i32(floor(center + support));
    var sum_i = 0.0;
    var sum_q = 0.0;
    var wsum = 0.0;
    for (var sy = left; sy <= right; sy++) {
        let cy = u32(clamp(sy, 0, i32(sh) - 1));
        let w = lanczos4_w((center - f32(sy)) * fscale);
        let idx = cy * dw + x;
        sum_i += f32(tmp_a[idx]) * w;
        sum_q += f32(tmp_b[idx]) * w;
        wsum += w;
    }
    let out_idx = dy * dw + x;
    plane_i[out_idx] = i32(round(sum_i / max(wsum, 1e-6)));
    plane_q[out_idx] = i32(round(sum_q / max(wsum, 1e-6)));
}

@compute @workgroup_size(16, 16, 1)
fn lanczos_up_v(@builtin(global_invocation_id) gid: vec3<u32>) {
    let x = gid.x;
    let dy = gid.y;
    let dw = params.lanczos_dst_w;
    let sh = params.lanczos_dst_h;
    let dh = params.lanczos_src_h;
    if (x >= dw || dy >= dh) {
        return;
    }
    let scale = f32(sh) / f32(dh);
    let support = select(4.0, 4.0 * scale, scale > 1.0);
    let fscale = select(1.0, 1.0 / scale, scale > 1.0);
    let center = (f32(dy) + 0.5) * scale - 0.5;
    let left = i32(ceil(center - support));
    let right = i32(floor(center + support));
    var sum_i = 0.0;
    var sum_q = 0.0;
    var wsum = 0.0;
    for (var sy = left; sy <= right; sy++) {
        let cy = u32(clamp(sy, 0, i32(sh) - 1));
        let w = lanczos4_w((center - f32(sy)) * fscale);
        let idx = cy * dw + x;
        sum_i += f32(plane_i[idx]) * w;
        sum_q += f32(plane_q[idx]) * w;
        wsum += w;
    }
    let out_idx = dy * dw + x;
    tmp_a[out_idx] = i32(round(sum_i / max(wsum, 1e-6)));
    tmp_b[out_idx] = i32(round(sum_q / max(wsum, 1e-6)));
}

@compute @workgroup_size(16, 16, 1)
fn lanczos_up_h(@builtin(global_invocation_id) gid: vec3<u32>) {
    let dx = gid.x;
    let y = gid.y;
    let sw = params.lanczos_dst_w;
    let dw = params.lanczos_src_w;
    if (dx >= dw || y >= params.lanczos_src_h) {
        return;
    }
    let scale = f32(sw) / f32(dw);
    let support = select(4.0, 4.0 * scale, scale > 1.0);
    let fscale = select(1.0, 1.0 / scale, scale > 1.0);
    let center = (f32(dx) + 0.5) * scale - 0.5;
    let left = i32(ceil(center - support));
    let right = i32(floor(center + support));
    var sum_i = 0.0;
    var sum_q = 0.0;
    var wsum = 0.0;
    for (var sx = left; sx <= right; sx++) {
        let cx = u32(clamp(sx, 0, i32(sw) - 1));
        let w = lanczos4_w((center - f32(sx)) * fscale);
        let idx = y * sw + cx;
        sum_i += f32(tmp_a[idx]) * w;
        sum_q += f32(tmp_b[idx]) * w;
        wsum += w;
    }
    let out_idx = y * dw + dx;
    plane_i[out_idx] = i32(round(sum_i / max(wsum, 1e-6)));
    plane_q[out_idx] = i32(round(sum_q / max(wsum, 1e-6)));
}
