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

@compute @workgroup_size(16, 16, 1)
fn rgba_to_yiq_field(@builtin(global_invocation_id) gid: vec3<u32>) {
    let x = gid.x;
    let row_idx = gid.y;
    if (x >= params.padded_w || row_idx >= params.field_height) {
        return;
    }
    let y = params.field + row_idx * 2u;
    if (y >= params.height) {
        return;
    }
    var r = 0.0;
    var g = 0.0;
    var b = 0.0;
    let line_width = u32(f32(params.padded_w) * 0.017);
    let cut_start = select(params.padded_w, params.padded_w - min(params.padded_w, line_width), params.black_line_cut != 0u);
    if (x < cut_start) {
        let px = src_rgba[params.src_frame_offset_u32 + y * params.padded_w + x];
        r = f32(px & 0xFFu);
        g = f32((px >> 8u) & 0xFFu);
        b = f32((px >> 16u) & 0xFFu);
    }
    let dy = 0.30 * r + 0.59 * g + 0.11 * b;
    let dst_idx = row_idx * params.padded_w + x;
    plane_y[dst_idx] = i32(dy * 256.0);
    plane_i[dst_idx] = i32(256.0 * (-0.27 * (b - dy) + 0.74 * (r - dy)));
    plane_q[dst_idx] = i32(256.0 * (0.41 * (b - dy) + 0.48 * (r - dy)));
}

@compute @workgroup_size(16, 16, 1)
fn copy_iq_to_tmp(@builtin(global_invocation_id) gid: vec3<u32>) {
    let x = gid.x;
    let y = gid.y;
    if (x >= params.padded_w || y >= params.field_height) {
        return;
    }
    let idx = y * params.padded_w + x;
    tmp_a[idx] = plane_i[idx];
    tmp_b[idx] = plane_q[idx];
}

@compute @workgroup_size(16, 16, 1)
fn apply_color_bleed(@builtin(global_invocation_id) gid: vec3<u32>) {
    let x = gid.x;
    let y = gid.y;
    if (x >= params.padded_w || y >= params.field_height) {
        return;
    }
    let hs = u32(max(params.color_bleed_horiz, 0));
    let vs = u32(max(params.color_bleed_vert, 0));
    let dst_idx = y * params.padded_w + x;
    if (x < hs || y < vs) {
        plane_i[dst_idx] = 0;
        plane_q[dst_idx] = 0;
    } else {
        let src_idx = (y - vs) * params.padded_w + (x - hs);
        plane_i[dst_idx] = tmp_a[src_idx];
        plane_q[dst_idx] = tmp_b[src_idx];
    }
}

@compute @workgroup_size(16, 16, 1)
fn yiq_to_rgba_field(@builtin(global_invocation_id) gid: vec3<u32>) {
    let x = gid.x;
    let row_idx = gid.y;
    if (x >= params.orig_w || row_idx >= params.field_height) {
        return;
    }
    let y = params.field + row_idx * 2u;
    if (y >= params.height) {
        return;
    }
    let src_idx = row_idx * params.padded_w + x;
    let fy = f32(plane_y[src_idx]);
    let fi = f32(plane_i[src_idx]);
    let fq = f32(plane_q[src_idx]);
    let r = clamp(i32((1.000 * fy + 0.956 * fi + 0.621 * fq) / 256.0), 0, 255);
    let g = clamp(i32((1.000 * fy - 0.272 * fi - 0.647 * fq) / 256.0), 0, 255);
    let b = clamp(i32((1.000 * fy - 1.106 * fi + 1.703 * fq) / 256.0), 0, 255);
    let packed = u32(r) | (u32(g) << 8u) | (u32(b) << 16u) | 0xFF000000u;
    dst_rgba[y * params.orig_w + x] = packed;
}

@compute @workgroup_size(16, 16, 1)
fn finalize_progressive_and_compare(@builtin(global_invocation_id) gid: vec3<u32>) {
    let x = gid.x;
    let y = gid.y;
    if (x >= params.orig_w || y >= params.height) {
        return;
    }
    let idx = y * params.orig_w + x;
    if (params.interlaced == 0u && (y % 2u) == 1u) {
        if (y + 1u < params.height) {
            let p0 = dst_rgba[(y - 1u) * params.orig_w + x];
            let p1 = dst_rgba[(y + 1u) * params.orig_w + x];
            let r = ((p0 & 0xFFu) + (p1 & 0xFFu)) >> 1u;
            let g = (((p0 >> 8u) & 0xFFu) + ((p1 >> 8u) & 0xFFu)) >> 1u;
            let b = (((p0 >> 16u) & 0xFFu) + ((p1 >> 16u) & 0xFFu)) >> 1u;
            dst_rgba[idx] = r | (g << 8u) | (b << 16u) | 0xFF000000u;
        } else if (y > 0u) {
            dst_rgba[idx] = dst_rgba[(y - 1u) * params.orig_w + x];
        }
    }
    if (params.compare_enabled != 0u) {
        let split_x = u32(f32(params.orig_w) * params.compare_split);
        if (x < split_x) {
            let orig_base = params.padded_w * params.height * 2u;
            dst_rgba[idx] = src_rgba[orig_base + idx];
        }
        if (split_x > 0u && split_x < params.orig_w) {
            let lo = split_x - 1u;
            let hi = min(split_x + 1u, params.orig_w);
            if (x >= lo && x < hi) {
                dst_rgba[idx] = 0xFFFFFFFFu;
            }
        }
    }
}
