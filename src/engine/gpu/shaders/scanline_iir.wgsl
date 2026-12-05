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

fn hash_u32(v: u32) -> u32 {
    var x = v ^ (v >> 16u);
    x = x * 0x7FEB352Du;
    x = x ^ (x >> 15u);
    x = x * 0x846CA68Bu;
    x = x ^ (x >> 16u);
    return x;
}

fn unit_f32(seed: u32, idx: u32) -> f32 {
    let h = hash_u32(seed + idx * 0x9E3779B9u);
    return f32(h >> 8u) / 16777216.0;
}

fn signed_mod(seed: u32, idx: u32, bound: i32) -> i32 {
    if (bound <= 0) {
        return 0;
    }
    let span = u32(bound) * 2u + 1u;
    let h = hash_u32(seed + idx * 0x9E3779B9u);
    return i32(h % span) - bound;
}

@compute @workgroup_size(64, 1, 1)
fn iir_3stage_shifted(@builtin(global_invocation_id) gid: vec3<u32>) {
    let row_idx = gid.x;
    if (row_idx >= params.field_height) {
        return;
    }
    let w = params.padded_w;
    let off = row_idx * w;
    let alpha = params.iir_alpha;
    let one_m = 1.0 - alpha;
    var s1 = params.iir_reset;
    var s2 = params.iir_reset;
    var s3 = params.iir_reset;
    for (var x = 0u; x < w; x++) {
        var v = 0.0;
        if (params.channel_select == 0u) {
            v = f32(plane_y[off + x]);
        } else if (params.channel_select == 1u) {
            v = f32(plane_i[off + x]);
        } else {
            v = f32(plane_q[off + x]);
        }
        s1 = v * alpha + s1 * one_m;
        s2 = s1 * alpha + s2 * one_m;
        s3 = s2 * alpha + s3 * one_m;
        tmp_a[off + x] = i32(s3);
    }
    let d = params.iir_delay;
    if (d < w) {
        let keep = w - d;
        for (var x = 0u; x < keep; x++) {
            let out_v = tmp_a[off + x + d];
            if (params.channel_select == 0u) {
                plane_y[off + x] = out_v;
            } else if (params.channel_select == 1u) {
                plane_i[off + x] = out_v;
            } else {
                plane_q[off + x] = out_v;
            }
        }
    }
}

@compute @workgroup_size(64, 1, 1)
fn preemphasis_1stage(@builtin(global_invocation_id) gid: vec3<u32>) {
    let row_idx = gid.x;
    if (row_idx >= params.field_height) {
        return;
    }
    let w = params.padded_w;
    let off = row_idx * w;
    let alpha = params.preemphasis_alpha;
    let one_m = 1.0 - alpha;
    let gain = params.composite_preemphasis;
    var lp = 16.0;
    for (var x = 0u; x < w; x++) {
        let d = f32(plane_y[off + x]);
        lp = d * alpha + lp * one_m;
        let hp = d - lp;
        plane_y[off + x] = i32(d + hp * gain);
    }
}

@compute @workgroup_size(64, 1, 1)
fn video_noise_y(@builtin(global_invocation_id) gid: vec3<u32>) {
    let row_idx = gid.x;
    if (row_idx >= params.field_height) {
        return;
    }
    let w = params.padded_w;
    let off = row_idx * w;
    let base_seed = params.seed ^ (params.frame_index * 7919u) ^ (params.field * 104729u);
    var lp = 0.0;
    for (var x = 0u; x < w; x++) {
        let rnd = f32(signed_mod(base_seed, off + x, params.video_noise));
        plane_y[off + x] += i32(lp);
        lp = rnd * 0.5 + lp * 0.5;
    }
}

@compute @workgroup_size(64, 1, 1)
fn video_chroma_noise_iq(@builtin(global_invocation_id) gid: vec3<u32>) {
    let row_idx = gid.x;
    if (row_idx >= params.field_height) {
        return;
    }
    let w = params.padded_w;
    let off = row_idx * w;
    let seed_i = params.seed ^ (params.frame_index * 65537u) ^ (params.field * 4099u) ^ 0x11112222u;
    let seed_q = params.seed ^ (params.frame_index * 65537u) ^ (params.field * 4099u) ^ 0x33334444u;
    var lp_i = 0.0;
    var lp_q = 0.0;
    for (var x = 0u; x < w; x++) {
        let ri = f32(signed_mod(seed_i, off + x, params.video_chroma_noise));
        plane_i[off + x] += i32(lp_i);
        lp_i = ri * 0.5 + lp_i * 0.5;
        let rq = f32(signed_mod(seed_q, off + x, params.video_chroma_noise));
        plane_q[off + x] += i32(lp_q);
        lp_q = rq * 0.5 + lp_q * 0.5;
    }
}

@compute @workgroup_size(1, 1, 1)
fn video_chroma_phase_noise(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x > 0u) {
        return;
    }
    let fh = params.field_height;
    let s = params.seed ^ (params.frame_index * 31337u) ^ (params.field * 8191u);
    var noise = 0;
    for (var row_idx = 0u; row_idx < fh; row_idx++) {
        let rnd = signed_mod(s, row_idx, params.video_chroma_phase_noise);
        noise = (noise + rnd) / 2;
        let angle = f32(noise) * (3.14159265 / 100.0);
        tmp_a[row_idx] = bitcast<i32>(angle);
    }
}

@compute @workgroup_size(16, 16, 1)
fn video_chroma_phase_noise_apply(@builtin(global_invocation_id) gid: vec3<u32>) {
    let x = gid.x;
    let row_idx = gid.y;
    let w = params.padded_w;
    if (x >= w || row_idx >= params.field_height) {
        return;
    }
    let angle = bitcast<f32>(tmp_a[row_idx]);
    let sin_a = sin(angle);
    let cos_a = cos(angle);
    let idx = row_idx * w + x;
    let u = f32(plane_i[idx]);
    let v = f32(plane_q[idx]);
    plane_i[idx] = i32(u * cos_a - v * sin_a);
    plane_q[idx] = i32(u * sin_a + v * cos_a);
}

@compute @workgroup_size(1, 1, 1)
fn vhs_head_switching_y(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x > 0u) {
        return;
    }
    let w = params.padded_w;
    let fh = params.field_height;
    let twidth = w + w / 10u;
    if (params.height <= 2u || fh == 0u || twidth == 0u || w == 0u) {
        return;
    }
    let lines = select(312.5, 262.5, params.output_ntsc != 0u);
    let active_lines = select(288, 240, params.output_ntsc != 0u);
    let base_point = 1.0 - (4.5 + 0.01) / lines;
    let sw_point = base_point + f32(params.frame_index) * (f32(params.head_switching_speed) / 1000.0);
    let sw_phase = (1.0 - 0.01) / lines;
    let t = f32(twidth) * lines;
    let p_y = i32(fract(sw_point) * t);
    let y_sub = select((312 - 288) * 2, (262 - 240) * 2, params.output_ntsc != 0u);
    let y_ref_even = (p_y / i32(twidth)) * 2 - y_sub;
    let ref_h = active_lines * 2;
    let h = i32(fh * 2u);
    var y = ((y_ref_even * h) / ref_h / 2) * 2 + i32(params.field);
    let p_x = u32(fract(sw_phase) * t);
    var tx = p_x % twidth;
    let ishif = select(i32(tx), i32(tx) - i32(twidth), tx >= twidth / 2u);
    var shif = 0;
    var shy = 0u;
    while (y < h) {
        if (y >= 0) {
            let row_idx = u32(y - i32(params.field)) / 2u;
            if (row_idx < fh && shif != 0) {
                let off = row_idx * w;
                for (var i = 0u; i < w; i++) {
                    tmp_a[i] = plane_y[off + i];
                }
                for (var i = w; i < twidth; i++) {
                    tmp_a[i] = 0;
                }
                var x2 = (i32(tx) + i32(twidth) + shif) % i32(twidth);
                if (x2 < 0) {
                    x2 += i32(twidth);
                }
                for (var x = tx; x < w; x++) {
                    plane_y[off + x] = tmp_a[u32(x2)];
                    x2 += 1;
                    if (u32(x2) == twidth) {
                        x2 = 0;
                    }
                }
            }
        }
        shif = select((shif * 7) / 8, ishif, shy == 0u);
        tx = 0u;
        y += 2;
        shy += 1u;
    }
}

@compute @workgroup_size(1, 1, 1)
fn vhs_edge_wave_pass(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x > 0u) {
        return;
    }
    let w = params.padded_w;
    let fh = params.field_height;
    let s = params.seed ^ (params.frame_index * 19937u) ^ (params.field * 997u);
    let alpha = params.vhs_luma_alpha;
    let one_m = 1.0 - alpha;
    var lp = 0.0;
    for (var row_idx = 0u; row_idx < fh; row_idx++) {
        let r = unit_f32(s, row_idx) * f32(params.vhs_edge_wave);
        lp = r * alpha + lp * one_m;
        let shift = min(u32(max(lp, 0.0)), w);
        tmp_a[row_idx] = i32(shift);
    }
}

@compute @workgroup_size(16, 16, 1)
fn vhs_edge_wave_copy_ch(@builtin(global_invocation_id) gid: vec3<u32>) {
    let x = gid.x;
    let row_idx = gid.y;
    let w = params.padded_w;
    if (x >= w || row_idx >= params.field_height) {
        return;
    }
    let idx = row_idx * w + x;
    if (params.channel_select == 0u) {
        tmp_b[idx] = plane_y[idx];
    } else if (params.channel_select == 1u) {
        tmp_b[idx] = plane_i[idx];
    } else {
        tmp_b[idx] = plane_q[idx];
    }
}

@compute @workgroup_size(16, 16, 1)
fn vhs_edge_wave_apply_ch(@builtin(global_invocation_id) gid: vec3<u32>) {
    let x = gid.x;
    let row_idx = gid.y;
    let w = params.padded_w;
    if (x >= w || row_idx >= params.field_height) {
        return;
    }
    let shift = u32(max(tmp_a[row_idx], 0));
    if (shift == 0u) {
        return;
    }
    let idx = row_idx * w + x;
    let val = select(tmp_b[idx - shift], 0, x < shift);
    if (params.channel_select == 0u) {
        plane_y[idx] = val;
    } else if (params.channel_select == 1u) {
        plane_i[idx] = val;
    } else {
        plane_q[idx] = val;
    }
}

@compute @workgroup_size(64, 1, 1)
fn vhs_luma_lp_sharpen(@builtin(global_invocation_id) gid: vec3<u32>) {
    let row_idx = gid.x;
    if (row_idx >= params.field_height) {
        return;
    }
    let w = params.padded_w;
    let off = row_idx * w;
    let alpha = params.vhs_luma_alpha;
    let one_m = 1.0 - alpha;
    var s1 = 16.0;
    var s2 = 16.0;
    var s3 = 16.0;
    var lp_f2 = 16.0;
    for (var x = 0u; x < w; x++) {
        let v = f32(plane_y[off + x]);
        s1 = v * alpha + s1 * one_m;
        s2 = s1 * alpha + s2 * one_m;
        s3 = s2 * alpha + s3 * one_m;
        lp_f2 = s3 * alpha + lp_f2 * one_m;
        let hp = s3 - lp_f2;
        plane_y[off + x] = i32(s3 + hp * 1.6);
    }
}

@compute @workgroup_size(64, 1, 1)
fn vhs_sharpen_y(@builtin(global_invocation_id) gid: vec3<u32>) {
    let row_idx = gid.x;
    if (row_idx >= params.field_height) {
        return;
    }
    let w = params.padded_w;
    let off = row_idx * w;
    let alpha = params.vhs_sharpen_alpha;
    let one_m = 1.0 - alpha;
    let gain = params.vhs_out_sharpen * 2.0;
    var s1 = 0.0;
    var s2 = 0.0;
    var s3 = 0.0;
    for (var x = 0u; x < w; x++) {
        let orig = f32(plane_y[off + x]);
        s1 = orig * alpha + s1 * one_m;
        s2 = s1 * alpha + s2 * one_m;
        s3 = s2 * alpha + s3 * one_m;
        plane_y[off + x] = i32(orig + (orig - s3) * gain);
    }
}

@compute @workgroup_size(16, 16, 1)
fn vhs_chroma_vert_blend(@builtin(global_invocation_id) gid: vec3<u32>) {
    let x = gid.x;
    let row_idx = gid.y;
    if (x >= params.padded_w || row_idx >= params.field_height || row_idx < 2u) {
        return;
    }
    let w = params.padded_w;
    let cur = row_idx * w + x;
    let prev = (row_idx - 1u) * w + x;
    plane_i[cur] = (tmp_a[prev] + tmp_a[cur] + 1) >> 1;
    plane_q[cur] = (tmp_b[prev] + tmp_b[cur] + 1) >> 1;
}

@compute @workgroup_size(64, 1, 1)
fn vhs_chroma_loss(@builtin(global_invocation_id) gid: vec3<u32>) {
    let row_idx = gid.x;
    if (row_idx >= params.field_height) {
        return;
    }
    let s = params.seed ^ (params.frame_index * 12289u) ^ (params.field * 49157u);
    let threshold = f32(params.video_chroma_loss) / 100000.0;
    if (unit_f32(s, row_idx) < threshold) {
        let w = params.padded_w;
        let off = row_idx * w;
        for (var x = 0u; x < w; x++) {
            plane_i[off + x] = 0;
            plane_q[off + x] = 0;
        }
    }
}
