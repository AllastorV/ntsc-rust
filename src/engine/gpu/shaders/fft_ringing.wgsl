struct FftUniform {
    w: u32,
    fh: u32,
    w_fft: u32,
    h_fft: u32,
    n_fft: u32,
    batch_count: u32,
    stage: u32,
    channel: u32,
    dir: f32,
    inv_scale: f32,
    ccol: u32,
    crow: u32,
    band_lo: u32,
    band_hi: u32,
    start_col: u32,
    stop_col: u32,
    noise_val: f32,
    seed_base: u32,
    src_in_b: u32,
    use_2d: u32,
}

@group(0) @binding(0) var<storage, read_write> plane_y: array<i32>;
@group(0) @binding(1) var<storage, read_write> plane_i: array<i32>;
@group(0) @binding(2) var<storage, read_write> plane_q: array<i32>;
@group(0) @binding(3) var<storage, read_write> fft_a: array<vec2<f32>>;
@group(0) @binding(4) var<storage, read_write> fft_b: array<vec2<f32>>;
@group(0) @binding(5) var<storage, read> fft_mask: array<f32>;
@group(1) @binding(0) var<uniform> fu: FftUniform;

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

@compute @workgroup_size(16, 16, 1)
fn load_plane_to_fft(@builtin(global_invocation_id) gid: vec3<u32>) {
    let x = gid.x;
    let y = gid.y;
    let total_h = select(fu.fh, fu.h_fft, fu.use_2d != 0u);
    if (x >= fu.w_fft || y >= total_h) {
        return;
    }
    var val = 0.0;
    if (x < fu.w && y < fu.fh) {
        let src_idx = y * fu.w + x;
        if (fu.channel == 0u) {
            val = f32(plane_y[src_idx]);
        } else if (fu.channel == 1u) {
            val = f32(plane_i[src_idx]);
        } else {
            val = f32(plane_q[src_idx]);
        }
    }
    fft_a[y * fu.w_fft + x] = vec2<f32>(val, 0.0);
}

@compute @workgroup_size(64, 1, 1)
fn stockham_step(@builtin(global_invocation_id) gid: vec3<u32>) {
    let j = gid.x;
    let batch_idx = gid.y;
    let n = fu.n_fft;
    let n_half = n >> 1u;
    if (j >= n_half || batch_idx >= fu.batch_count) {
        return;
    }
    let base = batch_idx * n;
    let s = 1u << fu.stage;
    let k = j & (s - 1u);

    var a = vec2<f32>(0.0, 0.0);
    var b = vec2<f32>(0.0, 0.0);
    if (fu.src_in_b == 0u) {
        a = fft_a[base + j];
        b = fft_a[base + j + n_half];
    } else {
        a = fft_b[base + j];
        b = fft_b[base + j + n_half];
    }

    let angle = fu.dir * (-6.28318530718 * f32(k)) / f32(s << 1u);
    let w = vec2<f32>(cos(angle), sin(angle));
    let bw = vec2<f32>(b.x * w.x - b.y * w.y, b.x * w.y + b.y * w.x);

    let out0 = base + ((j - k) << 1u) + k;
    let out1 = out0 + s;
    if (fu.src_in_b == 0u) {
        fft_b[out0] = a + bw;
        fft_b[out1] = a - bw;
    } else {
        fft_a[out0] = a + bw;
        fft_a[out1] = a - bw;
    }
}

@compute @workgroup_size(16, 16, 1)
fn apply_1d_mask(@builtin(global_invocation_id) gid: vec3<u32>) {
    let c = gid.x;
    let r = gid.y;
    if (c >= fu.w_fft || r >= fu.fh) {
        return;
    }
    let half = fu.w_fft >> 1u;
    let shifted = (c + half) % fu.w_fft;
    let m = fft_mask[shifted];
    let idx = r * fu.w_fft + c;
    if (fu.src_in_b == 0u) {
        fft_a[idx] = fft_a[idx] * m;
    } else {
        fft_b[idx] = fft_b[idx] * m;
    }
}

@compute @workgroup_size(16, 16, 1)
fn transpose_to_cols(@builtin(global_invocation_id) gid: vec3<u32>) {
    let x = gid.x;
    let y = gid.y;
    if (x >= fu.w_fft || y >= fu.h_fft) {
        return;
    }
    let src_idx = y * fu.w_fft + x;
    let dst_idx = x * fu.h_fft + y;
    if (fu.src_in_b == 0u) {
        fft_b[dst_idx] = fft_a[src_idx];
    } else {
        fft_a[dst_idx] = fft_b[src_idx];
    }
}

@compute @workgroup_size(16, 16, 1)
fn apply_2d_noise_mask(@builtin(global_invocation_id) gid: vec3<u32>) {
    let r = gid.x;
    let c = gid.y;
    if (r >= fu.h_fft || c >= fu.w_fft) {
        return;
    }
    let shifted_c = (c + fu.ccol) % fu.w_fft;
    let shifted_r = (r + fu.crow) % fu.h_fft;
    var m = select(0.0, 1.0, shifted_c >= fu.band_lo && shifted_c < fu.band_hi);
    if (shifted_c < fu.start_col || shifted_c >= fu.stop_col) {
        let key = shifted_r * fu.w_fft + shifted_c;
        let rnd = unit_f32(fu.seed_base, key);
        m += (rnd - 0.5) * fu.noise_val;
    }
    let idx = c * fu.h_fft + r;
    if (fu.src_in_b == 0u) {
        fft_a[idx] = fft_a[idx] * m;
    } else {
        fft_b[idx] = fft_b[idx] * m;
    }
}

@compute @workgroup_size(16, 16, 1)
fn transpose_to_rows(@builtin(global_invocation_id) gid: vec3<u32>) {
    let x = gid.x;
    let y = gid.y;
    if (x >= fu.w_fft || y >= fu.h_fft) {
        return;
    }
    let src_idx = x * fu.h_fft + y;
    let dst_idx = y * fu.w_fft + x;
    if (fu.src_in_b == 0u) {
        fft_b[dst_idx] = fft_a[src_idx];
    } else {
        fft_a[dst_idx] = fft_b[src_idx];
    }
}

@compute @workgroup_size(16, 16, 1)
fn store_fft_to_plane(@builtin(global_invocation_id) gid: vec3<u32>) {
    let x = gid.x;
    let y = gid.y;
    if (x >= fu.w || y >= fu.fh) {
        return;
    }
    let src_idx = y * fu.w_fft + x;
    let val = select(fft_a[src_idx].x, fft_b[src_idx].x, fu.src_in_b != 0u);
    let rounded = i32(round(val * fu.inv_scale));
    let dst_idx = y * fu.w + x;
    if (fu.channel == 0u) {
        plane_y[dst_idx] = rounded;
    } else if (fu.channel == 1u) {
        plane_i[dst_idx] = rounded;
    } else {
        plane_q[dst_idx] = rounded;
    }
}
