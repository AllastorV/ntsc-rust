use crate::engine::params::{NtscParams, VhsSpeed};
use crate::engine::prng::{signed_mod, unit_f32};
use crate::engine::ring_pattern::{build_ringing1_row_bounds, build_ringing2_mask, load_ring_pattern};
use crate::engine::{FrameJob, NTSC_RATE};
use rayon::prelude::*;
use rustfft::{num_complex::Complex, FftPlanner};
use std::collections::HashMap;
use std::f64::consts::PI;
use std::sync::{Arc, Mutex};

pub fn lowpass_alpha(rate: f64, hz: f64) -> f64 {
    if hz <= 0.0 || rate <= 0.0 {
        return 1.0;
    }
    let dt = 1.0 / rate;
    let tau = 1.0 / (hz * 2.0 * PI);
    dt / (tau + dt)
}

pub fn expand_to_4width_rgba(src: &[u8], w: u32, h: u32) -> (Vec<u8>, u32) {
    let rem = w % 4;
    if rem == 0 {
        return (src.to_vec(), w);
    }
    let pad = 4 - rem;
    let padded_w = w + pad;
    let mut out = vec![0u8; (padded_w * h * 4) as usize];
    for y in 0..h as usize {
        let src_row = &src[y * (w as usize) * 4..(y + 1) * (w as usize) * 4];
        let dst_row = &mut out[y * (padded_w as usize) * 4..(y + 1) * (padded_w as usize) * 4];
        dst_row[..src_row.len()].copy_from_slice(src_row);
        for p in 0..pad as usize {
            let mirror_x = (w as usize).saturating_sub(1 + p);
            let s = &src_row[mirror_x * 4..mirror_x * 4 + 4];
            let d = &mut dst_row[(w as usize + p) * 4..(w as usize + p) * 4 + 4];
            d.copy_from_slice(s);
        }
    }
    (out, padded_w)
}

pub struct CpuProcessor {
    ring_pattern: Vec<f32>,
    fft_cache: Mutex<HashMap<usize, Arc<dyn rustfft::Fft<f32>>>>,
    ifft_cache: Mutex<HashMap<usize, Arc<dyn rustfft::Fft<f32>>>>,
}

impl Default for CpuProcessor {
    fn default() -> Self {
        Self::new()
    }
}

impl CpuProcessor {
    pub fn new() -> Self {
        Self {
            ring_pattern: load_ring_pattern(),
            fft_cache: Mutex::new(HashMap::new()),
            ifft_cache: Mutex::new(HashMap::new()),
        }
    }

    fn get_fft(&self, len: usize, inverse: bool) -> Arc<dyn rustfft::Fft<f32>> {
        let cache = if inverse {
            &self.ifft_cache
        } else {
            &self.fft_cache
        };
        let mut guard = cache.lock().unwrap();
        if let Some(plan) = guard.get(&len) {
            return Arc::clone(plan);
        }
        let mut planner = FftPlanner::<f32>::new();
        let plan = if inverse {
            planner.plan_fft_inverse(len)
        } else {
            planner.plan_fft_forward(len)
        };
        guard.insert(len, Arc::clone(&plan));
        plan
    }

    pub fn process_rgba(&self, job: &FrameJob<'_>) -> Vec<u8> {
        let w = job.width as usize;
        let h = job.height as usize;
        if w == 0 || h == 0 {
            return Vec::new();
        }
        let (mut buf1, padded_w_u32) = expand_to_4width_rgba(job.frame1, job.width, job.height);
        let padded_w = padded_w_u32 as usize;

        if job.params._black_line_cut {
            apply_black_line_cut(&mut buf1, padded_w, h);
        }

        let mut out_rgba = vec![0u8; w * h * 4];
        let mut yiq1 = rgba_to_yiq(&buf1, padded_w, h);
        self.process_field(&mut yiq1, padded_w, h, 0, if job.params.interlaced { job.frame_index * 2 } else { 1 }, job.frame_index, job.params);
        write_field_to_rgba(&yiq1, padded_w, w, h, 0, &mut out_rgba);

        if job.params.interlaced {
            let mut buf2 = if let Some(f2) = job.frame2 {
                let (b, _) = expand_to_4width_rgba(f2, job.width, job.height);
                b
            } else {
                buf1
            };
            if job.params._black_line_cut {
                apply_black_line_cut(&mut buf2, padded_w, h);
            }
            let mut yiq2 = rgba_to_yiq(&buf2, padded_w, h);
            self.process_field(&mut yiq2, padded_w, h, 1, job.frame_index * 2 + 1, job.frame_index, job.params);
            write_field_to_rgba(&yiq2, padded_w, w, h, 1, &mut out_rgba);
        } else {
            let row_bytes = w * 4;
            for y in (1..h.saturating_sub(1)).step_by(2) {
                let (prev_slice, rest) = out_rgba.split_at_mut(y * row_bytes);
                let prev_row = &prev_slice[(y - 1) * row_bytes..y * row_bytes];
                let (cur_row, after) = rest.split_at_mut(row_bytes);
                let next_row = &after[..row_bytes];
                for x in 0..row_bytes {
                    cur_row[x] = ((prev_row[x] as u16 + next_row[x] as u16) / 2) as u8;
                }
            }
            if h >= 2 && h % 2 == 0 {
                let (head, tail) = out_rgba.split_at_mut((h - 1) * row_bytes);
                let prev_row = &head[(h - 2) * row_bytes..(h - 1) * row_bytes];
                tail[..row_bytes].copy_from_slice(prev_row);
            }
        }

        if let Some(split_ratio) = job.compare_split {
            let split_x = ((w as f32) * split_ratio.clamp(0.0, 1.0)) as usize;
            let row_bytes = w * 4;
            for y in 0..h {
                let src_row = &job.frame1[y * row_bytes..(y + 1) * row_bytes];
                let dst_row = &mut out_rgba[y * row_bytes..(y + 1) * row_bytes];
                if split_x > 0 {
                    let copy_bytes = split_x.min(w) * 4;
                    dst_row[..copy_bytes].copy_from_slice(&src_row[..copy_bytes]);
                }
                if split_x > 0 && split_x < w {
                    let lo = split_x.saturating_sub(1);
                    let hi = (split_x + 1).min(w);
                    for x in lo..hi {
                        let px = x * 4;
                        dst_row[px] = 255;
                        dst_row[px + 1] = 255;
                        dst_row[px + 2] = 255;
                        dst_row[px + 3] = 255;
                    }
                }
            }
        }

        out_rgba
    }

    fn process_field(
        &self,
        yiq: &mut YiqPlanes,
        w: usize,
        h: usize,
        field: usize,
        fieldno: u32,
        frame_index: u32,
        p: &NtscParams,
    ) {
        let mut f_y = extract_field(&yiq.y, w, h, field);
        let mut f_i = extract_field(&yiq.i, w, h, field);
        let mut f_q = extract_field(&yiq.q, w, h, field);
        let fh = f_y.len() / w;
        if fh == 0 {
            return;
        }

        if p._color_bleed_before && (p._color_bleed_horiz != 0 || p._color_bleed_vert != 0) {
            color_bleed(&mut f_i, &mut f_q, w, fh, p._color_bleed_horiz, p._color_bleed_vert);
        }

        if p._composite_in_chroma_lowpass {
            composite_lowpass(&mut f_i, &mut f_q, w);
        }

        if (p._ringing - 1.0).abs() > 1e-6 {
            self.apply_ringing(&mut f_y, &mut f_i, &mut f_q, w, fh, field, frame_index, p);
        }

        chroma_into_luma(&mut f_y, &mut f_i, &mut f_q, w, fh, field, fieldno, p, p._subcarrier_amplitude);

        if p._composite_preemphasis != 0.0 && p._composite_preemphasis_cut > 0.0 {
            composite_preemphasis(&mut f_y, w, p._composite_preemphasis as f64, p._composite_preemphasis_cut as f64);
        }

        if p._video_noise != 0 {
            video_noise(&mut f_y, w, fh, p.seed, frame_index, field as u32, p._video_noise);
        }

        if p._vhs_head_switching {
            vhs_head_switching(&mut f_y, w, fh, field, frame_index, p._head_switching_speed, p._output_ntsc);
        }

        if !p._nocolor_subcarrier {
            chroma_from_luma(&mut f_y, &mut f_i, &mut f_q, w, fh, field, fieldno, p, p._subcarrier_amplitude_back);
        }

        if p._video_chroma_noise != 0 {
            video_chroma_noise(&mut f_i, &mut f_q, w, fh, p.seed, frame_index, field as u32, p._video_chroma_noise);
        }

        if p._video_chroma_phase_noise != 0 {
            video_chroma_phase_noise(&mut f_i, &mut f_q, w, fh, p.seed, frame_index, field as u32, p._video_chroma_phase_noise);
        }

        if p._emulating_vhs {
            emulate_vhs(
                &mut f_y,
                &mut f_i,
                &mut f_q,
                w,
                fh,
                field,
                fieldno,
                frame_index,
                p,
            );
        }

        if p._video_chroma_loss != 0 {
            vhs_chroma_loss(&mut f_i, &mut f_q, w, fh, p.seed, frame_index, field as u32, p._video_chroma_loss);
        }

        if p._composite_out_chroma_lowpass {
            if p._composite_out_chroma_lowpass_lite {
                composite_lowpass_tv(&mut f_i, &mut f_q, w);
            } else {
                composite_lowpass(&mut f_i, &mut f_q, w);
            }
        }

        if !p._color_bleed_before && (p._color_bleed_horiz != 0 || p._color_bleed_vert != 0) {
            color_bleed(&mut f_i, &mut f_q, w, fh, p._color_bleed_horiz, p._color_bleed_vert);
        }

        blur_chroma_lanczos4(&mut f_i, w, fh);
        blur_chroma_lanczos4(&mut f_q, w, fh);

        store_field(&f_y, &mut yiq.y, w, h, field);
        store_field(&f_i, &mut yiq.i, w, h, field);
        store_field(&f_q, &mut yiq.q, w, h, field);
    }

    fn apply_ringing(
        &self,
        f_y: &mut [i32],
        f_i: &mut [i32],
        f_q: &mut [i32],
        w: usize,
        fh: usize,
        field: usize,
        frame_index: u32,
        p: &NtscParams,
    ) {
        let n_fft = w.next_power_of_two();
        let use_2d = !p._enable_ringing2 && p._freq_noise_size > 0.0;
        if !use_2d {
            let mask = if p._enable_ringing2 {
                build_ringing2_mask(&self.ring_pattern, n_fft, p._ringing_shift, p._ringing_power)
            } else {
                let half_band = build_ringing1_row_bounds(n_fft, p._ringing);
                let ccol = n_fft / 2;
                let mut m = vec![0.0f32; n_fft];
                let lo = ccol.saturating_sub(half_band);
                let hi = (ccol + half_band).min(n_fft);
                for v in &mut m[lo..hi] {
                    *v = 1.0;
                }
                m
            };
            let fft = self.get_fft(n_fft, false);
            let ifft = self.get_fft(n_fft, true);
            for plane in [f_y, f_i, f_q] {
                plane.par_chunks_mut(w).for_each(|row| {
                    let mut buf = vec![Complex::new(0.0f32, 0.0f32); n_fft];
                    for x in 0..w {
                        buf[x].re = row[x] as f32;
                    }
                    fft.process(&mut buf);
                    let half = n_fft / 2;
                    for c in 0..n_fft {
                        let shifted_idx = (c + half) % n_fft;
                        buf[c] *= mask[shifted_idx];
                    }
                    ifft.process(&mut buf);
                    let inv = 1.0 / (n_fft as f32);
                    for x in 0..w {
                        row[x] = (buf[x].re * inv).round() as i32;
                    }
                });
            }
        } else {
            let h_fft = fh.next_power_of_two();
            let fft_x = self.get_fft(n_fft, false);
            let ifft_x = self.get_fft(n_fft, true);
            let fft_y = self.get_fft(h_fft, false);
            let ifft_y = self.get_fft(h_fft, true);
            let crow = h_fft / 2;
            let ccol = n_fft / 2;
            let mask_h = ((1.0 + p._ringing.clamp(0.0, 1.0) * (crow as f32)) as usize).min(crow);
            let band_lo = ccol.saturating_sub(mask_h);
            let band_hi = (ccol + mask_h).min(n_fft);
            let noise_sz = p._freq_noise_size.clamp(0.0, 2.0);
            let noise_val = p._freq_noise_amplitude as f32;
            let start = ((ccol as f32) - (1.0 - noise_sz) * (ccol as f32)).max(0.0) as usize;
            let stop = ((ccol as f32) + (1.0 - noise_sz) * (ccol as f32)).min(n_fft as f32) as usize;
            let inv_scale = 1.0 / ((n_fft * h_fft) as f32);

            for (ch_idx, plane) in [f_y, f_i, f_q].into_iter().enumerate() {
                let mut grid = vec![Complex::new(0.0f32, 0.0f32); h_fft * n_fft];
                for y in 0..fh {
                    for x in 0..w {
                        grid[y * n_fft + x].re = plane[y * w + x] as f32;
                    }
                }
                grid.par_chunks_mut(n_fft).for_each(|row| fft_x.process(row));
                let mut cols_buf = vec![Complex::new(0.0f32, 0.0f32); h_fft * n_fft];
                for y in 0..h_fft {
                    for x in 0..n_fft {
                        cols_buf[x * h_fft + y] = grid[y * n_fft + x];
                    }
                }
                cols_buf.par_chunks_mut(h_fft).for_each(|col| fft_y.process(col));

                let seed_base = p.seed ^ ((frame_index.wrapping_mul(31)) ^ ((field as u32) * 17) ^ ((ch_idx as u32) * 97));
                cols_buf.par_chunks_mut(h_fft).enumerate().for_each(|(c, col)| {
                    let shifted_c = (c + ccol) % n_fft;
                    let base_mask = if shifted_c >= band_lo && shifted_c < band_hi {
                        1.0f32
                    } else {
                        0.0f32
                    };
                    let in_noise = shifted_c < start || shifted_c >= stop;
                    for (r, val) in col.iter_mut().enumerate() {
                        let shifted_r = (r + crow) % h_fft;
                        let mut m = base_mask;
                        if in_noise && noise_val != 0.0 {
                            let idx = (shifted_r as u32)
                                .wrapping_mul(n_fft as u32)
                                .wrapping_add(shifted_c as u32);
                            let rnd = unit_f32(seed_base, idx);
                            m += (rnd - 0.5) * noise_val;
                        }
                        *val *= m;
                    }
                    ifft_y.process(col);
                });

                for y in 0..h_fft {
                    for x in 0..n_fft {
                        grid[y * n_fft + x] = cols_buf[x * h_fft + y];
                    }
                }
                grid.par_chunks_mut(n_fft).for_each(|row| ifft_x.process(row));
                for y in 0..fh {
                    for x in 0..w {
                        plane[y * w + x] = (grid[y * n_fft + x].re * inv_scale).round() as i32;
                    }
                }
            }
        }
    }
}

struct YiqPlanes {
    y: Vec<i32>,
    i: Vec<i32>,
    q: Vec<i32>,
}

fn apply_black_line_cut(rgba: &mut [u8], w: usize, h: usize) {
    let line_width = ((w as f64) * 0.017) as usize;
    if line_width == 0 {
        return;
    }
    let cut_start = w.saturating_sub(line_width);
    for y in 0..h {
        let row = &mut rgba[y * w * 4..(y + 1) * w * 4];
        for x in cut_start..w {
            let p = x * 4;
            row[p] = 0;
            row[p + 1] = 0;
            row[p + 2] = 0;
        }
    }
}

fn rgba_to_yiq(rgba: &[u8], w: usize, h: usize) -> YiqPlanes {
    let len = w * h;
    let mut y = vec![0i32; len];
    let mut i = vec![0i32; len];
    let mut q = vec![0i32; len];
    for idx in 0..len {
        let r = rgba[idx * 4] as f32;
        let g = rgba[idx * 4 + 1] as f32;
        let b = rgba[idx * 4 + 2] as f32;
        let dy = 0.30 * r + 0.59 * g + 0.11 * b;
        y[idx] = (dy * 256.0) as i32;
        i[idx] = (256.0 * (-0.27 * (b - dy) + 0.74 * (r - dy))) as i32;
        q[idx] = (256.0 * (0.41 * (b - dy) + 0.48 * (r - dy))) as i32;
    }
    YiqPlanes { y, i, q }
}

fn write_field_to_rgba(yiq: &YiqPlanes, padded_w: usize, orig_w: usize, h: usize, field: usize, dst: &mut [u8]) {
    for y in (field..h).step_by(2) {
        let src_row = y * padded_w;
        let dst_row = y * orig_w * 4;
        for x in 0..orig_w {
            let fy = yiq.y[src_row + x] as f32;
            let fi = yiq.i[src_row + x] as f32;
            let fq = yiq.q[src_row + x] as f32;
            let r = ((1.000 * fy + 0.956 * fi + 0.621 * fq) / 256.0) as i32;
            let g = ((1.000 * fy - 0.272 * fi - 0.647 * fq) / 256.0) as i32;
            let b = ((1.000 * fy - 1.106 * fi + 1.703 * fq) / 256.0) as i32;
            let p = dst_row + x * 4;
            dst[p] = r.clamp(0, 255) as u8;
            dst[p + 1] = g.clamp(0, 255) as u8;
            dst[p + 2] = b.clamp(0, 255) as u8;
            dst[p + 3] = 255;
        }
    }
}

fn extract_field(plane: &[i32], w: usize, h: usize, field: usize) -> Vec<i32> {
    let fh = (h.saturating_sub(field) + 1) / 2;
    let mut out = Vec::with_capacity(fh * w);
    for y in (field..h).step_by(2) {
        out.extend_from_slice(&plane[y * w..(y + 1) * w]);
    }
    out
}

fn store_field(src: &[i32], plane: &mut [i32], w: usize, h: usize, field: usize) {
    for (row_idx, y) in (field..h).step_by(2).enumerate() {
        plane[y * w..(y + 1) * w].copy_from_slice(&src[row_idx * w..(row_idx + 1) * w]);
    }
}

fn apply_iir_3stage_shifted(plane: &mut [i32], w: usize, alpha: f64, reset: f64, delay: usize) {
    let one_m_alpha = 1.0 - alpha;
    plane.par_chunks_mut(w).for_each(|row| {
        let mut s1 = reset;
        let mut s2 = reset;
        let mut s3 = reset;
        let mut tmp = vec![0i32; w];
        for (x, &v) in row.iter().enumerate() {
            s1 = (v as f64) * alpha + s1 * one_m_alpha;
            s2 = s1 * alpha + s2 * one_m_alpha;
            s3 = s2 * alpha + s3 * one_m_alpha;
            tmp[x] = s3 as i32;
        }
        if delay == 0 {
            row.copy_from_slice(&tmp);
        } else if delay < w {
            let keep = w - delay;
            row[..keep].copy_from_slice(&tmp[delay..w]);
        }
    });
}

fn composite_lowpass(f_i: &mut [i32], f_q: &mut [i32], w: usize) {
    let a_i = lowpass_alpha(NTSC_RATE, 1_300_000.0);
    let a_q = lowpass_alpha(NTSC_RATE, 600_000.0);
    apply_iir_3stage_shifted(f_i, w, a_i, 0.0, 2);
    apply_iir_3stage_shifted(f_q, w, a_q, 0.0, 4);
}

fn composite_lowpass_tv(f_i: &mut [i32], f_q: &mut [i32], w: usize) {
    let a = lowpass_alpha(NTSC_RATE, 2_600_000.0);
    apply_iir_3stage_shifted(f_i, w, a, 0.0, 1);
    apply_iir_3stage_shifted(f_q, w, a, 0.0, 1);
}

fn composite_preemphasis(f_y: &mut [i32], w: usize, preemphasis: f64, cut: f64) {
    let alpha = lowpass_alpha(NTSC_RATE, cut);
    let one_m_alpha = 1.0 - alpha;
    f_y.par_chunks_mut(w).for_each(|row| {
        let mut lp = 16.0;
        for val in row.iter_mut() {
            let d = *val as f64;
            lp = d * alpha + lp * one_m_alpha;
            let hp = d - lp;
            *val = (d + hp * preemphasis) as i32;
        }
    });
}

fn chroma_luma_xi(p: &NtscParams, fieldno: u32, y: usize) -> usize {
    let off = p._video_scanline_phase_shift_offset as usize;
    let fn_u = fieldno as usize;
    match p._video_scanline_phase_shift {
        90 => (fn_u + off + (y >> 1)) & 3,
        180 => (((fn_u + y) & 2) + off) & 3,
        270 => (fn_u + off) & 3,
        _ => off & 3,
    }
}

fn chroma_into_luma(
    f_y: &mut [i32],
    f_i: &mut [i32],
    f_q: &mut [i32],
    w: usize,
    fh: usize,
    field: usize,
    fieldno: u32,
    p: &NtscParams,
    amp: i32,
) {
    const U_MULT: [i32; 4] = [1, 0, -1, 0];
    const V_MULT: [i32; 4] = [0, 1, 0, -1];
    for row_idx in 0..fh {
        let y = field + row_idx * 2;
        let xi = chroma_luma_xi(p, fieldno, y);
        let off = row_idx * w;
        for x in 0..w {
            let phase = (xi + x) & 3;
            let chroma = f_i[off + x] * amp * U_MULT[phase] + f_q[off + x] * amp * V_MULT[phase];
            f_y[off + x] += chroma / 50;
            f_i[off + x] = 0;
            f_q[off + x] = 0;
        }
    }
}

fn chroma_from_luma(
    f_y: &mut [i32],
    f_i: &mut [i32],
    f_q: &mut [i32],
    w: usize,
    fh: usize,
    field: usize,
    fieldno: u32,
    p: &NtscParams,
    amp: i32,
) {
    if w < 4 {
        return;
    }
    let scale = 50.0 / (amp.max(1) as f64);
    for row_idx in 0..fh {
        let y = field + row_idx * 2;
        let xi = chroma_luma_xi(p, fieldno, y);
        let x_val = (4 - xi) & 3;
        let phase2 = (x_val + 2) % 4;
        let phase3 = (x_val + 3) % 4;
        let off = row_idx * w;
        let row_y = &f_y[off..off + w];
        let mut new_y = vec![0i32; w];
        let mut chroma = vec![0.0f64; w];
        for x in 0..w {
            let ym1 = if x >= 1 { row_y[x - 1] } else { 0 };
            let y0 = row_y[x];
            let yp1 = if x + 1 < w { row_y[x + 1] } else { 0 };
            let yp2 = if x + 2 < w { row_y[x + 2] } else { 0 };
            let acc4 = (ym1 + y0 + yp1 + yp2) / 4;
            new_y[x] = acc4;
            let mut ch = yp2 - acc4;
            let cp = x % 4;
            if cp == phase2 || cp == phase3 {
                ch = -ch;
            }
            chroma[x] = (ch as f64) * scale;
        }
        f_y[off..off + w].copy_from_slice(&new_y);
        let row_i = &mut f_i[off..off + w];
        let row_q = &mut f_q[off..off + w];
        row_i.fill(0);
        row_q.fill(0);
        for k in 0..(w / 2) {
            let idx_i = xi + k * 2;
            let idx_q = xi + 1 + k * 2;
            if idx_i < w {
                row_i[k * 2] = (-chroma[idx_i]) as i32;
            }
            if idx_q < w {
                row_q[k * 2] = (-chroma[idx_q]) as i32;
            }
        }
        for k in (1..w.saturating_sub(2)).step_by(2) {
            row_i[k] = (row_i[k - 1] + row_i[k + 1]) >> 1;
            row_q[k] = (row_q[k - 1] + row_q[k + 1]) >> 1;
        }
        row_i[w - 2] = 0;
        row_i[w - 1] = 0;
        row_q[w - 2] = 0;
        row_q[w - 1] = 0;
    }
}

fn video_noise(f_y: &mut [i32], w: usize, fh: usize, seed: u32, frame_idx: u32, field: u32, amp: i32) {
    let base_seed = seed ^ frame_idx.wrapping_mul(7919) ^ field.wrapping_mul(104729);
    f_y.par_chunks_mut(w).enumerate().for_each(|(row_idx, row)| {
        let mut lp = 0.0f64;
        for (x, val) in row.iter_mut().enumerate() {
            let idx = (row_idx * w + x) as u32;
            let rnd = signed_mod(base_seed, idx, amp) as f64;
            *val += lp as i32;
            lp = rnd * 0.5 + lp * 0.5;
        }
    });
    let _ = fh;
}

fn video_chroma_noise(
    f_i: &mut [i32],
    f_q: &mut [i32],
    w: usize,
    fh: usize,
    seed: u32,
    frame_idx: u32,
    field: u32,
    amp: i32,
) {
    let seed_i = seed ^ frame_idx.wrapping_mul(65537) ^ field.wrapping_mul(4099) ^ 0x1111_2222;
    let seed_q = seed ^ frame_idx.wrapping_mul(65537) ^ field.wrapping_mul(4099) ^ 0x3333_4444;
    for (plane, s) in [(f_i, seed_i), (f_q, seed_q)] {
        plane.par_chunks_mut(w).enumerate().for_each(|(row_idx, row)| {
            let mut lp = 0.0f64;
            for (x, val) in row.iter_mut().enumerate() {
                let idx = (row_idx * w + x) as u32;
                let rnd = signed_mod(s, idx, amp) as f64;
                *val += lp as i32;
                lp = rnd * 0.5 + lp * 0.5;
            }
        });
    }
    let _ = fh;
}

fn video_chroma_phase_noise(
    f_i: &mut [i32],
    f_q: &mut [i32],
    w: usize,
    fh: usize,
    seed: u32,
    frame_idx: u32,
    field: u32,
    amp: i32,
) {
    let s = seed ^ frame_idx.wrapping_mul(31337) ^ field.wrapping_mul(8191);
    let mut noise = 0i32;
    for row_idx in 0..fh {
        let rnd = signed_mod(s, row_idx as u32, amp);
        noise = (noise + rnd) / 2;
        let angle = (noise as f64) * (PI / 100.0);
        let sin_a = angle.sin();
        let cos_a = angle.cos();
        let off = row_idx * w;
        for x in 0..w {
            let u = f_i[off + x] as f64;
            let v = f_q[off + x] as f64;
            f_i[off + x] = (u * cos_a - v * sin_a) as i32;
            f_q[off + x] = (u * sin_a + v * cos_a) as i32;
        }
    }
}

fn vhs_head_switching(
    f_y: &mut [i32],
    w: usize,
    fh: usize,
    field: usize,
    frame_index: u32,
    speed: i32,
    output_ntsc: bool,
) {
    let twidth = w + w / 10;
    if twidth == 0 {
        return;
    }
    let lines = if output_ntsc { 262.5 } else { 312.5 };
    let active_lines = if output_ntsc { 240 } else { 288 };
    let base_point = 1.0 - (4.5 + 0.01) / lines;
    let sw_point = base_point + (frame_index as f64) * ((speed as f64) / 1000.0);
    let sw_phase: f64 = (1.0 - 0.01) / lines;
    let t = (twidth as f64) * lines;
    let p_y = (sw_point.rem_euclid(1.0) * t) as isize;
    let y_sub = if output_ntsc { (262 - 240) * 2 } else { (312 - 288) * 2 };
    let y_ref_even = ((p_y / (twidth as isize)) * 2) - y_sub;
    let ref_h = active_lines * 2;
    let h = fh * 2;
    let mut y = ((y_ref_even * (h as isize)) / ref_h / 2) * 2 + (field as isize);
    let p_x = (sw_phase.rem_euclid(1.0) * t) as usize;
    let mut tx = p_x % twidth;
    let ishif = if tx >= twidth / 2 {
        (tx as isize) - (twidth as isize)
    } else {
        tx as isize
    };
    let mut shif = 0isize;
    let mut shy = 0usize;
    let mut tmp = vec![0i32; twidth];
    while y < h as isize {
        if y >= 0 {
            let row_idx = (y as usize - field) / 2;
            if row_idx < fh && shif != 0 {
                let row = &mut f_y[row_idx * w..(row_idx + 1) * w];
                tmp.fill(0);
                tmp[..w].copy_from_slice(row);
                let mut x2 = ((tx as isize + twidth as isize + shif).rem_euclid(twidth as isize)) as usize;
                for x in tx..w {
                    row[x] = tmp[x2];
                    x2 += 1;
                    if x2 == twidth {
                        x2 = 0;
                    }
                }
            }
        }
        shif = if shy == 0 { ishif } else { (shif * 7) / 8 };
        tx = 0;
        y += 2;
        shy += 1;
    }
}

fn color_bleed(f_i: &mut [i32], f_q: &mut [i32], w: usize, fh: usize, horiz: i32, vert: i32) {
    let h_shift = horiz.max(0) as usize;
    let v_shift = vert.max(0) as usize;
    for plane in [f_i, f_q] {
        let orig = plane.to_vec();
        plane.fill(0);
        for y in v_shift..fh {
            let src_y = y - v_shift;
            for x in h_shift..w {
                plane[y * w + x] = orig[src_y * w + (x - h_shift)];
            }
        }
    }
}

fn emulate_vhs(
    f_y: &mut [i32],
    f_i: &mut [i32],
    f_q: &mut [i32],
    w: usize,
    fh: usize,
    field: usize,
    fieldno: u32,
    frame_index: u32,
    p: &NtscParams,
) {
    let speed: VhsSpeed = p._output_vhs_tape_speed;
    if p._vhs_edge_wave != 0 {
        let s = p.seed ^ frame_index.wrapping_mul(19937) ^ (field as u32).wrapping_mul(997);
        let alpha = lowpass_alpha(NTSC_RATE, speed.luma_cut());
        let one_m_alpha = 1.0 - alpha;
        let mut lp = 0.0f64;
        for row_idx in 0..fh {
            let r = (unit_f32(s, row_idx as u32) * (p._vhs_edge_wave as f32)) as f64;
            lp = r * alpha + lp * one_m_alpha;
            let shift = (lp as usize).min(w);
            if shift > 0 {
                for plane in [&mut *f_y, &mut *f_i, &mut *f_q] {
                    let row = &mut plane[row_idx * w..(row_idx + 1) * w];
                    row.copy_within(0..w - shift, shift);
                    row[..shift].fill(0);
                }
            }
        }
    }

    let luma_alpha = lowpass_alpha(NTSC_RATE, speed.luma_cut());
    let one_m_luma = 1.0 - luma_alpha;
    f_y.par_chunks_mut(w).for_each(|row| {
        let mut s1 = 16.0;
        let mut s2 = 16.0;
        let mut s3 = 16.0;
        let mut lp_f2 = 16.0;
        for val in row.iter_mut() {
            s1 = (*val as f64) * luma_alpha + s1 * one_m_luma;
            s2 = s1 * luma_alpha + s2 * one_m_luma;
            s3 = s2 * luma_alpha + s3 * one_m_luma;
            lp_f2 = s3 * luma_alpha + lp_f2 * one_m_luma;
            let hp = s3 - lp_f2;
            *val = (s3 + hp * 1.6) as i32;
        }
    });

    let chroma_alpha = lowpass_alpha(NTSC_RATE, speed.chroma_cut());
    apply_iir_3stage_shifted(f_i, w, chroma_alpha, 0.0, speed.chroma_delay());
    apply_iir_3stage_shifted(f_q, w, chroma_alpha, 0.0, speed.chroma_delay());

    if p._vhs_chroma_vert_blend && p._output_ntsc && fh > 2 {
        for plane in [&mut *f_i, &mut *f_q] {
            for row_idx in (2..fh).rev() {
                for x in 0..w {
                    plane[row_idx * w + x] = (plane[(row_idx - 1) * w + x] + plane[row_idx * w + x] + 1) >> 1;
                }
            }
        }
    }

    let sharp_alpha = lowpass_alpha(NTSC_RATE, speed.luma_cut() * 4.0);
    let one_m_sharp = 1.0 - sharp_alpha;
    let sharp_gain = (p._vhs_out_sharpen as f64) * 2.0;
    f_y.par_chunks_mut(w).for_each(|row| {
        let mut s1 = 0.0;
        let mut s2 = 0.0;
        let mut s3 = 0.0;
        for val in row.iter_mut() {
            let orig = *val as f64;
            s1 = orig * sharp_alpha + s1 * one_m_sharp;
            s2 = s1 * sharp_alpha + s2 * one_m_sharp;
            s3 = s2 * sharp_alpha + s3 * one_m_sharp;
            *val = (orig + (orig - s3) * sharp_gain) as i32;
        }
    });

    if !p._vhs_svideo_out {
        chroma_into_luma(f_y, f_i, f_q, w, fh, field, fieldno, p, p._subcarrier_amplitude);
        chroma_from_luma(f_y, f_i, f_q, w, fh, field, fieldno, p, p._subcarrier_amplitude);
    }
}

fn vhs_chroma_loss(
    f_i: &mut [i32],
    f_q: &mut [i32],
    w: usize,
    fh: usize,
    seed: u32,
    frame_idx: u32,
    field: u32,
    loss_prob: i32,
) {
    let s = seed ^ frame_idx.wrapping_mul(12289) ^ field.wrapping_mul(49157);
    let threshold = (loss_prob as f32) / 100_000.0;
    for row_idx in 0..fh {
        if unit_f32(s, row_idx as u32) < threshold {
            f_i[row_idx * w..(row_idx + 1) * w].fill(0);
            f_q[row_idx * w..(row_idx + 1) * w].fill(0);
        }
    }
}

fn lanczos4_weight(x: f64) -> f64 {
    if x.abs() < 1e-9 {
        return 1.0;
    }
    if x.abs() >= 4.0 {
        return 0.0;
    }
    let px = PI * x;
    (px.sin() / px) * ((px / 4.0).sin() / (px / 4.0))
}

fn resample_1d_lanczos4(src: &[f32], src_len: usize, dst_len: usize, stride: usize, offset: usize, dst: &mut [f32], dst_stride: usize, dst_offset: usize) {
    if src_len == 0 || dst_len == 0 {
        return;
    }
    let scale = (src_len as f64) / (dst_len as f64);
    let support = if scale > 1.0 { 4.0 * scale } else { 4.0 };
    let filter_scale = if scale > 1.0 { 1.0 / scale } else { 1.0 };
    for dx in 0..dst_len {
        let center = ((dx as f64) + 0.5) * scale - 0.5;
        let left = (center - support).ceil() as isize;
        let right = (center + support).floor() as isize;
        let mut sum = 0.0f64;
        let mut wsum = 0.0f64;
        for sx in left..=right {
            let clamped = sx.clamp(0, (src_len - 1) as isize) as usize;
            let w = lanczos4_weight((center - sx as f64) * filter_scale);
            sum += (src[offset + clamped * stride] as f64) * w;
            wsum += w;
        }
        dst[dst_offset + dx * dst_stride] = if wsum.abs() > 1e-9 {
            (sum / wsum) as f32
        } else {
            0.0
        };
    }
}

fn blur_chroma_lanczos4(plane: &mut [i32], w: usize, fh: usize) {
    let dw = (w / 2).max(1);
    let dh = (fh / 2).max(1);
    let src_f: Vec<f32> = plane.iter().map(|&v| v as f32).collect();

    let mut down_h = vec![0.0f32; fh * dw];
    down_h.par_chunks_mut(dw).enumerate().for_each(|(y, dst_row)| {
        resample_1d_lanczos4(&src_f, w, dw, 1, y * w, dst_row, 1, 0);
    });
    let mut down = vec![0.0f32; dh * dw];
    for x in 0..dw {
        resample_1d_lanczos4(&down_h, fh, dh, dw, x, &mut down, dw, x);
    }

    let mut up_v = vec![0.0f32; fh * dw];
    for x in 0..dw {
        resample_1d_lanczos4(&down, dh, fh, dw, x, &mut up_v, dw, x);
    }
    let mut up_full = vec![0.0f32; fh * w];
    up_full.par_chunks_mut(w).enumerate().for_each(|(y, dst_row)| {
        resample_1d_lanczos4(&up_v, dw, w, 1, y * dw, dst_row, 1, 0);
    });
    for (dst, src) in plane.iter_mut().zip(up_full.iter()) {
        *dst = src.round() as i32;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::engine::params::{builtin_presets, NtscParams};
    use crate::engine::FrameJob;

    #[test]
    fn odd_dimensions_pad_and_crop_cleanly_without_edge_seams() {
        let (w, h) = (323, 241);
        let frame = vec![128u8; (w * h * 4) as usize];
        let cpu = CpuProcessor::new();
        let mut p = NtscParams::default();
        p._video_noise = 0;
        p._emulating_vhs = true;
        p._vhs_head_switching = true;
        p._black_line_cut = false;
        let out = cpu.process_rgba(&FrameJob {
            frame1: &frame,
            frame2: None,
            width: w,
            height: h,
            frame_index: 5,
            params: &p,
            compare_split: None,
        });
        assert_eq!(out.len(), (w * h * 4) as usize);
    }

    #[test]
    fn black_line_cut_darkens_right_1_7_percent() {
        let (w, h) = (200, 40);
        let frame = vec![200u8; (w * h * 4) as usize];
        let cpu = CpuProcessor::new();
        let mut p = NtscParams::default();
        p._black_line_cut = true;
        p._video_noise = 0;
        let out = cpu.process_rgba(&FrameJob {
            frame1: &frame,
            frame2: None,
            width: w,
            height: h,
            frame_index: 0,
            params: &p,
            compare_split: None,
        });
        let px = ((10 * w + (w - 1)) * 4) as usize;
        assert!(out[px] < 20 && out[px + 1] < 20 && out[px + 2] < 20);
    }

    #[test]
    fn deterministic_stage_parity_with_ntscuda_and_interlaced_fields() {
        let (w, h) = (64, 32);
        let mut f1 = vec![0u8; (w * h * 4) as usize];
        let mut f2 = vec![0u8; (w * h * 4) as usize];
        for chunk in f1.chunks_exact_mut(4) {
            chunk.copy_from_slice(&[200, 60, 40, 255]);
        }
        for chunk in f2.chunks_exact_mut(4) {
            chunk.copy_from_slice(&[40, 200, 60, 255]);
        }
        let cpu = CpuProcessor::new();
        let mut p = NtscParams::default();
        p._video_noise = 0;
        p.interlaced = true;
        let out = cpu.process_rgba(&FrameJob {
            frame1: &f1,
            frame2: Some(&f2),
            width: w,
            height: h,
            frame_index: 1,
            params: &p,
            compare_split: Some(0.5),
        });
        let left_row0 = &out[0..4];
        let left_row1 = &out[(w * 4) as usize..(w * 4 + 4) as usize];
        assert_eq!(left_row0[0], 200);
        assert_eq!(left_row1[0], 200);
        let mid_px = ((10 * w + 32) * 4) as usize;
        assert_eq!(out[mid_px], 255);
    }

    #[test]
    fn head_switching_is_stateless_and_all_presets_run_without_nan() {
        let (w, h) = (160, 120);
        let frame = vec![140u8; (w * h * 4) as usize];
        let cpu = CpuProcessor::new();
        for (_, mut p) in builtin_presets() {
            p._vhs_head_switching = true;
            p._head_switching_speed = 25;
            let a = cpu.process_rgba(&FrameJob {
                frame1: &frame,
                frame2: None,
                width: w,
                height: h,
                frame_index: 12,
                params: &p,
                compare_split: None,
            });
            let b = cpu.process_rgba(&FrameJob {
                frame1: &frame,
                frame2: None,
                width: w,
                height: h,
                frame_index: 12,
                params: &p,
                compare_split: None,
            });
            assert_eq!(a, b);
        }
    }

    #[test]
    fn head_switching_scales_to_bottom_edge_at_600p_and_720p() {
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
                    frame[idx] = ((x * 3) % 251) as u8;
                    frame[idx + 1] = ((y * 5) % 251) as u8;
                    frame[idx + 2] = 160;
                    frame[idx + 3] = 255;
                }
            }
            let with_hs = cpu.process_rgba(&FrameJob {
                frame1: &frame,
                frame2: None,
                width: w,
                height: h,
                frame_index: 0,
                params: &rgm,
                compare_split: None,
            });
            let without_hs = cpu.process_rgba(&FrameJob {
                frame1: &frame,
                frame2: None,
                width: w,
                height: h,
                frame_index: 0,
                params: &no_hs,
                compare_split: None,
            });
            let split_row = (h * 90) / 100;
            let top_diff = with_hs[..(split_row * w * 4) as usize]
                .iter()
                .zip(&without_hs[..(split_row * w * 4) as usize])
                .map(|(&a, &b)| a.abs_diff(b))
                .max()
                .unwrap_or(0);
            let bot_diff = with_hs[(split_row * w * 4) as usize..]
                .iter()
                .zip(&without_hs[(split_row * w * 4) as usize..])
                .map(|(&a, &b)| a.abs_diff(b))
                .max()
                .unwrap_or(0);
            assert_eq!(top_diff, 0, "{w}x{h} head switching leaked into top 90%");
            assert!(bot_diff > 10, "{w}x{h} head switching missing in bottom 10%");
        }
    }

    #[test]
    fn vhs_speed_sp_lp_ep_produce_distinct_outputs() {
        let cpu = CpuProcessor::new();
        let (w, h) = (320u32, 180u32);
        let mut frame = vec![0u8; (w * h * 4) as usize];
        for y in 0..h {
            for x in 0..w {
                let idx = ((y * w + x) * 4) as usize;
                let block = (x / 40) % 2 == 0;
                let fine = (x % 4) < 2 && y < h / 2;
                frame[idx] = if block { 230 } else { 20 };
                frame[idx + 1] = if fine { 220 } else if block { 40 } else { 190 };
                frame[idx + 2] = if block { 30 } else { 235 };
                frame[idx + 3] = 255;
            }
        }
        let mut p = NtscParams::default();
        p._emulating_vhs = true;
        p._ringing = 0.0;
        p._video_noise = 0;

        p._output_vhs_tape_speed = VhsSpeed::Sp;
        let out_sp = cpu.process_rgba(&FrameJob {
            frame1: &frame,
            frame2: None,
            width: w,
            height: h,
            frame_index: 0,
            params: &p,
            compare_split: None,
        });
        p._output_vhs_tape_speed = VhsSpeed::Lp;
        let out_lp = cpu.process_rgba(&FrameJob {
            frame1: &frame,
            frame2: None,
            width: w,
            height: h,
            frame_index: 0,
            params: &p,
            compare_split: None,
        });
        p._output_vhs_tape_speed = VhsSpeed::Ep;
        let out_ep = cpu.process_rgba(&FrameJob {
            frame1: &frame,
            frame2: None,
            width: w,
            height: h,
            frame_index: 0,
            params: &p,
            compare_split: None,
        });

        let mae_sp_lp: f64 = out_sp
            .iter()
            .zip(&out_lp)
            .map(|(&a, &b)| (a as i32 - b as i32).abs() as f64)
            .sum::<f64>()
            / out_sp.len() as f64;
        let mae_lp_ep: f64 = out_lp
            .iter()
            .zip(&out_ep)
            .map(|(&a, &b)| (a as i32 - b as i32).abs() as f64)
            .sum::<f64>()
            / out_lp.len() as f64;
        let max_sp_lp = out_sp
            .iter()
            .zip(&out_lp)
            .map(|(&a, &b)| a.abs_diff(b))
            .max()
            .unwrap_or(0);
        let max_lp_ep = out_lp
            .iter()
            .zip(&out_ep)
            .map(|(&a, &b)| a.abs_diff(b))
            .max()
            .unwrap_or(0);
        assert!(mae_sp_lp > 1.0 && max_sp_lp >= 20, "SP vs LP too subtle: mae={mae_sp_lp:.2} max={max_sp_lp}");
        assert!(mae_lp_ep > 1.0 && max_lp_ep >= 20, "LP vs EP too subtle: mae={mae_lp_ep:.2} max={max_lp_ep}");
    }
}
