static RAW_RING_PATTERN: &[u8] = include_bytes!("../../assets/ringPattern.npy");

pub fn load_ring_pattern() -> Vec<f32> {
    if RAW_RING_PATTERN.len() < 12 || &RAW_RING_PATTERN[0..6] != b"\x93NUMPY" {
        return vec![1.0; 720];
    }
    let major = RAW_RING_PATTERN[6];
    let (header_len, prefix) = if major == 1 {
        let len = u16::from_le_bytes([RAW_RING_PATTERN[8], RAW_RING_PATTERN[9]]) as usize;
        (len, 10usize)
    } else {
        let len = u32::from_le_bytes([
            RAW_RING_PATTERN[8],
            RAW_RING_PATTERN[9],
            RAW_RING_PATTERN[10],
            RAW_RING_PATTERN[11],
        ]) as usize;
        (len, 12usize)
    };
    let data_start = (prefix + header_len).min(RAW_RING_PATTERN.len());
    RAW_RING_PATTERN[data_start..]
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect()
}

pub fn build_ringing2_mask(pattern: &[f32], cols: usize, shift: f32, power: i32) -> Vec<f32> {
    if cols == 0 || pattern.is_empty() {
        return vec![1.0; cols];
    }
    let scalecols = ((cols as f64) * (1.0 + shift.max(0.0) as f64)).round().max(cols as f64) as usize;
    let mut resized = Vec::with_capacity(scalecols);
    let src_len = pattern.len();
    for x in 0..scalecols {
        let pos = if scalecols <= 1 {
            0.0
        } else {
            (x as f64) * ((src_len - 1) as f64) / ((scalecols - 1) as f64)
        };
        let i0 = (pos.floor() as usize).min(src_len - 1);
        let i1 = (i0 + 1).min(src_len - 1);
        let t = (pos - i0 as f64) as f32;
        resized.push(pattern[i0] * (1.0 - t) + pattern[i1] * t);
    }
    let start = (scalecols / 2).saturating_sub(cols / 2);
    let end = (start + cols).min(resized.len());
    let mut out = vec![1.0f32; cols];
    let p = power.max(0) as f32;
    for (idx, dst) in out.iter_mut().enumerate() {
        let src_idx = start + idx;
        let v = if src_idx < end { resized[src_idx] } else { 1.0 };
        *dst = v.max(0.0).powf(p);
    }
    out
}

pub fn build_ringing1_row_bounds(cols: usize, alpha: f32) -> usize {
    let half = cols / 2;
    let h = (1.0 + alpha.clamp(0.0, 1.0) * (half as f32)) as usize;
    h.min(half)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn loads_embedded_ring_pattern_720_samples() {
        let pat = load_ring_pattern();
        assert_eq!(pat.len(), 720);
        assert!(pat.iter().all(|v| v.is_finite()));
    }
}
