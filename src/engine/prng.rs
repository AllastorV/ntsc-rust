pub fn hash_u32(mut x: u32) -> u32 {
    x ^= x >> 16;
    x = x.wrapping_mul(0x7FEB_352D);
    x ^= x >> 15;
    x = x.wrapping_mul(0x846C_A68B);
    x ^= x >> 16;
    x
}

pub fn unit_f32(seed: u32, idx: u32) -> f32 {
    let h = hash_u32(seed.wrapping_add(idx.wrapping_mul(0x9E37_79B9)));
    ((h >> 8) as f32) / 16_777_216.0
}

pub fn signed_mod(seed: u32, idx: u32, bound: i32) -> i32 {
    if bound <= 0 {
        return 0;
    }
    let span = (bound as u32) * 2 + 1;
    let h = hash_u32(seed.wrapping_add(idx.wrapping_mul(0x9E37_79B9)));
    (h % span) as i32 - bound
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn prng_is_deterministic_and_bounded() {
        assert_eq!(hash_u32(42), hash_u32(42));
        for i in 0..500 {
            let v = signed_mod(1337, i, 50);
            assert!((-50..=50).contains(&v));
            let u = unit_f32(1337, i);
            assert!((0.0..1.0).contains(&u));
        }
    }
}
