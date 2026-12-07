//! Small, fast, seedable random number generator (PCG32).
//!
//! Every pixel sample gets its own stream, so renders are reproducible no
//! matter how the work is spread over threads.

use crate::vec::Vec3;

#[derive(Clone, Copy, Debug)]
pub struct Rng {
    state: u64,
    inc: u64,
}

impl Rng {
    /// `init_state` picks the sequence, `init_seq` the stream inside it.
    pub fn new(init_state: u64, init_seq: u64) -> Self {
        let mut r = Rng {
            state: 0,
            inc: (init_seq << 1) | 1,
        };
        r.next_u32();
        r.state = r.state.wrapping_add(init_state);
        r.next_u32();
        r
    }

    #[inline(always)]
    pub fn next_u32(&mut self) -> u32 {
        let old = self.state;
        self.state = old
            .wrapping_mul(6364136223846793005)
            .wrapping_add(self.inc);
        let xorshifted = (((old >> 18) ^ old) >> 27) as u32;
        let rot = (old >> 59) as u32;
        xorshifted.rotate_right(rot)
    }

    /// Uniform in `[0, 1)`.
    #[inline(always)]
    pub fn next_f32(&mut self) -> f32 {
        (self.next_u32() >> 8) as f32 * (1.0 / 16_777_216.0)
    }

    /// Uniform in `[lo, hi)`.
    #[inline(always)]
    pub fn range(&mut self, lo: f32, hi: f32) -> f32 {
        lo + (hi - lo) * self.next_f32()
    }

    /// Uniform integer in `[0, n)`. Returns 0 when `n == 0`.
    #[inline(always)]
    pub fn next_usize(&mut self, n: usize) -> usize {
        if n == 0 {
            return 0;
        }
        // Unbiased enough for our purposes and avoids a 64-bit multiply.
        (((self.next_u32() as u64) * (n as u64)) >> 32) as usize
    }

    /// Uniform point in the unit disk.
    #[inline]
    pub fn in_unit_disk(&mut self) -> (f32, f32) {
        loop {
            let x = self.range(-1.0, 1.0);
            let y = self.range(-1.0, 1.0);
            if x * x + y * y < 1.0 {
                return (x, y);
            }
        }
    }

    /// Uniform direction on the unit sphere.
    #[inline]
    pub fn unit_vector(&mut self) -> Vec3 {
        let z = self.range(-1.0, 1.0);
        let phi = self.range(0.0, std::f32::consts::TAU);
        let r = (1.0 - z * z).max(0.0).sqrt();
        Vec3::new(r * phi.cos(), r * phi.sin(), z)
    }

    /// Cosine-weighted direction around `n` (which must be unit length).
    #[inline]
    pub fn cosine_hemisphere(&mut self, n: Vec3) -> Vec3 {
        let (t, b) = n.orthonormal_basis();
        let r = self.next_f32().sqrt();
        let phi = self.range(0.0, std::f32::consts::TAU);
        let x = r * phi.cos();
        let y = r * phi.sin();
        let z = (1.0 - x * x - y * y).max(0.0).sqrt();
        (t * x + b * y + n * z).normalize()
    }
}

/// Integer hash used to derive per-sample seeds.
#[inline(always)]
pub fn hash_u64(mut x: u64) -> u64 {
    x ^= x >> 33;
    x = x.wrapping_mul(0xff51afd7ed558ccd);
    x ^= x >> 33;
    x = x.wrapping_mul(0xc4ceb9fe1a85ec53);
    x ^= x >> 33;
    x
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn deterministic_and_uniform() {
        let mut a = Rng::new(1, 2);
        let mut b = Rng::new(1, 2);
        let mut c = Rng::new(1, 3);
        let mut sum = 0.0;
        let n = 10_000;
        for _ in 0..n {
            let v = a.next_f32();
            assert_eq!(v, b.next_f32());
            assert!(v >= 0.0 && v < 1.0);
            sum += v;
        }
        // Different streams must differ.
        assert_ne!(a.next_u32(), c.next_u32());
        // Mean of uniform [0,1) is 0.5.
        assert!((sum / n as f32 - 0.5).abs() < 0.02);
    }

    #[test]
    fn cosine_distribution() {
        let mut r = Rng::new(7, 7);
        let n = Vec3::new(0.0, 0.2, 1.0).normalize();
        let mut avg = Vec3::ZERO;
        let count = 20_000;
        for _ in 0..count {
            let d = r.cosine_hemisphere(n);
            assert!(d.dot(n) > 0.0);
            assert!((d.length() - 1.0).abs() < 1e-4);
            avg += d;
        }
        // E[cosine-weighted direction] = 2/3 * n
        avg = avg / count as f32;
        assert!((avg - n * (2.0 / 3.0)).length() < 0.02);
    }

    #[test]
    fn usize_in_range() {
        let mut r = Rng::new(3, 3);
        for _ in 0..1000 {
            assert!(r.next_usize(7) < 7);
        }
        assert_eq!(r.next_usize(0), 0);
    }
}
