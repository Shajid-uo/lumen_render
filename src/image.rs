//! Linear HDR image buffer, tone mapping and PNG output.

use png::{BitDepth, ColorType, Encoder};
use std::fs::File;
use std::io::BufWriter;

use crate::vec::Color;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Tonemap {
    /// No curve; values above 1 are clipped.
    Linear,
    /// Per-channel `x / (1 + x)`.
    Reinhard,
    /// Narkowicz's ACES filmic approximation.
    Aces,
}

impl Tonemap {
    pub fn parse(name: &str) -> Option<Tonemap> {
        match name.to_ascii_lowercase().as_str() {
            "linear" | "none" => Some(Tonemap::Linear),
            "reinhard" => Some(Tonemap::Reinhard),
            "aces" | "filmic" => Some(Tonemap::Aces),
            _ => None,
        }
    }

    pub fn apply(&self, c: Color) -> Color {
        match *self {
            Tonemap::Linear => c,
            Tonemap::Reinhard => c * (1.0 / (1.0 + c.max_component().max(0.0))),
            Tonemap::Aces => {
                let f = |x: f32| {
                    let x = x.max(0.0);
                    ((x * (2.51 * x + 0.03)) / (x * (2.43 * x + 0.59) + 0.14)).clamp(0.0, 1.0)
                };
                Color::new(f(c.x), f(c.y), f(c.z))
            }
        }
    }
}

#[inline]
fn linear_to_srgb(x: f32) -> f32 {
    if x <= 0.003_130_8 {
        12.92 * x
    } else {
        1.055 * x.powf(1.0 / 2.4) - 0.055
    }
}

/// Cheap per-pixel noise used to dither away banding in 8-bit output.
#[inline]
fn dither(x: usize, y: usize, c: usize) -> f32 {
    let mut h = (x as u64)
        .wrapping_mul(0x9E37_79B9_7F4A_7C15)
        .wrapping_add((y as u64).wrapping_mul(0xC2B2_AE3D_27D4_EB4F))
        .wrapping_add((c as u64).wrapping_mul(0x1656_67B1_9E37_79F9));
    h ^= h >> 33;
    h = h.wrapping_mul(0xff51_afd7_ed55_8ccd);
    h ^= h >> 33;
    ((h >> 40) as f32 / 16_777_216.0) - 0.5
}

/// Image of linear radiance, one `Color` per pixel, row-major from the top.
#[derive(Clone, Debug)]
pub struct Image {
    pub width: usize,
    pub height: usize,
    pub data: Vec<Color>,
}

impl Image {
    pub fn new(width: usize, height: usize) -> Self {
        Image {
            width,
            height,
            data: vec![Color::ZERO; width * height],
        }
    }

    pub fn get(&self, x: usize, y: usize) -> Color {
        self.data[y * self.width + x]
    }

    /// 8-bit sRGB triples, ready for an encoder.
    pub fn to_rgb8(&self, exposure: f32, tonemap: Tonemap) -> Vec<u8> {
        let mut out = vec![0u8; self.width * self.height * 3];
        for y in 0..self.height {
            for x in 0..self.width {
                let c = tonemap.apply(self.get(x, y) * exposure);
                let i = (y * self.width + x) * 3;
                for k in 0..3 {
                    let v = linear_to_srgb(c[k].clamp(0.0, 1.0));
                    let d = dither(x, y, k) / 255.0;
                    out[i + k] = ((v + d).clamp(0.0, 1.0) * 255.0 + 0.5) as u8;
                }
            }
        }
        out
    }

    pub fn save_png(&self, path: &str, exposure: f32, tonemap: Tonemap) -> Result<(), String> {
        let bytes = self.to_rgb8(exposure, tonemap);
        let file = File::create(path).map_err(|e| format!("cannot create {path}: {e}"))?;
        let mut enc = Encoder::new(
            BufWriter::new(file),
            self.width as u32,
            self.height as u32,
        );
        enc.set_color(ColorType::Rgb);
        enc.set_depth(BitDepth::Eight);
        let mut writer = enc
            .write_header()
            .map_err(|e| format!("png header: {e}"))?;
        writer
            .write_image_data(&bytes)
            .map_err(|e| format!("png data: {e}"))?;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn srgb_endpoints() {
        assert!(linear_to_srgb(0.0).abs() < 1e-6);
        assert!((linear_to_srgb(1.0) - 1.0).abs() < 1e-5);
        // 18% grey lands near 46% in display space.
        assert!((linear_to_srgb(0.18) - 0.46).abs() < 0.01);
    }

    #[test]
    fn tonemaps_stay_in_range() {
        let hot = Color::splat(50.0);
        for t in [Tonemap::Linear, Tonemap::Reinhard, Tonemap::Aces] {
            let v = t.apply(hot);
            assert!(v.is_finite());
            assert!(v.max_component() >= 0.0);
        }
        assert!(Tonemap::Aces.apply(hot).max_component() <= 1.0);
        assert!(Tonemap::Reinhard.apply(hot).max_component() < 1.0);
        assert_eq!(Tonemap::parse("ACES"), Some(Tonemap::Aces));
        assert_eq!(Tonemap::parse("nope"), None);
    }

    #[test]
    fn rgb8_layout() {
        let mut img = Image::new(2, 1);
        img.data[0] = Color::ZERO;
        img.data[1] = Color::ONE;
        let bytes = img.to_rgb8(1.0, Tonemap::Linear);
        assert_eq!(bytes.len(), 6);
        assert_eq!(&bytes[0..3], &[0, 0, 0]);
        assert_eq!(&bytes[3..6], &[255, 255, 255]);
    }
}
