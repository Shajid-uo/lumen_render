//! Surface materials and their BSDFs.
//!
//! Conventions used throughout the renderer:
//!   * `wo` is the direction towards the viewer, `wi` towards the light, both
//!     unit length and both in the hemisphere of the shading normal.
//!   * `eval` returns the BSDF times the cosine of the incident angle
//!     (`f * cos_i`), `pdf` is the solid-angle density of the direction.

use std::f32::consts::{PI, TAU};

use crate::prim::Hit;
use crate::rng::Rng;
use crate::vec::{Color, Vec3};

#[derive(Clone, Copy, Debug)]
pub enum Material {
    /// Lambertian diffuse.
    Diffuse { color: Color },
    /// Diffuse with a procedural 3D checker pattern.
    Checker { a: Color, b: Color, scale: f32 },
    /// GGX microfacet conductor.
    Metal { color: Color, roughness: f32 },
    /// Smooth glass-like dielectric with a tint applied on transmission.
    Dielectric { color: Color, ior: f32 },
    /// Diffuse base under a glossy dielectric coat (car paint, lacquer).
    Coat { base: Color, roughness: f32, ior: f32 },
    /// Emits `color * strength` from its front side. Not reflective.
    Emissive { color: Color, strength: f32 },
}

#[derive(Clone, Copy, Debug)]
pub struct BsdfSample {
    pub dir: Vec3,
    /// `eval / pdf`: multiply the path throughput by this.
    pub weight: Color,
    /// Solid-angle density; meaningless for specular (delta) lobes.
    pub pdf: f32,
    /// True for delta lobes, which cannot be sampled by next-event estimation.
    pub specular: bool,
}

#[inline]
fn alpha_of(roughness: f32) -> f32 {
    roughness.clamp(0.02, 1.0).powi(2)
}

#[inline]
fn f0_from_ior(ior: f32) -> f32 {
    let r = (ior - 1.0) / (ior + 1.0);
    r * r
}

#[inline]
fn schlick(cos: f32, f0: f32) -> f32 {
    let m = (1.0 - cos).clamp(0.0, 1.0).powi(5);
    f0 + (1.0 - f0) * m
}

#[inline]
fn schlick_color(cos: f32, f0: Color) -> Color {
    let m = (1.0 - cos).clamp(0.0, 1.0).powi(5);
    f0 + (Color::ONE - f0) * m
}

/// GGX (Trowbridge-Reitz) normal distribution.
#[inline]
fn ggx_d(nh: f32, alpha: f32) -> f32 {
    let a2 = alpha * alpha;
    let d = nh * nh * (a2 - 1.0) + 1.0;
    a2 / (PI * d * d)
}

/// Smith height-correlated masking term (G1).
#[inline]
fn smith_g1(nv: f32, alpha: f32) -> f32 {
    let a2 = alpha * alpha;
    nv / (nv + (a2 + (1.0 - a2) * nv * nv).sqrt())
}

/// Sample a microfacet normal from the GGX distribution.
fn sample_ggx(n: Vec3, alpha: f32, rng: &mut Rng) -> Vec3 {
    let a2 = alpha * alpha;
    let r1 = rng.next_f32();
    let r2 = rng.next_f32();
    let phi = TAU * r1;
    let cos_t = ((1.0 - r2) / (1.0 + (a2 - 1.0) * r2)).sqrt();
    let sin_t = (1.0 - cos_t * cos_t).max(0.0).sqrt();
    let (t, b) = n.orthonormal_basis();
    (t * (sin_t * phi.cos()) + b * (sin_t * phi.sin()) + n * cos_t).normalize()
}

/// Probability with which a coat samples its specular lobe.
#[inline]
fn coat_p_spec(no: f32, ior: f32) -> f32 {
    schlick(no, f0_from_ior(ior)).clamp(0.05, 0.95)
}

impl Material {
    /// Radiance emitted towards the front side of the surface.
    pub fn emission(&self) -> Color {
        match *self {
            Material::Emissive { color, strength } => color * strength,
            _ => Color::ZERO,
        }
    }

    pub fn is_emissive(&self) -> bool {
        match *self {
            Material::Emissive { strength, .. } => strength > 0.0,
            _ => false,
        }
    }

    /// True when the BSDF is a delta distribution (no next-event estimation).
    pub fn is_delta(&self) -> bool {
        matches!(self, Material::Dielectric { .. })
    }

    /// Diffuse-like albedo at a surface point (procedural for `Checker`).
    pub fn base_color(&self, p: Vec3) -> Color {
        match *self {
            Material::Diffuse { color } => color,
            Material::Checker { a, b, scale } => {
                let x = (p.x * scale).floor() as i32;
                let y = (p.y * scale).floor() as i32;
                let z = (p.z * scale).floor() as i32;
                if (x + y + z) & 1 == 0 {
                    a
                } else {
                    b
                }
            }
            Material::Coat { base, .. } => base,
            _ => Color::ZERO,
        }
    }

    /// BSDF times cosine of the incident angle.
    pub fn eval(&self, wo: Vec3, wi: Vec3, hit: &Hit) -> Color {
        let n = hit.n;
        let no = wo.dot(n);
        let ni = wi.dot(n);
        if no <= 1e-6 || ni <= 1e-6 {
            return Color::ZERO;
        }
        match *self {
            Material::Diffuse { .. } | Material::Checker { .. } => {
                self.base_color(hit.p) * (ni / PI)
            }
            Material::Metal { color, roughness } => {
                let alpha = alpha_of(roughness);
                let h = (wo + wi).normalize();
                let voh = wo.dot(h).max(1e-6);
                let spec = ggx_d(h.dot(n).max(0.0), alpha) * smith_g1(no, alpha) * smith_g1(ni, alpha)
                    / (4.0 * no);
                schlick_color(voh, color) * spec
            }
            Material::Coat {
                base,
                roughness,
                ior,
            } => {
                let alpha = alpha_of(roughness);
                let h = (wo + wi).normalize();
                let voh = wo.dot(h).max(1e-6);
                let f = schlick(voh, f0_from_ior(ior));
                let spec = ggx_d(h.dot(n).max(0.0), alpha) * smith_g1(no, alpha) * smith_g1(ni, alpha)
                    / (4.0 * no);
                Color::splat(f * spec) + base * ((1.0 - f) * ni / PI)
            }
            _ => Color::ZERO,
        }
    }

    /// Solid-angle density of sampling `wi` given `wo`.
    pub fn pdf(&self, wo: Vec3, wi: Vec3, hit: &Hit) -> f32 {
        let n = hit.n;
        let no = wo.dot(n);
        let ni = wi.dot(n);
        if no <= 1e-6 || ni <= 1e-6 {
            return 0.0;
        }
        let diffuse = ni / PI;
        match *self {
            Material::Diffuse { .. } | Material::Checker { .. } => diffuse,
            Material::Metal { roughness, .. } => {
                let h = (wo + wi).normalize();
                let voh = wo.dot(h).max(1e-6);
                ggx_d(h.dot(n).max(0.0), alpha_of(roughness)) * h.dot(n).max(0.0) / (4.0 * voh)
            }
            Material::Coat {
                roughness, ior, ..
            } => {
                let h = (wo + wi).normalize();
                let voh = wo.dot(h).max(1e-6);
                let spec = ggx_d(h.dot(n).max(0.0), alpha_of(roughness)) * h.dot(n).max(0.0)
                    / (4.0 * voh);
                let p = coat_p_spec(no, ior);
                p * spec + (1.0 - p) * diffuse
            }
            _ => 0.0,
        }
    }

    /// Sample an outgoing direction. `None` means the path ends here.
    pub fn sample(&self, wo: Vec3, hit: &Hit, rng: &mut Rng) -> Option<BsdfSample> {
        let n = hit.n;
        let no = wo.dot(n);
        if no <= 0.0 {
            return None;
        }
        if let Material::Dielectric { color, ior } = *self {
            // `n` faces the ray, so `eta` is the ratio of the medium the ray
            // is leaving to the one it is entering.
            let eta = if hit.front { 1.0 / ior } else { ior };
            let f = schlick(no, f0_from_ior(ior));
            let mirror = (-wo).reflect(n);
            let dir = if rng.next_f32() < f {
                mirror
            } else {
                match (-wo).refract(n, eta) {
                    Some(d) => d,
                    None => mirror,
                }
            };
            let transmitted = dir.dot(n) < 0.0;
            return Some(BsdfSample {
                dir: dir.normalize(),
                weight: if transmitted { color } else { Color::ONE },
                pdf: 1.0,
                specular: true,
            });
        }

        let wi = match *self {
            Material::Diffuse { .. } | Material::Checker { .. } => rng.cosine_hemisphere(n),
            Material::Metal { roughness, .. } => {
                let h = sample_ggx(n, alpha_of(roughness), rng);
                (-wo).reflect(h)
            }
            Material::Coat {
                roughness, ior, ..
            } => {
                if rng.next_f32() < coat_p_spec(no, ior) {
                    let h = sample_ggx(n, alpha_of(roughness), rng);
                    (-wo).reflect(h)
                } else {
                    rng.cosine_hemisphere(n)
                }
            }
            _ => return None,
        };
        // Never scatter below the true surface.
        if wi.dot(hit.ng) <= 0.0 {
            return None;
        }
        let pdf = self.pdf(wo, wi, hit);
        if pdf <= 0.0 || !pdf.is_finite() {
            return None;
        }
        let f = self.eval(wo, wi, hit);
        Some(BsdfSample {
            dir: wi,
            weight: f * (1.0 / pdf),
            pdf,
            specular: false,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn hit_at(p: Vec3) -> Hit {
        Hit {
            t: 1.0,
            p,
            n: Vec3::Y,
            ng: Vec3::Y,
            front: true,
            prim: 0,
            mat: 0,
        }
    }

    /// Sample, then check `eval / pdf` reproduces the returned weight.
    fn check_sample(m: &Material, hit: &Hit, wo: Vec3) {
        let mut rng = Rng::new(11, 5);
        for _ in 0..200 {
            if let Some(s) = m.sample(wo, hit, &mut rng) {
                if s.specular {
                    continue;
                }
                let w = m.eval(wo, s.dir, hit) * (1.0 / m.pdf(wo, s.dir, hit));
                assert!((w - s.weight).length() < 1e-4, "{:?}", w);
                assert!(s.dir.dot(hit.n) > 0.0);
            }
        }
    }

    #[test]
    fn diffuse_weights_are_albedo() {
        let m = Material::Diffuse {
            color: Vec3::new(0.8, 0.5, 0.2),
        };
        let hit = hit_at(Vec3::ZERO);
        let mut rng = Rng::new(1, 1);
        for _ in 0..100 {
            let s = m.sample(Vec3::Y, &hit, &mut rng).unwrap();
            assert!((s.weight - Vec3::new(0.8, 0.5, 0.2)).length() < 1e-5);
            assert!((s.pdf - s.dir.y / PI).abs() < 1e-5);
        }
    }

    #[test]
    fn lobes_are_self_consistent() {
        let hit = hit_at(Vec3::new(0.3, 0.0, -0.2));
        let wo = Vec3::new(0.3, 0.8, 0.5).normalize();
        check_sample(
            &Material::Metal {
                color: Vec3::new(1.0, 0.8, 0.4),
                roughness: 0.3,
            },
            &hit,
            wo,
        );
        check_sample(
            &Material::Coat {
                base: Vec3::new(0.6, 0.05, 0.05),
                roughness: 0.15,
                ior: 1.5,
            },
            &hit,
            wo,
        );
        check_sample(
            &Material::Checker {
                a: Vec3::ONE,
                b: Vec3::ZERO,
                scale: 2.0,
            },
            &hit,
            wo,
        );
    }

    #[test]
    fn checker_alternates() {
        let m = Material::Checker {
            a: Vec3::ONE,
            b: Vec3::ZERO,
            scale: 1.0,
        };
        assert_eq!(m.base_color(Vec3::new(0.5, 0.5, 0.5)), Vec3::ONE);
        assert_eq!(m.base_color(Vec3::new(1.5, 0.5, 0.5)), Vec3::ZERO);
    }

    #[test]
    fn glass_energy_is_conserved() {
        let m = Material::Dielectric {
            color: Vec3::ONE,
            ior: 1.5,
        };
        let hit = hit_at(Vec3::ZERO);
        let mut rng = Rng::new(3, 3);
        let wo = Vec3::new(0.0, 0.6, -0.8).normalize();
        for _ in 0..100 {
            let s = m.sample(wo, &hit, &mut rng).unwrap();
            assert!(s.specular);
            assert!(s.weight.max_component() <= 1.0 + 1e-6);
            assert!((s.dir.length() - 1.0).abs() < 1e-5);
        }
    }

    #[test]
    fn emissive_is_not_reflective() {
        let m = Material::Emissive {
            color: Vec3::ONE,
            strength: 4.0,
        };
        let hit = hit_at(Vec3::ZERO);
        let mut rng = Rng::new(1, 2);
        assert!(m.sample(Vec3::Y, &hit, &mut rng).is_none());
        assert_eq!(m.emission(), Vec3::splat(4.0));
    }
}
