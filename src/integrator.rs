//! Unidirectional path tracer with next-event estimation and MIS.

use crate::prim::Hit;
use crate::ray::Ray;
use crate::rng::Rng;
use crate::scene::Scene;
use crate::vec::{Color, Vec3};

const TMIN: f32 = 1e-4;
const TMAX: f32 = 1e30;
/// Distance used to lift ray origins off the surface they start on.
const OFFSET: f32 = 1e-4;

#[derive(Clone, Copy, Debug)]
pub struct Integrator {
    /// Maximum number of bounces (camera ray included as bounce 0).
    pub max_depth: u32,
    /// Next-event estimation: sample the lights directly at every bounce.
    pub nee: bool,
    /// Russian roulette starts after this many bounces.
    pub rr_start: u32,
    /// Clamp per-sample radiance to this value; 0 disables clamping.
    pub clamp: f32,
}

impl Default for Integrator {
    fn default() -> Self {
        Integrator {
            max_depth: 8,
            nee: true,
            rr_start: 3,
            clamp: 0.0,
        }
    }
}

/// Power heuristic for two sampling strategies.
#[inline]
fn mis_weight(pdf_a: f32, pdf_b: f32) -> f32 {
    let a = pdf_a * pdf_a;
    let b = pdf_b * pdf_b;
    if a + b <= 0.0 {
        0.0
    } else {
        a / (a + b)
    }
}

/// Move a ray origin off the surface, to the side the ray is heading.
#[inline]
fn offset_origin(hit: &Hit, dir: Vec3) -> Vec3 {
    if dir.dot(hit.ng) > 0.0 {
        hit.p + hit.ng * OFFSET
    } else {
        hit.p - hit.ng * OFFSET
    }
}

impl Integrator {
    /// Radiance arriving along `ray`.
    pub fn radiance(&self, scene: &Scene, mut ray: Ray, rng: &mut Rng) -> Color {
        let mut l = Color::ZERO;
        let mut throughput = Color::ONE;
        // Density of the BSDF sample that produced the current ray; 0 means
        // the ray came from the camera or from a specular bounce, in which
        // case emitters it hits are seen directly without MIS.
        let mut prev_pdf = 0.0f32;

        for depth in 0..self.max_depth {
            let hit = match scene.intersect(&ray, TMIN, TMAX) {
                Some(h) => h,
                None => {
                    l += throughput * scene.background.sample(ray.dir);
                    break;
                }
            };
            let mat = scene.materials[hit.mat as usize];
            let wo = -ray.dir;

            // --- Emission -----------------------------------------------------
            if mat.is_emissive() {
                let le = if hit.front {
                    mat.emission()
                } else {
                    Color::ZERO
                };
                if le.max_component() > 0.0 {
                    let w = if prev_pdf == 0.0 || !self.nee {
                        1.0
                    } else {
                        let cos_l = wo.dot(hit.ng);
                        let pdf_l = scene.light_pdf(hit.prim, hit.t * hit.t, cos_l);
                        if pdf_l <= 0.0 {
                            1.0
                        } else {
                            mis_weight(prev_pdf, pdf_l)
                        }
                    };
                    l += throughput * le * w;
                }
                break;
            }

            // --- Next-event estimation ----------------------------------------
            if self.nee && !mat.is_delta() {
                if let Some(ls) = scene.sample_light(rng) {
                    let to_light = ls.p - hit.p;
                    let dist2 = to_light.length_squared();
                    let dist = dist2.sqrt();
                    let wi = to_light * (1.0 / dist);
                    let cos_l = -wi.dot(ls.n);
                    let cos_s = wi.dot(hit.n);
                    if cos_l > 1e-6 && cos_s > 1e-6 && wi.dot(hit.ng) > 0.0 {
                        let shadow = Ray::new(offset_origin(&hit, wi), wi);
                        if !scene.occluded(&shadow, TMIN, dist - 2.0 * OFFSET) {
                            let le = scene.materials[ls.prim as usize].emission();
                            let pdf_l = scene.light_pdf(ls.prim, dist2, cos_l);
                            if pdf_l > 0.0 {
                                let pdf_b = mat.pdf(wo, wi, &hit);
                                let f = mat.eval(wo, wi, &hit);
                                l += throughput * f * le * (mis_weight(pdf_l, pdf_b) / pdf_l);
                            }
                        }
                    }
                }
            }

            // --- BSDF sampling ------------------------------------------------
            let bs = match mat.sample(wo, &hit, rng) {
                Some(s) => s,
                None => break,
            };
            throughput = throughput * bs.weight;
            if !throughput.is_finite() || throughput.max_component() <= 0.0 {
                break;
            }
            prev_pdf = if bs.specular { 0.0 } else { bs.pdf };
            ray = Ray::new(offset_origin(&hit, bs.dir), bs.dir);

            // --- Russian roulette ---------------------------------------------
            if depth >= self.rr_start {
                let p = throughput.max_component().min(0.95);
                if rng.next_f32() >= p {
                    break;
                }
                throughput = throughput * (1.0 / p);
            }
        }

        if self.clamp > 0.0 {
            let m = l.max_component();
            if m > self.clamp {
                l = l * (self.clamp / m);
            }
        }
        l
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::material::Material;
    use crate::prim::{Prim, Sphere};

    #[test]
    fn direct_light_on_diffuse_wall() {
        // Emissive sphere straight above a diffuse sphere: the point directly
        // below the lamp must be lit and nothing may be NaN.
        let prims = vec![
            Prim::Sphere(Sphere {
                center: Vec3::new(0.0, 3.0, 0.0),
                radius: 0.5,
                mat: 0,
            }),
            Prim::Sphere(Sphere {
                center: Vec3::ZERO,
                radius: 1.0,
                mat: 1,
            }),
        ];
        let mats = vec![
            Material::Emissive {
                color: Vec3::ONE,
                strength: 5.0,
            },
            Material::Diffuse { color: Vec3::ONE },
        ];
        let scene = Scene::new(prims, mats, crate::scene::Background::Black);
        let it = Integrator::default();
        let mut rng = Rng::new(4, 4);
        let mut sum = Color::ZERO;
        let n = 2000;
        for _ in 0..n {
            let c = it.radiance(&scene, Ray::new(Vec3::new(0.0, 2.0, -6.0), Vec3::Z), &mut rng);
            assert!(c.is_finite());
            sum += c;
        }
        let avg = sum / n as f32;
        assert!(avg.max_component() > 0.01, "{:?}", avg);
        assert!(avg.max_component() < 5.0);
    }

    #[test]
    fn nee_and_brute_force_agree() {
        // With one small light both estimators converge to the same value.
        let build = || {
            let prims = vec![
                Prim::Sphere(Sphere {
                    center: Vec3::new(0.0, 4.0, 0.0),
                    radius: 0.4,
                    mat: 0,
                }),
                Prim::Sphere(Sphere {
                    center: Vec3::ZERO,
                    radius: 1.0,
                    mat: 1,
                }),
            ];
            let mats = vec![
                Material::Emissive {
                    color: Vec3::ONE,
                    strength: 20.0,
                },
                Material::Diffuse {
                    color: Vec3::splat(0.7),
                },
            ];
            Scene::new(prims, mats, crate::scene::Background::Black)
        };
        let scene = build();
        let cam = Ray::new(Vec3::new(0.0, 0.0, -4.0), Vec3::Z);
        let estimate = |nee: bool, seed: u64| {
            let it = Integrator {
                max_depth: 3,
                nee,
                rr_start: 100,
                clamp: 0.0,
            };
            let mut rng = Rng::new(seed, 1);
            let mut sum = Color::ZERO;
            let n = 40_000;
            for _ in 0..n {
                sum += it.radiance(&scene, cam, &mut rng);
            }
            sum / n as f32
        };
        let a = estimate(true, 1);
        let b = estimate(false, 2);
        let rel = (a.luminance() - b.luminance()).abs() / a.luminance().max(1e-6);
        assert!(rel < 0.1, "nee {:?} vs brute {:?}", a, b);
    }
}
