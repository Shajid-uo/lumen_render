//! A scene: primitives, their materials, the BVH and the light list.

use crate::bvh::Bvh;
use crate::material::Material;
use crate::prim::{Hit, Prim};
use crate::ray::Ray;
use crate::rng::Rng;
use crate::vec::{Color, Vec3};

#[derive(Clone, Copy, Debug)]
pub enum Background {
    Black,
    Color(Color),
    /// Vertical gradient: ground below the horizon, zenith above.
    Sky {
        zenith: Color,
        horizon: Color,
        ground: Color,
    },
}

impl Background {
    pub fn sample(&self, d: Vec3) -> Color {
        match *self {
            Background::Black => Color::ZERO,
            Background::Color(c) => c,
            Background::Sky {
                zenith,
                horizon,
                ground,
            } => {
                if d.y >= 0.0 {
                    horizon + (zenith - horizon) * d.y.min(1.0)
                } else {
                    horizon + (ground - horizon) * (-d.y).min(1.0)
                }
            }
        }
    }
}

/// Point on an emitter, with the density of picking it (per unit area).
#[derive(Clone, Copy, Debug)]
pub struct LightSample {
    pub prim: u32,
    pub p: Vec3,
    /// Outward normal of the emitting side.
    pub n: Vec3,
    pub pdf: f32,
}

pub struct Scene {
    pub prims: Vec<Prim>,
    pub materials: Vec<Material>,
    pub bvh: Bvh,
    pub background: Background,
    lights: Vec<u32>,
    /// Cumulative area of the lights, for uniform-by-area selection.
    light_cdf: Vec<f32>,
    light_area: f32,
}

impl Scene {
    pub fn new(prims: Vec<Prim>, materials: Vec<Material>, background: Background) -> Scene {
        let bvh = Bvh::build(&prims);
        let mut lights = Vec::new();
        let mut light_cdf = Vec::new();
        let mut area = 0.0f32;
        for (i, prim) in prims.iter().enumerate() {
            if materials[prim.material() as usize].is_emissive() {
                area += prim.area();
                lights.push(i as u32);
                light_cdf.push(area);
            }
        }
        Scene {
            prims,
            materials,
            bvh,
            background,
            lights,
            light_cdf,
            light_area: area,
        }
    }

    #[inline]
    pub fn intersect(&self, ray: &Ray, tmin: f32, tmax: f32) -> Option<Hit> {
        self.bvh.intersect(&self.prims, ray, tmin, tmax)
    }

    #[inline]
    pub fn occluded(&self, ray: &Ray, tmin: f32, tmax: f32) -> bool {
        self.bvh.occluded(&self.prims, ray, tmin, tmax)
    }

    pub fn light_count(&self) -> usize {
        self.lights.len()
    }

    pub fn is_light(&self, prim: u32) -> bool {
        self.lights.binary_search(&prim).is_ok()
    }

    /// Pick an emitter proportional to its area and a point on it.
    pub fn sample_light(&self, rng: &mut Rng) -> Option<LightSample> {
        if self.lights.is_empty() || self.light_area <= 0.0 {
            return None;
        }
        let x = rng.next_f32() * self.light_area;
        let idx = match self
            .light_cdf
            .binary_search_by(|c| c.partial_cmp(&x).unwrap())
        {
            Ok(i) => i,
            Err(i) => i,
        }
        .min(self.lights.len() - 1);
        let prim = self.lights[idx];
        let (p, n) = self.prims[prim as usize].sample(rng);
        Some(LightSample {
            prim,
            p,
            n,
            pdf: 1.0 / self.light_area,
        })
    }

    /// Solid-angle density of sampling `prim` from a point at squared
    /// distance `dist2`, given the cosine at the light. Zero when the light
    /// cannot be sampled directly (unknown primitive or back side).
    pub fn light_pdf(&self, prim: u32, dist2: f32, cos_light: f32) -> f32 {
        if self.light_area <= 0.0 || cos_light <= 0.0 || !self.is_light(prim) {
            return 0.0;
        }
        dist2 / (cos_light * self.light_area)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::prim::{Sphere, Tri};

    fn lamp_scene() -> Scene {
        let prims = vec![
            Prim::Sphere(Sphere {
                center: Vec3::new(0.0, 5.0, 0.0),
                radius: 1.0,
                mat: 0,
            }),
            Prim::Tri(Tri::new(
                Vec3::new(-1.0, 0.0, -1.0),
                Vec3::new(-1.0, 0.0, 1.0),
                Vec3::new(1.0, 0.0, 1.0),
                None,
                1,
            )),
        ];
        let mats = vec![
            Material::Emissive {
                color: Vec3::ONE,
                strength: 3.0,
            },
            Material::Diffuse { color: Vec3::ONE },
        ];
        Scene::new(prims, mats, Background::Black)
    }

    #[test]
    fn light_selection_follows_area() {
        let s = lamp_scene();
        assert_eq!(s.light_count(), 1);
        let mut rng = Rng::new(9, 9);
        for _ in 0..50 {
            let ls = s.sample_light(&mut rng).unwrap();
            assert_eq!(ls.prim, 0);
            assert!((ls.p - Vec3::new(0.0, 5.0, 0.0)).length() < 1.0 + 1e-4);
            assert!((ls.pdf - 1.0 / (4.0 * std::f32::consts::PI)).abs() < 1e-5);
        }
    }

    #[test]
    fn empty_scene_is_safe() {
        let s = Scene::new(Vec::new(), Vec::new(), Background::Color(Vec3::ONE));
        let r = Ray::new(Vec3::ZERO, Vec3::Z);
        assert!(s.intersect(&r, 1e-4, 1e30).is_none());
        assert!(!s.occluded(&r, 1e-4, 1e30));
        assert!(s.sample_light(&mut Rng::new(1, 1)).is_none());
        assert_eq!(s.background.sample(Vec3::Z), Vec3::ONE);
    }

    #[test]
    fn sky_gradient() {
        let sky = Background::Sky {
            zenith: Vec3::splat(1.0),
            horizon: Vec3::splat(0.5),
            ground: Vec3::ZERO,
        };
        assert_eq!(sky.sample(Vec3::Y), Vec3::ONE);
        assert_eq!(sky.sample(Vec3::new(1.0, 0.0, 0.0)), Vec3::splat(0.5));
        assert_eq!(sky.sample(-Vec3::Y), Vec3::ZERO);
    }
}
