//! Geometric primitives the renderer can intersect: spheres and triangles.

use crate::ray::{Aabb, Ray};
use crate::rng::Rng;
use crate::vec::Vec3;

/// Surface point where a ray hit a primitive.
#[derive(Clone, Copy, Debug)]
pub struct Hit {
    /// Distance along the ray.
    pub t: f32,
    /// World-space position.
    pub p: Vec3,
    /// Shading normal (may be interpolated), flipped to face the ray.
    pub n: Vec3,
    /// Geometric normal, flipped to face the ray.
    pub ng: Vec3,
    /// True when the ray arrived from outside the surface.
    pub front: bool,
    /// Index into `Scene::prims`.
    pub prim: u32,
    /// Index into `Scene::materials`.
    pub mat: u32,
}

#[derive(Clone, Copy, Debug)]
pub struct Sphere {
    pub center: Vec3,
    pub radius: f32,
    pub mat: u32,
}

impl Sphere {
    #[inline]
    pub fn intersect(&self, ray: &Ray, tmin: f32, tmax: f32) -> Option<Hit> {
        let oc = ray.origin - self.center;
        let b = oc.dot(ray.dir);
        let c = oc.length_squared() - self.radius * self.radius;
        let disc = b * b - c;
        if disc < 0.0 {
            return None;
        }
        let s = disc.sqrt();
        let mut t = -b - s;
        if t < tmin || t > tmax {
            t = -b + s;
            if t < tmin || t > tmax {
                return None;
            }
        }
        let p = ray.at(t);
        let outward = (p - self.center) * (1.0 / self.radius);
        let front = ray.dir.dot(outward) < 0.0;
        Some(Hit {
            t,
            p,
            n: if front { outward } else { -outward },
            ng: if front { outward } else { -outward },
            front,
            prim: u32::MAX,
            mat: self.mat,
        })
    }

    #[inline]
    pub fn bounds(&self) -> Aabb {
        let r = Vec3::splat(self.radius);
        Aabb::new(self.center - r, self.center + r)
    }

    #[inline]
    pub fn area(&self) -> f32 {
        4.0 * std::f32::consts::PI * self.radius * self.radius
    }

    /// Uniform point on the surface.
    #[inline]
    pub fn sample(&self, rng: &mut Rng) -> (Vec3, Vec3) {
        let n = rng.unit_vector();
        (self.center + n * self.radius, n)
    }
}

/// Triangle with precomputed edges. `normals` holds optional per-vertex
/// normals for smooth shading.
#[derive(Clone, Copy, Debug)]
pub struct Tri {
    pub v0: Vec3,
    pub e1: Vec3,
    pub e2: Vec3,
    pub normals: Option<[Vec3; 3]>,
    pub mat: u32,
}

impl Tri {
    pub fn new(a: Vec3, b: Vec3, c: Vec3, normals: Option<[Vec3; 3]>, mat: u32) -> Self {
        Tri {
            v0: a,
            e1: b - a,
            e2: c - a,
            normals,
            mat,
        }
    }

    #[inline]
    pub fn v1(&self) -> Vec3 {
        self.v0 + self.e1
    }

    #[inline]
    pub fn v2(&self) -> Vec3 {
        self.v0 + self.e2
    }

    /// Unnormalized geometric normal, pointing to the side where the vertices
    /// are counter-clockwise.
    #[inline(always)]
    pub fn raw_normal(&self) -> Vec3 {
        self.e1.cross(self.e2)
    }

    /// Moller-Trumbore intersection.
    #[inline]
    pub fn intersect(&self, ray: &Ray, tmin: f32, tmax: f32) -> Option<Hit> {
        let pvec = ray.dir.cross(self.e2);
        let det = self.e1.dot(pvec);
        // Back-face culling would halve the work but would also drop hits on
        // emissive triangles seen from behind, so accept both sides.
        if det.abs() < 1e-12 {
            return None;
        }
        let inv_det = 1.0 / det;
        let tvec = ray.origin - self.v0;
        let u = tvec.dot(pvec) * inv_det;
        if u < 0.0 || u > 1.0 {
            return None;
        }
        let qvec = tvec.cross(self.e1);
        let v = ray.dir.dot(qvec) * inv_det;
        if v < 0.0 || u + v > 1.0 {
            return None;
        }
        let t = self.e2.dot(qvec) * inv_det;
        if t < tmin || t > tmax {
            return None;
        }
        let ng = self.raw_normal().normalize();
        let front = ray.dir.dot(ng) < 0.0;
        let sign = if front { 1.0 } else { -1.0 };
        let mut n = ng;
        if let Some(ns) = &self.normals {
            let w = 1.0 - u - v;
            let interp = ns[0] * w + ns[1] * u + ns[2] * v;
            let l = interp.length();
            if l > 1e-8 {
                n = interp * (sign / l);
            }
        }
        Some(Hit {
            t,
            p: ray.at(t),
            n,
            ng: ng * sign,
            front,
            prim: u32::MAX,
            mat: self.mat,
        })
    }

    #[inline]
    pub fn bounds(&self) -> Aabb {
        Aabb::new(self.v0, self.v1())
            .union_point(self.v2())
            .pad(1e-6)
    }

    #[inline]
    pub fn centroid(&self) -> Vec3 {
        (self.v0 + self.v1() + self.v2()) * (1.0 / 3.0)
    }

    #[inline]
    pub fn area(&self) -> f32 {
        0.5 * self.raw_normal().length()
    }

    /// Uniform point on the triangle (Osada et al.).
    #[inline]
    pub fn sample(&self, rng: &mut Rng) -> (Vec3, Vec3) {
        let r1 = rng.next_f32();
        let r2 = rng.next_f32();
        let (a, b) = if r1 + r2 > 1.0 {
            (1.0 - r1, 1.0 - r2)
        } else {
            (r1, r2)
        };
        let p = self.v0 + self.e1 * a + self.e2 * b;
        (p, self.raw_normal().normalize())
    }
}

#[derive(Clone, Copy, Debug)]
pub enum Prim {
    Sphere(Sphere),
    Tri(Tri),
}

impl Prim {
    #[inline]
    pub fn intersect(&self, ray: &Ray, tmin: f32, tmax: f32) -> Option<Hit> {
        match self {
            Prim::Sphere(s) => s.intersect(ray, tmin, tmax),
            Prim::Tri(t) => t.intersect(ray, tmin, tmax),
        }
    }

    #[inline]
    pub fn bounds(&self) -> Aabb {
        match self {
            Prim::Sphere(s) => s.bounds(),
            Prim::Tri(t) => t.bounds(),
        }
    }

    #[inline]
    pub fn centroid(&self) -> Vec3 {
        match self {
            Prim::Sphere(s) => s.center,
            Prim::Tri(t) => t.centroid(),
        }
    }

    #[inline]
    pub fn material(&self) -> u32 {
        match self {
            Prim::Sphere(s) => s.mat,
            Prim::Tri(t) => t.mat,
        }
    }

    #[inline]
    pub fn area(&self) -> f32 {
        match self {
            Prim::Sphere(s) => s.area(),
            Prim::Tri(t) => t.area(),
        }
    }

    /// Uniform point on the surface: position and outward normal.
    #[inline]
    pub fn sample(&self, rng: &mut Rng) -> (Vec3, Vec3) {
        match self {
            Prim::Sphere(s) => s.sample(rng),
            Prim::Tri(t) => t.sample(rng),
        }
    }

    /// Outward geometric normal at the given surface point.
    #[inline]
    pub fn normal_at(&self, p: Vec3) -> Vec3 {
        match self {
            Prim::Sphere(s) => (p - s.center).normalize(),
            Prim::Tri(t) => t.raw_normal().normalize(),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sphere_hit() {
        let s = Sphere {
            center: Vec3::ZERO,
            radius: 1.0,
            mat: 0,
        };
        let r = Ray::new(Vec3::new(0.0, 0.0, -3.0), Vec3::Z);
        let h = s.intersect(&r, 1e-4, 1e30).unwrap();
        assert!((h.t - 2.0).abs() < 1e-5);
        assert!(h.front);
        assert!((h.n - Vec3::new(0.0, 0.0, -1.0)).length() < 1e-5);

        // Inside: the far root is taken and the normal flips.
        let inside = Ray::new(Vec3::ZERO, Vec3::Z);
        let h = s.intersect(&inside, 1e-4, 1e30).unwrap();
        assert!((h.t - 1.0).abs() < 1e-5);
        assert!(!h.front);

        let miss = Ray::new(Vec3::new(2.0, 0.0, -3.0), Vec3::Z);
        assert!(s.intersect(&miss, 1e-4, 1e30).is_none());
    }

    #[test]
    fn triangle_hit_and_backface() {
        let t = Tri::new(
            Vec3::new(0.0, 0.0, 0.0),
            Vec3::new(1.0, 0.0, 0.0),
            Vec3::new(0.0, 1.0, 0.0),
            None,
            0,
        );
        let r = Ray::new(Vec3::new(0.25, 0.25, 1.0), Vec3::new(0.0, 0.0, -1.0));
        let h = t.intersect(&r, 1e-4, 1e30).unwrap();
        assert!((h.t - 1.0).abs() < 1e-5);
        assert!(h.front);
        assert!((h.ng - Vec3::Z).length() < 1e-5);

        let back = Ray::new(Vec3::new(0.25, 0.25, -1.0), Vec3::Z);
        let h = t.intersect(&back, 1e-4, 1e30).unwrap();
        assert!(!h.front);
        assert!((h.ng + Vec3::Z).length() < 1e-5);

        let miss = Ray::new(Vec3::new(0.9, 0.9, 1.0), Vec3::new(0.0, 0.0, -1.0));
        assert!(t.intersect(&miss, 1e-4, 1e30).is_none());
    }

    #[test]
    fn triangle_sampling_is_on_surface() {
        let t = Tri::new(
            Vec3::new(0.0, 0.0, 0.0),
            Vec3::new(2.0, 0.0, 0.0),
            Vec3::new(0.0, 2.0, 0.0),
            None,
            0,
        );
        assert!((t.area() - 2.0).abs() < 1e-5);
        let mut rng = Rng::new(1, 1);
        for _ in 0..1000 {
            let (p, n) = t.sample(&mut rng);
            assert!(p.x >= -1e-5 && p.y >= -1e-5 && p.x + p.y <= 2.0 + 1e-5);
            assert!(p.z.abs() < 1e-5);
            assert!((n - Vec3::Z).length() < 1e-5);
        }
    }
}
