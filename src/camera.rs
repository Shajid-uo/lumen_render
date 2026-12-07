//! Pinhole camera with optional thin-lens depth of field.

use crate::ray::Ray;
use crate::rng::Rng;
use crate::vec::Vec3;

#[derive(Clone, Copy, Debug)]
pub struct Camera {
    pub pos: Vec3,
    pub forward: Vec3,
    pub right: Vec3,
    pub up: Vec3,
    /// Tangent of half the vertical field of view.
    pub tan_half_fov: f32,
    pub aspect: f32,
    /// Lens radius; 0 disables depth of field.
    pub aperture: f32,
    /// Distance from the camera to the plane that is in focus.
    pub focus_dist: f32,
}

impl Camera {
    pub fn new(pos: Vec3, look_at: Vec3, up: Vec3, fov_y_deg: f32, aspect: f32) -> Self {
        let forward = (look_at - pos).normalize();
        let right = forward.cross(up).normalize();
        let up = right.cross(forward);
        Camera {
            pos,
            forward,
            right,
            up,
            tan_half_fov: (fov_y_deg.to_radians() * 0.5).tan(),
            aspect,
            aperture: 0.0,
            focus_dist: (look_at - pos).length(),
        }
    }

    pub fn with_dof(mut self, aperture: f32, focus_dist: f32) -> Self {
        self.aperture = aperture;
        self.focus_dist = focus_dist;
        self
    }

    /// Camera ray through image coordinates `u` (left to right) and `v` (top
    /// to bottom), both in `[0, 1)`.
    pub fn ray(&self, u: f32, v: f32, rng: &mut Rng) -> Ray {
        let sx = (u * 2.0 - 1.0) * self.aspect * self.tan_half_fov;
        let sy = (1.0 - v * 2.0) * self.tan_half_fov;
        let pinhole = self.forward + self.right * sx + self.up * sy;
        if self.aperture <= 0.0 {
            return Ray::new(self.pos, pinhole.normalize());
        }
        let (dx, dy) = rng.in_unit_disk();
        let lens = (self.right * dx + self.up * dy) * self.aperture;
        // The focal plane is perpendicular to the view direction.
        let t = self.focus_dist / pinhole.dot(self.forward);
        let focus = self.pos + pinhole * t;
        let origin = self.pos + lens;
        Ray::new(origin, (focus - origin).normalize())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn centre_ray_looks_at_target() {
        let cam = Camera::new(
            Vec3::new(0.0, 1.0, -4.0),
            Vec3::new(0.0, 1.0, 0.0),
            Vec3::Y,
            45.0,
            1.5,
        );
        let mut rng = Rng::new(1, 1);
        let r = cam.ray(0.5, 0.5, &mut rng);
        assert!((r.dir - Vec3::Z).length() < 1e-5);
        // Top of the image looks upward, right of the image to the right.
        let top = cam.ray(0.5, 0.0, &mut rng);
        assert!(top.dir.y > 0.0);
        let right = cam.ray(1.0, 0.5, &mut rng);
        assert!(right.dir.dot(cam.right) > 0.0);
    }

    #[test]
    fn dof_rays_converge_on_focal_plane() {
        let cam = Camera::new(Vec3::ZERO, Vec3::Z, Vec3::Y, 40.0, 1.0).with_dof(0.2, 3.0);
        let mut rng = Rng::new(2, 2);
        for _ in 0..16 {
            let r = cam.ray(0.3, 0.7, &mut rng);
            // Where the ray crosses the plane z = 3 it must be the same point
            // as the pinhole ray through the same pixel.
            let t = (3.0 - r.origin.z) / r.dir.z;
            let p = r.at(t);
            let pinhole = cam.forward
                + cam.right * ((0.3 * 2.0 - 1.0) * cam.tan_half_fov)
                + cam.up * ((1.0 - 0.7 * 2.0) * cam.tan_half_fov);
            let expected = pinhole * (3.0 / pinhole.z);
            assert!((p - expected).length() < 1e-3);
        }
    }
}
