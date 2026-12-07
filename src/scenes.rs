//! Built-in test scenes.

use crate::camera::Camera;
use crate::material::Material;
use crate::obj::ObjMesh;
use crate::prim::{Prim, Sphere, Tri};
use crate::scene::{Background, Scene};
use crate::vec::Vec3;

/// Two triangles forming a quad `a, b, c, d`; the normal is `(b - a) x (c - a)`.
fn quad(out: &mut Vec<Prim>, a: Vec3, b: Vec3, c: Vec3, d: Vec3, mat: u32) {
    out.push(Prim::Tri(Tri::new(a, b, c, None, mat)));
    out.push(Prim::Tri(Tri::new(a, c, d, None, mat)));
}

/// Axis-aligned box, rotated about the y axis through its own centre.
fn add_box(out: &mut Vec<Prim>, min: Vec3, max: Vec3, rot_y_deg: f32, mat: u32) {
    let c = (min + max) * 0.5;
    let (s, co) = rot_y_deg.to_radians().sin_cos();
    let p = |x: f32, y: f32, z: f32| -> Vec3 {
        let d = Vec3::new(x, y, z) - c;
        c + Vec3::new(co * d.x + s * d.z, d.y, -s * d.x + co * d.z)
    };
    let (x0, x1) = (min.x, max.x);
    let (y0, y1) = (min.y, max.y);
    let (z0, z1) = (min.z, max.z);
    quad(out, p(x1, y0, z0), p(x1, y1, z0), p(x1, y1, z1), p(x1, y0, z1), mat);
    quad(out, p(x0, y0, z0), p(x0, y0, z1), p(x0, y1, z1), p(x0, y1, z0), mat);
    quad(out, p(x0, y1, z0), p(x0, y1, z1), p(x1, y1, z1), p(x1, y1, z0), mat);
    quad(out, p(x0, y0, z0), p(x1, y0, z0), p(x1, y0, z1), p(x0, y0, z1), mat);
    quad(out, p(x0, y0, z1), p(x1, y0, z1), p(x1, y1, z1), p(x0, y1, z1), mat);
    quad(out, p(x0, y0, z0), p(x0, y1, z0), p(x1, y1, z0), p(x1, y0, z0), mat);
}

/// The classic Cornell box: one area light, coloured walls, two blocks.
pub fn cornell(aspect: f32) -> (Scene, Camera) {
    let white = Material::Diffuse {
        color: Vec3::new(0.75, 0.75, 0.75),
    };
    let red = Material::Diffuse {
        color: Vec3::new(0.65, 0.06, 0.05),
    };
    let green = Material::Diffuse {
        color: Vec3::new(0.12, 0.45, 0.15),
    };
    let lamp = Material::Emissive {
        color: Vec3::ONE,
        strength: 14.0,
    };
    let block = Material::Diffuse {
        color: Vec3::new(0.8, 0.8, 0.8),
    };
    let materials = vec![white, red, green, lamp, block];
    let mut prims = Vec::new();
    // Room: x in [-1, 1], y in [0, 2], z in [-1, 1]; the front (z = -1) is open.
    quad(
        &mut prims,
        Vec3::new(-1.0, 0.0, -1.0),
        Vec3::new(-1.0, 0.0, 1.0),
        Vec3::new(1.0, 0.0, 1.0),
        Vec3::new(1.0, 0.0, -1.0),
        0,
    );
    quad(
        &mut prims,
        Vec3::new(-1.0, 2.0, -1.0),
        Vec3::new(1.0, 2.0, -1.0),
        Vec3::new(1.0, 2.0, 1.0),
        Vec3::new(-1.0, 2.0, 1.0),
        0,
    );
    quad(
        &mut prims,
        Vec3::new(-1.0, 0.0, 1.0),
        Vec3::new(1.0, 0.0, 1.0),
        Vec3::new(1.0, 2.0, 1.0),
        Vec3::new(-1.0, 2.0, 1.0),
        0,
    );
    quad(
        &mut prims,
        Vec3::new(-1.0, 0.0, -1.0),
        Vec3::new(-1.0, 2.0, -1.0),
        Vec3::new(-1.0, 2.0, 1.0),
        Vec3::new(-1.0, 0.0, 1.0),
        1,
    );
    quad(
        &mut prims,
        Vec3::new(1.0, 0.0, -1.0),
        Vec3::new(1.0, 0.0, 1.0),
        Vec3::new(1.0, 2.0, 1.0),
        Vec3::new(1.0, 2.0, -1.0),
        2,
    );
    // Ceiling light, facing down.
    let (l, h, y) = (0.3f32, 0.3f32, 1.999f32);
    quad(
        &mut prims,
        Vec3::new(-l, y, -h),
        Vec3::new(l, y, -h),
        Vec3::new(l, y, h),
        Vec3::new(-l, y, h),
        3,
    );
    add_box(
        &mut prims,
        Vec3::new(-0.63, 0.0, 0.03),
        Vec3::new(-0.08, 1.2, 0.58),
        18.0,
        4,
    );
    add_box(
        &mut prims,
        Vec3::new(0.05, 0.0, -0.6),
        Vec3::new(0.65, 0.6, 0.0),
        -18.0,
        4,
    );

    let camera = Camera::new(
        Vec3::new(0.0, 1.0, -3.6),
        Vec3::new(0.0, 1.0, 0.0),
        Vec3::Y,
        40.0,
        aspect,
    );
    (Scene::new(prims, materials, Background::Black), camera)
}

/// Outdoor scene: sky, a checker floor and one sphere of every material.
pub fn spheres(aspect: f32) -> (Scene, Camera) {
    let materials = vec![
        Material::Checker {
            a: Vec3::new(0.75, 0.75, 0.75),
            b: Vec3::new(0.22, 0.22, 0.24),
            scale: 1.2,
        },
        Material::Dielectric {
            color: Vec3::ONE,
            ior: 1.5,
        },
        Material::Metal {
            color: Vec3::new(1.0, 0.77, 0.34),
            roughness: 0.06,
        },
        Material::Coat {
            base: Vec3::new(0.55, 0.04, 0.05),
            roughness: 0.08,
            ior: 1.5,
        },
        Material::Metal {
            color: Vec3::new(0.9, 0.9, 0.92),
            roughness: 0.35,
        },
        Material::Diffuse {
            color: Vec3::new(0.15, 0.35, 0.75),
        },
        Material::Emissive {
            color: Vec3::new(1.0, 0.95, 0.85),
            strength: 9.0,
        },
    ];
    let mut prims = vec![
        Prim::Sphere(Sphere {
            center: Vec3::new(-1.25, 1.0, 0.0),
            radius: 1.0,
            mat: 1,
        }),
        Prim::Sphere(Sphere {
            center: Vec3::new(1.2, 1.0, 0.2),
            radius: 1.0,
            mat: 2,
        }),
        Prim::Sphere(Sphere {
            center: Vec3::new(0.0, 0.55, 1.6),
            radius: 0.55,
            mat: 3,
        }),
        Prim::Sphere(Sphere {
            center: Vec3::new(-2.6, 0.5, 1.4),
            radius: 0.5,
            mat: 4,
        }),
        Prim::Sphere(Sphere {
            center: Vec3::new(2.7, 0.5, 1.5),
            radius: 0.5,
            mat: 5,
        }),
        Prim::Sphere(Sphere {
            center: Vec3::new(2.0, 4.5, 6.0),
            radius: 1.2,
            mat: 6,
        }),
    ];
    let f = 60.0;
    quad(
        &mut prims,
        Vec3::new(-f, 0.0, -f),
        Vec3::new(-f, 0.0, f),
        Vec3::new(f, 0.0, f),
        Vec3::new(f, 0.0, -f),
        0,
    );
    let background = Background::Sky {
        zenith: Vec3::new(0.25, 0.45, 0.95),
        horizon: Vec3::new(0.8, 0.88, 1.0),
        ground: Vec3::new(0.3, 0.3, 0.3),
    };
    let camera = Camera::new(
        Vec3::new(0.0, 1.7, -6.2),
        Vec3::new(0.0, 0.95, 0.4),
        Vec3::Y,
        40.0,
        aspect,
    );
    (Scene::new(prims, materials, background), camera)
}

fn named_material(name: &str) -> Material {
    let key = name.to_ascii_lowercase();
    if key.contains("glass") || key.contains("dielectric") {
        Material::Dielectric {
            color: Vec3::ONE,
            ior: 1.5,
        }
    } else if key.contains("metal") || key.contains("gold") || key.contains("silver") {
        Material::Metal {
            color: if key.contains("gold") {
                Vec3::new(1.0, 0.77, 0.34)
            } else {
                Vec3::new(0.92, 0.92, 0.94)
            },
            roughness: 0.15,
        }
    } else if key.contains("coat") || key.contains("paint") {
        Material::Coat {
            base: Vec3::new(0.6, 0.08, 0.06),
            roughness: 0.08,
            ior: 1.5,
        }
    } else {
        Material::Diffuse {
            color: Vec3::new(0.72, 0.72, 0.72),
        }
    }
}

/// An OBJ mesh standing on a checker floor under a sky.
/// `mat` overrides the material for the whole mesh when it is not empty.
pub fn obj_scene(mesh: &ObjMesh, aspect: f32, mat: &str) -> (Scene, Camera) {
    let mut materials = vec![
        Material::Checker {
            a: Vec3::new(0.75, 0.75, 0.75),
            b: Vec3::new(0.22, 0.22, 0.24),
            scale: 1.2,
        },
    ];
    let mut names: Vec<String> = mesh.materials.clone();
    if names.is_empty() {
        names.push(String::new());
    }
    if !mat.is_empty() {
        materials.push(named_material(mat));
        let idx = (materials.len() - 1) as u32;
        let prims = mesh.build_prims(&|_| idx);
        return finish_obj(prims, materials, aspect);
    }
    for n in &names {
        materials.push(named_material(n));
    }
    let base = materials.len() - names.len();
    let prims = mesh.build_prims(&|name| {
        let i = names.iter().position(|n| n == name).unwrap_or(0);
        (base + i) as u32
    });
    finish_obj(prims, materials, aspect)
}

fn finish_obj(mut prims: Vec<Prim>, materials: Vec<Material>, aspect: f32) -> (Scene, Camera) {
    let f = 60.0;
    quad(
        &mut prims,
        Vec3::new(-f, 0.0, -f),
        Vec3::new(-f, 0.0, f),
        Vec3::new(f, 0.0, f),
        Vec3::new(f, 0.0, -f),
        0,
    );
    let background = Background::Sky {
        zenith: Vec3::new(0.25, 0.45, 0.95),
        horizon: Vec3::new(0.8, 0.88, 1.0),
        ground: Vec3::new(0.3, 0.3, 0.3),
    };
    let camera = Camera::new(
        Vec3::new(0.0, 1.3, -3.4),
        Vec3::new(0.0, 0.95, 0.0),
        Vec3::Y,
        40.0,
        aspect,
    );
    (Scene::new(prims, materials, background), camera)
}
