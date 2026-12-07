//! Minimal Wavefront OBJ reader: positions, vertex normals and faces
//! (triangles, quads and convex polygons are triangulated as a fan).

use crate::prim::{Prim, Tri};
use crate::vec::Vec3;

#[derive(Clone, Copy, Debug)]
pub struct ObjTri {
    pub v: [usize; 3],
    pub n: Option<[usize; 3]>,
    /// Index into `ObjMesh::materials`.
    pub mat: usize,
}

#[derive(Clone, Debug, Default)]
pub struct ObjMesh {
    pub positions: Vec<Vec3>,
    pub normals: Vec<Vec3>,
    pub tris: Vec<ObjTri>,
    /// Material names in the order `usemtl` introduced them.
    pub materials: Vec<String>,
}

fn parse_f32(tok: &str, what: &str) -> Result<f32, String> {
    tok.parse::<f32>()
        .map_err(|_| format!("bad {what} '{tok}'"))
}

/// Resolve an OBJ index: positive is 1-based, negative counts from the end.
fn resolve(idx: i64, len: usize) -> Option<usize> {
    if idx > 0 {
        let i = idx as usize - 1;
        if i < len {
            Some(i)
        } else {
            None
        }
    } else if idx < 0 {
        len.checked_sub((-idx) as usize)
    } else {
        None
    }
}

pub fn load(path: &str) -> Result<ObjMesh, String> {
    let text = std::fs::read_to_string(path).map_err(|e| format!("{path}: {e}"))?;
    parse(&text)
}

pub fn parse(text: &str) -> Result<ObjMesh, String> {
    let mut mesh = ObjMesh::default();
    let mut cur_mat = 0usize;

    for (ln, raw) in text.lines().enumerate() {
        let line = raw.split('#').next().unwrap_or("").trim();
        if line.is_empty() {
            continue;
        }
        let mut it = line.split_whitespace();
        let at = |what: &str| format!("line {}: expected {what}", ln + 1);
        match it.next().unwrap_or("") {
            "v" | "vn" => {
                let toks: Vec<&str> = it.collect();
                if toks.len() != 3 {
                    return Err(at("3 components"));
                }
                let mut p = [0.0f32; 3];
                for k in 0..3 {
                    p[k] = parse_f32(toks[k], "float")?;
                }
                let v = Vec3::new(p[0], p[1], p[2]);
                if line.starts_with("vn") {
                    mesh.normals.push(v.normalize());
                } else {
                    mesh.positions.push(v);
                }
            }
            "usemtl" => {
                let name = it.next().ok_or_else(|| at("a material name"))?;
                cur_mat = match mesh.materials.iter().position(|m| m == name) {
                    Some(i) => i,
                    None => {
                        mesh.materials.push(name.to_string());
                        mesh.materials.len() - 1
                    }
                };
            }
            "f" => {
                let mut v = Vec::new();
                let mut n = Vec::new();
                for tok in it {
                    let mut parts = tok.split('/');
                    let vi = parts
                        .next()
                        .and_then(|s| s.parse::<i64>().ok())
                        .and_then(|i| resolve(i, mesh.positions.len()))
                        .ok_or_else(|| format!("line {}: bad vertex index '{tok}'", ln + 1))?;
                    v.push(vi);
                    // Only the normal field matters; texture coordinates are skipped.
                    if let Some(ni) = parts.nth(1).filter(|s| !s.is_empty()) {
                        let ni = ni
                            .parse::<i64>()
                            .ok()
                            .and_then(|i| resolve(i, mesh.normals.len()))
                            .ok_or_else(|| format!("line {}: bad normal index '{tok}'", ln + 1))?;
                        n.push(ni);
                    }
                }
                if v.len() < 3 {
                    return Err(at("at least 3 vertices"));
                }
                let has_n = n.len() == v.len();
                for k in 1..v.len() - 1 {
                    mesh.tris.push(ObjTri {
                        v: [v[0], v[k], v[k + 1]],
                        n: if has_n {
                            Some([n[0], n[k], n[k + 1]])
                        } else {
                            None
                        },
                        mat: cur_mat,
                    });
                }
            }
            // vt, o, g, s, mtllib ... are ignored on purpose.
            _ => {}
        }
    }
    Ok(mesh)
}

impl ObjMesh {
    pub fn scale(&mut self, s: f32) {
        for p in &mut self.positions {
            *p = *p * s;
        }
    }

    pub fn translate(&mut self, t: Vec3) {
        for p in &mut self.positions {
            *p = *p + t;
        }
    }

    /// Rotate positions and normals about the y axis through `pivot`.
    pub fn rotate_y(&mut self, radians: f32, pivot: Vec3) {
        let (s, c) = radians.sin_cos();
        let rot = |v: Vec3| -> Vec3 {
            let d = v - pivot;
            pivot + Vec3::new(c * d.x + s * d.z, d.y, -s * d.x + c * d.z)
        };
        for p in &mut self.positions {
            *p = rot(*p);
        }
        for n in &mut self.normals {
            *n = (rot(pivot + *n) - pivot).normalize();
        }
    }

    /// Axis-aligned bounds of the positions, or `None` when the mesh is empty.
    pub fn bounds(&self) -> Option<(Vec3, Vec3)> {
        let mut b = crate::ray::Aabb::EMPTY;
        for p in &self.positions {
            b = b.union_point(*p);
        }
        if b.min.x.is_finite() {
            Some((b.min, b.max))
        } else {
            None
        }
    }

    /// Center the mesh on the origin and scale it to fit a unit sphere.
    pub fn normalize(&mut self) {
        if let Some((min, max)) = self.bounds() {
            let center = (min + max) * 0.5;
            let radius = ((max - min).length() * 0.5).max(1e-6);
            for p in &mut self.positions {
                *p = (*p - center) * (1.0 / radius);
            }
        }
    }

    /// Turn the triangles into primitives. `mat_of` maps a material name
    /// (empty string when the file has no `usemtl`) to a scene material.
    pub fn build_prims(&self, mat_of: &dyn Fn(&str) -> u32) -> Vec<Prim> {
        self.tris
            .iter()
            .map(|t| {
                let normals = t.n.map(|n| {
                    [
                        self.normals[n[0]],
                        self.normals[n[1]],
                        self.normals[n[2]],
                    ]
                });
                Prim::Tri(Tri::new(
                    self.positions[t.v[0]],
                    self.positions[t.v[1]],
                    self.positions[t.v[2]],
                    normals,
                    mat_of(self.materials.get(t.mat).map(|s| s.as_str()).unwrap_or("")),
                ))
            })
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const SQUARE: &str = "\
# a quad and a triangle
v -1 0 -1
v  1 0 -1
v  1 0  1
v -1 0  1
vn 0 1 0
usemtl floor
f 1/1 2/2 3/3 4/4
usemtl red
f -4 -3 -2
";

    #[test]
    fn quads_and_negative_indices() {
        let m = parse(SQUARE).unwrap();
        assert_eq!(m.positions.len(), 4);
        assert_eq!(m.normals.len(), 1);
        assert_eq!(m.materials, vec!["floor", "red"]);
        assert_eq!(m.tris.len(), 3);
        assert_eq!(m.tris[0].mat, 0);
        assert!(m.tris[0].n.is_some());
        assert_eq!(m.tris[2].mat, 1);
        assert_eq!(m.tris[2].v, [0, 1, 2]);
        assert!(m.tris[2].n.is_none());
    }

    #[test]
    fn rejected_input() {
        assert!(parse("v 1 2").is_err());
        assert!(parse("f 1 2 3").is_err());
        assert!(parse("v 0 0 0\nv 1 0 0\nv 0 1 0\nf 1 2 9").is_err());
        assert!(parse("f 1 2").is_err());
    }

    #[test]
    fn transforms() {
        let mut m = parse(SQUARE).unwrap();
        let (min, max) = m.bounds().unwrap();
        assert_eq!(min, Vec3::new(-1.0, 0.0, -1.0));
        assert_eq!(max, Vec3::new(1.0, 0.0, 1.0));
        m.scale(2.0);
        assert_eq!(m.bounds().unwrap().1, Vec3::new(2.0, 0.0, 2.0));
        m.translate(Vec3::Y);
        assert_eq!(m.bounds().unwrap().0.y, 1.0);
        m.rotate_y(std::f32::consts::FRAC_PI_2, Vec3::ZERO);
        let (min, max) = m.bounds().unwrap();
        assert!((max.x - 2.0).abs() < 1e-5 && (min.x + 2.0).abs() < 1e-5);
        m.normalize();
        let (min, max) = m.bounds().unwrap();
        assert!(((max - min).length() - 2.0).abs() < 1e-4);
    }

    #[test]
    fn prims_get_materials_by_name() {
        let m = parse(SQUARE).unwrap();
        let prims = m.build_prims(&|name| if name == "red" { 7 } else { 3 });
        assert_eq!(prims.len(), 3);
        assert_eq!(prims[0].material(), 3);
        assert_eq!(prims[2].material(), 7);
    }
}
