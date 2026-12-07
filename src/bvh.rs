//! Bounding volume hierarchy with a binned surface area heuristic build.
//!
//! The tree is stored flat: leaves reference a range of primitive indices in
//! `order`, which is permuted in place during the build so that every leaf
//! owns a contiguous slice.

use crate::prim::{Hit, Prim};
use crate::ray::{Aabb, Ray};
use crate::vec::Vec3;

const LEAF_SIZE: usize = 4;
const BINS: usize = 16;
const STACK_SIZE: usize = 96;

#[derive(Clone, Copy, Debug)]
struct BvhNode {
    bounds: Aabb,
    left: u32,
    right: u32,
    /// First index into `Bvh::order`.
    first: u32,
    /// Number of primitives in this leaf; zero for inner nodes.
    count: u32,
    leaf: bool,
}

impl BvhNode {
    #[inline(always)]
    fn is_leaf(&self) -> bool {
        self.leaf
    }
}

pub struct Bvh {
    nodes: Vec<BvhNode>,
    order: Vec<u32>,
}

/// Build statistics, handy for a quick sanity check.
#[derive(Clone, Copy, Debug)]
pub struct BvhStats {
    pub nodes: usize,
    pub leaves: usize,
    pub max_depth: usize,
}

struct Builder {
    bounds: Vec<Aabb>,
    centroids: Vec<Vec3>,
    nodes: Vec<BvhNode>,
    order: Vec<u32>,
    max_depth: usize,
}

impl Bvh {
    pub fn build(prims: &[Prim]) -> Bvh {
        if prims.is_empty() {
            // A single empty leaf keeps the traversal loops branch-free.
            return Bvh {
                nodes: vec![BvhNode {
                    bounds: Aabb::EMPTY,
                    left: 0,
                    right: 0,
                    first: 0,
                    count: 0,
                    leaf: true,
                }],
                order: Vec::new(),
            };
        }
        let n = prims.len();
        let mut builder = Builder {
            bounds: prims.iter().map(|p| p.bounds()).collect(),
            centroids: prims.iter().map(|p| p.centroid()).collect(),
            nodes: Vec::with_capacity(2 * n.max(1)),
            order: Vec::with_capacity(n),
            max_depth: 0,
        };
        let mut ids = builder.order.clone();
        builder.build(&mut ids, 1);
        builder.order = ids;
        Bvh {
            nodes: builder.nodes,
            order: builder.order,
        }
    }

    pub fn stats(&self) -> BvhStats {
        let mut leaves = 0;
        let mut max_depth = 0;
        let mut stack = vec![(0u32, 1usize)];
        while let Some((idx, depth)) = stack.pop() {
            let node = &self.nodes[idx as usize];
            max_depth = max_depth.max(depth);
            if node.is_leaf() {
                leaves += 1;
            } else {
                stack.push((node.left, depth + 1));
                stack.push((node.right, depth + 1));
            }
        }
        BvhStats {
            nodes: self.nodes.len(),
            leaves,
            max_depth,
        }
    }

    /// Closest hit along the ray within `[tmin, tmax]`.
    pub fn intersect(&self, prims: &[Prim], ray: &Ray, tmin: f32, tmax: f32) -> Option<Hit> {
        let mut best: Option<Hit> = None;
        let mut closest = tmax;
        let mut stack = [0u32; STACK_SIZE];
        let mut sp = 1;
        stack[0] = 0;

        while sp > 0 {
            sp -= 1;
            let node = &self.nodes[stack[sp] as usize];
            if node.is_leaf() {
                for i in node.first..node.first + node.count {
                    let id = self.order[i as usize];
                    if let Some(mut h) = prims[id as usize].intersect(ray, tmin, closest) {
                        h.prim = id;
                        closest = h.t;
                        best = Some(h);
                    }
                }
            } else {
                let l = &self.nodes[node.left as usize];
                let r = &self.nodes[node.right as usize];
                let hl = l.bounds.hit(ray, tmin, closest);
                let hr = r.bounds.hit(ray, tmin, closest);
                match (hl, hr) {
                    (Some(a), Some(b)) => {
                        if sp + 2 > STACK_SIZE {
                            continue;
                        }
                        // Visit the nearer child first: push it last.
                        if a.0 <= b.0 {
                            stack[sp] = node.right;
                            stack[sp + 1] = node.left;
                        } else {
                            stack[sp] = node.left;
                            stack[sp + 1] = node.right;
                        }
                        sp += 2;
                    }
                    (Some(_), None) => {
                        stack[sp] = node.left;
                        sp += 1;
                    }
                    (None, Some(_)) => {
                        stack[sp] = node.right;
                        sp += 1;
                    }
                    (None, None) => {}
                }
            }
        }
        best
    }

    /// Any-hit query used for shadow rays.
    pub fn occluded(&self, prims: &[Prim], ray: &Ray, tmin: f32, tmax: f32) -> bool {
        let mut stack = [0u32; STACK_SIZE];
        let mut sp = 1;
        stack[0] = 0;
        while sp > 0 {
            sp -= 1;
            let node = &self.nodes[stack[sp] as usize];
            if node.is_leaf() {
                for i in node.first..node.first + node.count {
                    let id = self.order[i as usize];
                    if prims[id as usize].intersect(ray, tmin, tmax).is_some() {
                        return true;
                    }
                }
            } else {
                let l = &self.nodes[node.left as usize];
                let r = &self.nodes[node.right as usize];
                if l.bounds.hit(ray, tmin, tmax).is_some() {
                    stack[sp] = node.left;
                    sp += 1;
                }
                if r.bounds.hit(ray, tmin, tmax).is_some() {
                    stack[sp] = node.right;
                    sp += 1;
                }
            }
        }
        false
    }
}

impl Builder {
    fn build(&mut self, ids: &mut [u32], depth: usize) -> u32 {
        self.max_depth = self.max_depth.max(depth);
        let node_idx = self.nodes.len() as u32;

        let mut bounds = Aabb::EMPTY;
        let mut cmin = Vec3::splat(f32::INFINITY);
        let mut cmax = Vec3::splat(f32::NEG_INFINITY);
        for &id in ids.iter() {
            let i = id as usize;
            bounds = bounds.union(&self.bounds[i]);
            cmin = cmin.min(self.centroids[i]);
            cmax = cmax.max(self.centroids[i]);
        }

        if ids.len() <= LEAF_SIZE {
            self.push_leaf(node_idx, bounds, ids);
            return node_idx;
        }

        // Binned SAH over all three axes at once.
        let mut best_cost = f32::INFINITY;
        let mut best: Option<(usize, usize)> = None;
        for axis in 0..3 {
            let lo = cmin.axis(axis);
            let extent = cmax.axis(axis) - lo;
            if extent < 1e-9 {
                continue;
            }
            let scale = BINS as f32 / extent;
            let mut bin_bounds = [Aabb::EMPTY; BINS];
            let mut bin_count = [0u32; BINS];
            for &id in ids.iter() {
                let i = id as usize;
                let b = (((self.centroids[i].axis(axis) - lo) * scale) as usize).min(BINS - 1);
                bin_bounds[b] = bin_bounds[b].union(&self.bounds[i]);
                bin_count[b] += 1;
            }
            let mut right_area = [0.0f32; BINS];
            let mut right_count = [0u32; BINS];
            let mut acc = Aabb::EMPTY;
            let mut cnt = 0u32;
            for i in (1..BINS).rev() {
                acc = acc.union(&bin_bounds[i]);
                cnt += bin_count[i];
                right_area[i] = acc.half_area();
                right_count[i] = cnt;
            }
            acc = Aabb::EMPTY;
            cnt = 0;
            for i in 0..BINS - 1 {
                acc = acc.union(&bin_bounds[i]);
                cnt += bin_count[i];
                if cnt == 0 || right_count[i + 1] == 0 {
                    continue;
                }
                let cost = acc.half_area() * cnt as f32
                    + right_area[i + 1] * right_count[i + 1] as f32;
                if cost < best_cost {
                    best_cost = cost;
                    best = Some((axis, i));
                }
            }
        }

        let mid = match best {
            Some((axis, split)) => {
                let lo = cmin.axis(axis);
                let extent = cmax.axis(axis) - lo;
                let scale = BINS as f32 / extent;
                let centroids = &self.centroids;
                let bin_of = |id: u32| -> usize {
                    (((centroids[id as usize].axis(axis) - lo) * scale) as usize).min(BINS - 1)
                };
                // Two-pointer partition: everything with bin <= split goes left.
                let mut i = 0;
                let mut j = ids.len();
                while i < j {
                    if bin_of(ids[i]) <= split {
                        i += 1;
                    } else {
                        j -= 1;
                        ids.swap(i, j);
                    }
                }
                i
            }
            None => 0,
        };

        let mid = if mid == 0 || mid == ids.len() {
            // Degenerate case (coincident centroids): split by the median
            // along the widest axis so the recursion always makes progress.
            let d = cmax - cmin;
            let axis = if d.x > d.y && d.x > d.z {
                0
            } else if d.y > d.z {
                1
            } else {
                2
            };
            let centroids = &self.centroids;
            ids.sort_unstable_by(|a, b| {
                centroids[*a as usize]
                    .axis(axis)
                    .partial_cmp(&centroids[*b as usize].axis(axis))
                    .unwrap_or(std::cmp::Ordering::Equal)
            });
            ids.len() / 2
        } else {
            mid
        };

        // Reserve this node, then fill it once both children exist.
        self.nodes.push(BvhNode {
            bounds,
            left: 0,
            right: 0,
            first: 0,
            count: 0,
            leaf: false,
        });
        let (left_ids, right_ids) = ids.split_at_mut(mid);
        let left = self.build(left_ids, depth + 1);
        let right = self.build(right_ids, depth + 1);
        self.nodes[node_idx as usize].left = left;
        self.nodes[node_idx as usize].right = right;
        node_idx
    }

    fn push_leaf(&mut self, node_idx: u32, bounds: Aabb, ids: &[u32]) {
        let first = self.order.len() as u32;
        self.order.extend_from_slice(ids);
        let node = BvhNode {
            bounds,
            left: 0,
            right: 0,
            first,
            count: ids.len() as u32,
            leaf: true,
        };
        if node_idx as usize == self.nodes.len() {
            self.nodes.push(node);
        } else {
            self.nodes[node_idx as usize] = node;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::prim::{Sphere, Tri};
    use crate::rng::Rng;

    fn sphere(c: Vec3, r: f32) -> Prim {
        Prim::Sphere(Sphere {
            center: c,
            radius: r,
            mat: 0,
        })
    }

    #[test]
    fn empty_scene() {
        let bvh = Bvh::build(&[]);
        let r = Ray::new(Vec3::ZERO, Vec3::Z);
        assert!(bvh.intersect(&[], &r, 1e-4, 1e30).is_none());
        assert!(!bvh.occluded(&[], &r, 1e-4, 1e30));
    }

    #[test]
    fn matches_brute_force() {
        let mut rng = Rng::new(42, 42);
        let mut prims = Vec::new();
        for _ in 0..500 {
            let c = Vec3::new(
                rng.range(-10.0, 10.0),
                rng.range(-10.0, 10.0),
                rng.range(-10.0, 10.0),
            );
            if rng.next_f32() < 0.5 {
                prims.push(sphere(c, rng.range(0.2, 1.0)));
            } else {
                let a = c + rng.unit_vector() * 0.5;
                let b = c + rng.unit_vector() * 0.5;
                let d = c + rng.unit_vector() * 0.5;
                prims.push(Prim::Tri(Tri::new(a, b, d, None, 0)));
            }
        }
        let bvh = Bvh::build(&prims);

        for _ in 0..2000 {
            let o = Vec3::new(
                rng.range(-15.0, 15.0),
                rng.range(-15.0, 15.0),
                rng.range(-15.0, 15.0),
            );
            let d = rng.unit_vector();
            let ray = Ray::new(o, d);

            let mut brute: Option<Hit> = None;
            let mut closest = 1e30;
            for (i, p) in prims.iter().enumerate() {
                if let Some(mut h) = p.intersect(&ray, 1e-4, closest) {
                    h.prim = i as u32;
                    closest = h.t;
                    brute = Some(h);
                }
            }
            match (bvh.intersect(&prims, &ray, 1e-4, 1e30), brute) {
                (None, None) => {}
                (Some(a), Some(b)) => {
                    assert_eq!(a.prim, b.prim);
                    assert!((a.t - b.t).abs() < 1e-5);
                }
                (a, b) => panic!("mismatch: bvh={:?} brute={:?}", a.map(|h| h.t), b.map(|h| h.t)),
            }
            assert_eq!(
                bvh.occluded(&prims, &ray, 1e-4, 1e30),
                brute.is_some()
            );
        }
    }

    #[test]
    fn coincident_prims_still_build() {
        let prims: Vec<Prim> = (0..64).map(|_| sphere(Vec3::ZERO, 1.0)).collect();
        let bvh = Bvh::build(&prims);
        let r = Ray::new(Vec3::new(0.0, 0.0, -5.0), Vec3::Z);
        let h = bvh.intersect(&prims, &r, 1e-4, 1e30).unwrap();
        assert!((h.t - 4.0).abs() < 1e-4);
        assert!(bvh.stats().max_depth < 64);
    }
}
