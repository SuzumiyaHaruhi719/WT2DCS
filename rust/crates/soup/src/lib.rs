//! What the steps hand to each other: triangles with names, pictures, texel lists.
//!
//! Axes: x forward, y left, z up, metres (DCS as Blender shows it). Texture coordinates: v counts from below, 0..1; row = (1 - v) * height.

use glam::{Vec2, Vec3};

/// Triangles without shared corners. All lists have one entry per triangle.
#[derive(Default, Clone, Debug)]
pub struct Mesh {
    pub p: Vec<[Vec3; 3]>,
    pub uv: Vec<[Vec2; 3]>,
    /// Second coordinates (DCS's decal sheet); empty when the model has none, NaN where a triangle has none.
    pub uv1: Vec<[Vec2; 3]>,
    /// Index into `mats`.
    pub mat: Vec<u16>,
    /// Index into `parts`.
    pub part: Vec<u32>,
    /// Not in sight when everything is at rest (broken parts, ladders). Empty: none.
    pub hidden: Vec<bool>,
    pub mats: Vec<String>,
    pub parts: Vec<String>,
}

impl Mesh {
    pub fn len(&self) -> usize {
        self.p.len()
    }

    pub fn is_empty(&self) -> bool {
        self.p.is_empty()
    }

    /// Unit normal by the order of the corners; zero for a triangle without area.
    pub fn normal(&self, i: usize) -> Vec3 {
        let [a, b, c] = self.p[i];
        (b - a).cross(c - a).normalize_or_zero()
    }
}

/// A picture, 8 bits per channel, first row at the top.
#[derive(Default, Clone, Debug)]
pub struct Picture<const N: usize> {
    pub width: u32,
    pub height: u32,
    pub px: Vec<[u8; N]>,
}

pub type Rgb = Picture<3>;
pub type Rgba = Picture<4>;

/// Where a surface lies: the four groups a texel's owner can belong to. Order as in the reference.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
#[repr(u8)]
pub enum Side {
    LeftUpper,
    LeftLower,
    RightUpper,
    RightLower,
}

/// Where a ray met a model. The place is `a * w[0] + b * w[1] + c * (1 - w[0] - w[1])`.
#[derive(Clone, Copy, Debug)]
pub struct Hit {
    pub face: u32,
    pub w: [f32; 2],
    pub t: f32,
}
