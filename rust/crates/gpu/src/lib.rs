//! Rays use origin + t * direction. Weights correspond to vertices A and B.
//! All distances are in model units for unit-length directions.
mod bvh;
mod card;
pub mod cpu;
mod scene;

pub use bvh::Bvh;
use bytemuck::{Pod, Zeroable};
pub use card::Card;
use glam::Vec3;
pub use scene::{Batch, Scene};
pub use wgpu;

#[derive(Debug, thiserror::Error)]
pub enum Error {
    #[error(
        "No compatible adapter. Update your Vulkan or DirectX 12 driver or use the CPU caster."
    )]
    NoCard,
    #[error("Graphics error: {0}. Reopen the device or use the CPU caster.")]
    Device(String),
    #[error("Invalid input: {0}")]
    Input(&'static str),
    #[error("Scene exceeds the storage buffer limit. Use a smaller mesh or the CPU caster.")]
    Limit,
}

pub type Result<T> = std::result::Result<T, Error>;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[repr(u32)]
pub enum Cull {
    #[default]
    None,
    /// Ignore dot(normal, direction) >= 0.
    Back,
    /// Ignore dot(normal, direction) <= 0.
    Front,
}

/// Exclude a face if any of its bits intersect exclude.
#[derive(Clone, Copy, Debug, Default)]
pub struct Filter {
    /// Opt in to f64 or compensated projection on the card.
    pub exact: bool,
    pub exclude: u32,
    pub cull: Cull,
}

#[derive(Clone, Copy, Debug, Pod, Zeroable)]
#[repr(C)]
pub struct Ray {
    pub origin: Vec3,
    pub near: f32,
    pub direction: Vec3,
    pub far: f32,
}

#[derive(Clone, Copy, Debug)]
pub enum Query {
    First,
    K(u32),
    Any,
    /// Ray origin is the point, far is the inclusive radius. Direction only controls culling.
    Nearest,
}

impl Query {
    fn count(self) -> Result<usize> {
        match self {
            Self::K(k @ 1..=8) => Ok(k as usize),
            Self::K(_) => Err(Error::Input("choose 1 to 8 hits")),
            _ => Ok(1),
        }
    }
}

/// Pixel (0,0) starts at ray.origin. Columns increase rightward, rows upward.
#[derive(Clone, Copy, Debug)]
pub struct Camera {
    pub ray: Ray,
    pub right: Vec3,
    pub up: Vec3,
    pub step: f32,
    pub width: u32,
    pub height: u32,
}

#[derive(Clone, Copy, Debug, Pod, Zeroable, PartialEq)]
#[repr(C)]
pub struct Hit {
    pub face: u32,
    pub w: [f32; 2],
    pub t: f32,
}

impl Hit {
    pub const MISS: Self = Self {
        face: u32::MAX,
        w: [0.; 2],
        t: f32::INFINITY,
    };
    pub fn found(self) -> bool {
        self.face != u32::MAX
    }
}

#[cfg(test)]
mod tests;

/// Extend with a compute entry point that calls trace(ray,0u,exclude,cull,index).
/// Bind scene geometry at 0..2, Params at 3 and a writable Hit array at 4.
pub const TRACE: &str = concat!(
    "alias Real = f32; const compensate=false; const adaptive=false; ",
    include_str!("cast.wgsl")
);

/// Process peak committed bytes on Windows.
pub fn peak_commit() -> usize {
    #[cfg(windows)]
    unsafe {
        use windows::Win32::System::{ProcessStatus::*, Threading::GetCurrentProcess};
        let mut counters = PROCESS_MEMORY_COUNTERS::default();
        if GetProcessMemoryInfo(
            GetCurrentProcess(),
            &mut counters,
            size_of::<PROCESS_MEMORY_COUNTERS>() as u32,
        )
        .is_ok()
        {
            return counters.PeakPagefileUsage;
        }
    }
    0
}
