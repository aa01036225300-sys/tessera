//! 64-bit unlimited world coordinates and 3D cubic chunk coordinates (`32x32x32`).
//!
//! Removes two classic Minecraft limitations:
//! 1. Vertical height limit (`-64..320`) -> replaced by full 3D cubic chunks along Y.
//! 2. 26-bit horizontal Far Lands / precision limit -> full `i64` block coordinates and `f64` positions.

use glam::{DVec3, IVec3};
use neurocraft_protocol::CHUNK_AXIS;
use serde::{Deserialize, Serialize};

pub const CHUNK_SIZE_I64: i64 = CHUNK_AXIS as i64;
pub const CHUNK_SHIFT: u32 = 5; // 2^5 = 32
pub const CHUNK_MASK: i64 = CHUNK_SIZE_I64 - 1;

/// Exact 64-bit integer voxel coordinate anywhere in 3D space (no height limit).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct BlockPos {
    pub x: i64,
    pub y: i64,
    pub z: i64,
}

impl BlockPos {
    #[inline]
    pub const fn new(x: i64, y: i64, z: i64) -> Self {
        Self { x, y, z }
    }

    #[inline]
    pub fn from_dvec3_floor(pos: DVec3) -> Self {
        Self {
            x: pos.x.floor() as i64,
            y: pos.y.floor() as i64,
            z: pos.z.floor() as i64,
        }
    }

    #[inline]
    pub const fn to_array(self) -> [i64; 3] {
        [self.x, self.y, self.z]
    }

    #[inline]
    pub const fn from_array(a: [i64; 3]) -> Self {
        Self::new(a[0], a[1], a[2])
    }

    /// Convert world block coordinate into `(ChunkPos, local_x, local_y, local_z)`.
    #[inline]
    pub const fn to_chunk_and_local(self) -> (ChunkPos, usize, usize, usize) {
        let cx = (self.x >> CHUNK_SHIFT) as i32;
        let cy = (self.y >> CHUNK_SHIFT) as i32;
        let cz = (self.z >> CHUNK_SHIFT) as i32;
        let lx = (self.x & CHUNK_MASK) as usize;
        let ly = (self.y & CHUNK_MASK) as usize;
        let lz = (self.z & CHUNK_MASK) as usize;
        (ChunkPos::new(cx, cy, cz), lx, ly, lz)
    }

    #[inline]
    pub const fn offset(self, dx: i64, dy: i64, dz: i64) -> Self {
        Self::new(self.x + dx, self.y + dy, self.z + dz)
    }

    #[inline]
    pub const fn neighbor(self, face: Face) -> Self {
        let [dx, dy, dz] = face.normal_i64();
        self.offset(dx, dy, dz)
    }
}

/// 3D Cubic Chunk coordinate (`1 chunk = 32x32x32 blocks`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct ChunkPos {
    pub x: i32,
    pub y: i32,
    pub z: i32,
}

impl ChunkPos {
    #[inline]
    pub const fn new(x: i32, y: i32, z: i32) -> Self {
        Self { x, y, z }
    }

    #[inline]
    pub const fn from_array(a: [i32; 3]) -> Self {
        Self::new(a[0], a[1], a[2])
    }

    #[inline]
    pub const fn to_array(self) -> [i32; 3] {
        [self.x, self.y, self.z]
    }

    #[inline]
    pub const fn origin_block(self) -> BlockPos {
        BlockPos::new(
            (self.x as i64) * CHUNK_SIZE_I64,
            (self.y as i64) * CHUNK_SIZE_I64,
            (self.z as i64) * CHUNK_SIZE_I64,
        )
    }

    #[inline]
    pub const fn offset(self, dx: i32, dy: i32, dz: i32) -> Self {
        Self::new(self.x + dx, self.y + dy, self.z + dz)
    }

    #[inline]
    pub fn to_ivec3(self) -> IVec3 {
        IVec3::new(self.x, self.y, self.z)
    }

    /// Squared Chebyshev/Euclidean distance in chunks for streaming priority.
    #[inline]
    pub const fn distance_sq(self, other: Self) -> i64 {
        let dx = (self.x - other.x) as i64;
        let dy = (self.y - other.y) as i64;
        let dz = (self.z - other.z) as i64;
        dx * dx + dy * dy + dz * dz
    }
}

/// Six cardinal voxel directions.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Face {
    PosX = 0,
    NegX = 1,
    PosY = 2,
    NegY = 3,
    PosZ = 4,
    NegZ = 5,
}

impl Face {
    pub const ALL: [Face; 6] = [
        Face::PosX,
        Face::NegX,
        Face::PosY,
        Face::NegY,
        Face::PosZ,
        Face::NegZ,
    ];

    #[inline]
    pub const fn normal_i64(self) -> [i64; 3] {
        match self {
            Face::PosX => [1, 0, 0],
            Face::NegX => [-1, 0, 0],
            Face::PosY => [0, 1, 0],
            Face::NegY => [0, -1, 0],
            Face::PosZ => [0, 0, 1],
            Face::NegZ => [0, 0, -1],
        }
    }

    #[inline]
    pub const fn normal_f32(self) -> [f32; 3] {
        match self {
            Face::PosX => [1.0, 0.0, 0.0],
            Face::NegX => [-1.0, 0.0, 0.0],
            Face::PosY => [0.0, 1.0, 0.0],
            Face::NegY => [0.0, -1.0, 0.0],
            Face::PosZ => [0.0, 0.0, 1.0],
            Face::NegZ => [0.0, 0.0, -1.0],
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn negative_coordinates_map_to_euclidean_chunks() {
        let p = BlockPos::new(-1, -33, 32);
        let (c, lx, ly, lz) = p.to_chunk_and_local();
        assert_eq!(c, ChunkPos::new(-1, -2, 1));
        assert_eq!((lx, ly, lz), (31, 31, 0));
    }
}
