//! 3D Cubic Chunk (`32x32x32` voxels).

use crate::block::BlockStateId;
use crate::coords::ChunkPos;
use crate::palette::PalettedVolume;
use neurocraft_protocol::CHUNK_VOLUME;

#[derive(Debug, Clone)]
pub struct CubicChunk {
    pub pos: ChunkPos,
    pub voxels: PalettedVolume,
    pub non_air_count: u32,
    pub revision: u64,
    pub dirty_mesh: bool,
}

impl CubicChunk {
    pub fn new_empty(pos: ChunkPos) -> Self {
        Self {
            pos,
            voxels: PalettedVolume::default(),
            non_air_count: 0,
            revision: 0,
            dirty_mesh: false,
        }
    }

    pub fn from_dense_tensor(pos: ChunkPos, raw: &[u16; CHUNK_VOLUME]) -> Self {
        let (voxels, non_air_count) = PalettedVolume::from_dense_u16(raw);
        Self {
            pos,
            voxels,
            non_air_count,
            revision: 1,
            dirty_mesh: non_air_count > 0,
        }
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.non_air_count == 0
    }

    #[inline]
    pub fn get(&self, lx: usize, ly: usize, lz: usize) -> BlockStateId {
        self.voxels.get(lx, ly, lz)
    }

    pub fn set(&mut self, lx: usize, ly: usize, lz: usize, state: BlockStateId) -> bool {
        let prev = self.voxels.set(lx, ly, lz, state);
        if prev == state {
            return false;
        }
        if prev.is_air() && !state.is_air() {
            self.non_air_count += 1;
        } else if !prev.is_air() && state.is_air() {
            self.non_air_count = self.non_air_count.saturating_sub(1);
        }
        self.revision += 1;
        self.dirty_mesh = true;
        true
    }
}
