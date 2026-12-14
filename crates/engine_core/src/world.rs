//! Authoritative 3D Voxel World with runtime-morphable GraphicsProfile, TextureBank, and CustomMeshRegistry.

use crate::block::{BlockRegistry, BlockStateId};
use crate::chunk::CubicChunk;
use crate::coords::{BlockPos, ChunkPos, Face};
use crate::textures::TextureBank;
use glam::{DVec3, Vec3};
use neurocraft_protocol::{
    CHUNK_AXIS, CHUNK_VOLUME, CustomMeshUpload, DynamicEntityDef, EnvironmentState,
    GraphicsProfile,
};
use std::collections::{HashMap, HashSet};

#[derive(Debug, Clone, Copy)]
pub struct RaycastHit {
    pub block_pos: BlockPos,
    pub adjacent_pos: BlockPos,
    pub face: Face,
    pub block_id: BlockStateId,
    pub distance: f64,
}

pub struct World {
    pub registry: BlockRegistry,
    pub textures: TextureBank,
    pub custom_meshes: HashMap<u16, CustomMeshUpload>,
    pub graphics: GraphicsProfile,
    pub environment: EnvironmentState,
    chunks: HashMap<ChunkPos, CubicChunk>,
    dirty_chunks: HashSet<ChunkPos>,
    pub entities: HashMap<u64, DynamicEntityDef>,
    pub director_log: Vec<(String, String)>,
}

impl Default for World {
    fn default() -> Self {
        Self::new()
    }
}

impl World {
    pub fn new() -> Self {
        Self {
            registry: BlockRegistry::with_builtin_defaults(),
            textures: TextureBank::with_vanilla_plus_defaults(),
            custom_meshes: HashMap::new(),
            graphics: GraphicsProfile::vanilla_plus(),
            environment: EnvironmentState::default(),
            chunks: HashMap::new(),
            dirty_chunks: HashSet::new(),
            entities: HashMap::new(),
            director_log: Vec::new(),
        }
    }

    #[inline]
    pub fn chunk_count(&self) -> usize {
        self.chunks.len()
    }

    #[inline]
    pub fn has_chunk(&self, pos: ChunkPos) -> bool {
        self.chunks.contains_key(&pos)
    }

    #[inline]
    pub fn get_chunk(&self, pos: ChunkPos) -> Option<&CubicChunk> {
        self.chunks.get(&pos)
    }

    pub fn insert_chunk_tensor(&mut self, pos: ChunkPos, raw: &[u16; CHUNK_VOLUME]) {
        let chunk = CubicChunk::from_dense_tensor(pos, raw);
        self.chunks.insert(pos, chunk);
        self.mark_chunk_and_neighbors_dirty(pos);
    }

    /// Marks every loaded non-empty chunk dirty so a live graphics/mesh profile swap re-meshes the world.
    pub fn mark_all_chunks_dirty(&mut self) {
        let keys: Vec<ChunkPos> = self.chunks.keys().copied().collect();
        for pos in keys {
            self.mark_dirty(pos);
        }
    }

    fn mark_chunk_and_neighbors_dirty(&mut self, pos: ChunkPos) {
        self.mark_dirty(pos);
        for [dx, dy, dz] in [
            [1, 0, 0],
            [-1, 0, 0],
            [0, 1, 0],
            [0, -1, 0],
            [0, 0, 1],
            [0, 0, -1],
        ] {
            let npos = pos.offset(dx, dy, dz);
            if self.chunks.contains_key(&npos) {
                self.mark_dirty(npos);
            }
        }
    }

    #[inline]
    pub fn mark_dirty(&mut self, pos: ChunkPos) {
        if let Some(c) = self.chunks.get_mut(&pos) {
            c.dirty_mesh = true;
            self.dirty_chunks.insert(pos);
        }
    }

    pub fn take_dirty_chunks(&mut self, center: ChunkPos, limit: usize) -> Vec<ChunkPos> {
        if self.dirty_chunks.is_empty() {
            return Vec::new();
        }
        let mut all: Vec<ChunkPos> = self.dirty_chunks.iter().copied().collect();
        all.sort_by_key(|c| c.distance_sq(center));
        let count = all.len().min(limit);
        let chosen: Vec<ChunkPos> = all.into_iter().take(count).collect();
        for c in &chosen {
            self.dirty_chunks.remove(c);
            if let Some(chunk) = self.chunks.get_mut(c) {
                chunk.dirty_mesh = false;
            }
        }
        chosen
    }

    #[inline]
    pub fn get_block(&self, pos: BlockPos) -> BlockStateId {
        let (cpos, lx, ly, lz) = pos.to_chunk_and_local();
        self.chunks
            .get(&cpos)
            .map(|c| c.get(lx, ly, lz))
            .unwrap_or(BlockStateId::AIR)
    }

    pub fn set_block(&mut self, pos: BlockPos, state: BlockStateId) -> BlockStateId {
        let (cpos, lx, ly, lz) = pos.to_chunk_and_local();
        let prev = self.get_block(pos);
        if prev == state {
            return prev;
        }

        let chunk = self
            .chunks
            .entry(cpos)
            .or_insert_with(|| CubicChunk::new_empty(cpos));
        chunk.set(lx, ly, lz, state);
        self.dirty_chunks.insert(cpos);

        let last = CHUNK_AXIS - 1;
        if lx == 0 {
            self.mark_dirty(cpos.offset(-1, 0, 0));
        } else if lx == last {
            self.mark_dirty(cpos.offset(1, 0, 0));
        }
        if ly == 0 {
            self.mark_dirty(cpos.offset(0, -1, 0));
        } else if ly == last {
            self.mark_dirty(cpos.offset(0, 1, 0));
        }
        if lz == 0 {
            self.mark_dirty(cpos.offset(0, 0, -1));
        } else if lz == last {
            self.mark_dirty(cpos.offset(0, 0, 1));
        }

        prev
    }

    /// Exact Amanatides & Woo 3D voxel DDA traversal.
    pub fn raycast(&self, origin: DVec3, dir: Vec3, max_dist: f64) -> Option<RaycastHit> {
        let d = DVec3::new(dir.x as f64, dir.y as f64, dir.z as f64).normalize_or_zero();
        if d.length_squared() < 1e-12 {
            return None;
        }

        let mut x = origin.x.floor() as i64;
        let mut y = origin.y.floor() as i64;
        let mut z = origin.z.floor() as i64;

        let step_x = if d.x >= 0.0 { 1i64 } else { -1i64 };
        let step_y = if d.y >= 0.0 { 1i64 } else { -1i64 };
        let step_z = if d.z >= 0.0 { 1i64 } else { -1i64 };

        let t_delta_x = if d.x.abs() > 1e-12 {
            (1.0 / d.x).abs()
        } else {
            f64::INFINITY
        };
        let t_delta_y = if d.y.abs() > 1e-12 {
            (1.0 / d.y).abs()
        } else {
            f64::INFINITY
        };
        let t_delta_z = if d.z.abs() > 1e-12 {
            (1.0 / d.z).abs()
        } else {
            f64::INFINITY
        };

        let mut t_max_x = if d.x >= 0.0 {
            ((x + 1) as f64 - origin.x) * t_delta_x
        } else {
            (origin.x - x as f64) * t_delta_x
        };
        let mut t_max_y = if d.y >= 0.0 {
            ((y + 1) as f64 - origin.y) * t_delta_y
        } else {
            (origin.y - y as f64) * t_delta_y
        };
        let mut t_max_z = if d.z >= 0.0 {
            ((z + 1) as f64 - origin.z) * t_delta_z
        } else {
            (origin.z - z as f64) * t_delta_z
        };

        let mut enter_face = Face::PosY;
        let mut dist = 0.0;

        for _ in 0..512 {
            if dist > max_dist {
                break;
            }
            let cur_pos = BlockPos::new(x, y, z);
            let block_id = self.get_block(cur_pos);
            if !block_id.is_air() && self.registry.is_solid(block_id) {
                let adjacent_pos = cur_pos.neighbor(enter_face);
                return Some(RaycastHit {
                    block_pos: cur_pos,
                    adjacent_pos,
                    face: enter_face,
                    block_id,
                    distance: dist,
                });
            }

            if t_max_x < t_max_y {
                if t_max_x < t_max_z {
                    x += step_x;
                    dist = t_max_x;
                    t_max_x += t_delta_x;
                    enter_face = if step_x > 0 { Face::NegX } else { Face::PosX };
                } else {
                    z += step_z;
                    dist = t_max_z;
                    t_max_z += t_delta_z;
                    enter_face = if step_z > 0 { Face::NegZ } else { Face::PosZ };
                }
            } else if t_max_y < t_max_z {
                y += step_y;
                dist = t_max_y;
                t_max_y += t_delta_y;
                enter_face = if step_y > 0 { Face::NegY } else { Face::PosY };
            } else {
                z += step_z;
                dist = t_max_z;
                t_max_z += t_delta_z;
                enter_face = if step_z > 0 { Face::NegZ } else { Face::PosZ };
            }
        }
        None
    }

    /// Default offline "Vanilla+ Minecraft" scenic world (rolling green hills, oak trees, sandy lake, wooden cabin).
    pub fn populate_vanilla_plus_scene(&mut self, radius_chunks: i32) {
        self.graphics = GraphicsProfile::vanilla_plus();
        self.environment = EnvironmentState::default();

        for cz in -radius_chunks..=radius_chunks {
            for cx in -radius_chunks..=radius_chunks {
                for cy in 0..=1 {
                    let cpos = ChunkPos::new(cx, cy, cz);
                    let origin = cpos.origin_block();
                    let mut raw = Box::new([0u16; CHUNK_VOLUME]);

                    for lz in 0..CHUNK_AXIS {
                        let wz = origin.z + lz as i64;
                        for lx in 0..CHUNK_AXIS {
                            let wx = origin.x + lx as i64;
                            let h = vanilla_terrain_height(wx, wz);
                            for ly in 0..CHUNK_AXIS {
                                let wy = origin.y + ly as i64;
                                let bid = if wy < h - 3 {
                                    1 // cobblestone/stone
                                } else if wy < h {
                                    if h <= 9 { 4 } else { 2 } // sand bed or dirt
                                } else if wy == h {
                                    if h <= 9 { 4 } else { 3 } // sandy beach or grass block
                                } else if wy <= 8 {
                                    5 // clear water lake
                                } else {
                                    0
                                };
                                raw[neurocraft_protocol::voxel_index(lx, ly, lz)] = bid;
                            }
                        }
                    }
                    self.insert_chunk_tensor(cpos, &raw);
                }
            }
        }

        // Plant classic Minecraft-style oak trees on grassy hills
        for &(tx, tz) in &[
            (6i64, -8i64),
            (15, -14),
            (22, -4),
            (10, 6),
            (-4, 10),
            (20, 12),
            (28, -12),
        ] {
            let ground = vanilla_terrain_height(tx, tz);
            if ground >= 10 {
                self.place_oak_tree(tx, ground + 1, tz);
            }
        }

        // Build a cozy oak-plank & cobblestone lakeside cabin with glass windows & glowstone lantern
        let cx = 8i64;
        let cz = -20i64;
        let base_y = vanilla_terrain_height(cx, cz).max(10);
        for dz in -3..=3i64 {
            for dx in -3..=3i64 {
                self.set_block(BlockPos::new(cx + dx, base_y, cz + dz), BlockStateId(1));
                let wall = dx.abs() == 3 || dz.abs() == 3;
                let corner = dx.abs() == 3 && dz.abs() == 3;
                for dy in 1..=4i64 {
                    if corner {
                        self.set_block(
                            BlockPos::new(cx + dx, base_y + dy, cz + dz),
                            BlockStateId(13),
                        );
                    } else if wall {
                        let is_door = dz == -3 && dx == 0 && dy <= 2;
                        let is_window = dy == 2 && (dx == 0 || dz == 0);
                        let bid = if is_door {
                            0
                        } else if is_window {
                            9
                        } else {
                            16
                        };
                        self.set_block(
                            BlockPos::new(cx + dx, base_y + dy, cz + dz),
                            BlockStateId(bid),
                        );
                    } else {
                        self.set_block(
                            BlockPos::new(cx + dx, base_y + dy, cz + dz),
                            BlockStateId::AIR,
                        );
                    }
                }
            }
        }
        // Stepped oak plank pitched roof + warm lantern
        for step in 0..=3i64 {
            let span = 4 - step;
            for dz in -4..=4i64 {
                for dx in -span..=span {
                    self.set_block(
                        BlockPos::new(cx + dx, base_y + 5 + step, cz + dz),
                        BlockStateId(16),
                    );
                }
            }
        }
        self.set_block(BlockPos::new(cx, base_y + 3, cz), BlockStateId(15));
    }

    fn place_oak_tree(&mut self, x: i64, y: i64, z: i64) {
        let trunk_h = 5i64;
        for dy in 2..=3i64 {
            for dz in -2..=2i64 {
                for dx in -2..=2i64 {
                    if dx.abs() == 2 && dz.abs() == 2 && dy == 3 {
                        continue;
                    }
                    self.set_block(BlockPos::new(x + dx, y + dy, z + dz), BlockStateId(14));
                }
            }
        }
        for dy in 4..=5i64 {
            for dz in -1..=1i64 {
                for dx in -1..=1i64 {
                    if dy == 5 && dx.abs() == 1 && dz.abs() == 1 {
                        continue;
                    }
                    self.set_block(BlockPos::new(x + dx, y + dy, z + dz), BlockStateId(14));
                }
            }
        }
        for dy in 0..trunk_h {
            self.set_block(BlockPos::new(x, y + dy, z), BlockStateId(13));
        }
    }
}

fn vanilla_terrain_height(wx: i64, wz: i64) -> i64 {
    let fx = wx as f64 * 0.055;
    let fz = wz as f64 * 0.055;
    let hills = (fx.sin() * 3.8 + fz.cos() * 3.2 + ((fx + fz) * 0.6).sin() * 2.4).round() as i64;
    // Depress negative X into a scenic lakeside cove
    let lake_bias = if wx < -4 {
        ((wx + 4) as f64 * 0.35).max(-5.0).round() as i64
    } else {
        0
    };
    (11 + hills + lake_bias).max(4)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dda_raycast_hits_placed_block_across_chunk_boundary() {
        let mut world = World::new();
        let target = BlockPos::new(32, 100, -1);
        world.set_block(target, BlockStateId(1));

        let hit = world
            .raycast(DVec3::new(29.5, 100.5, -0.5), Vec3::new(1.0, 0.0, 0.0), 10.0)
            .expect("should hit block");
        assert_eq!(hit.block_pos, target);
        assert_eq!(hit.face, Face::NegX);
        assert_eq!(hit.adjacent_pos, BlockPos::new(31, 100, -1));
    }
}
