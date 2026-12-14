//! Bit-packed Paletted Voxel Storage (`32x32x32` = 32,768 voxels).
//!
//! Clean-room Rust implementation of Minecraft's `PalettedContainer` concept:
//! - Uniform chunks (`Single`) use **zero heap memory** (e.g., open sky, deep stone, ocean).
//! - Low-variety chunks pack local palette indices into `u64` words (no cross-word spanning,
//!   just like Minecraft 1.16+ for fast branchless bitwise extraction) using 2, 4, or 8 bits.
//! - High-variety chunks (> 256 unique block states in a single `32^3` volume) upgrade to direct `u16`.
//! - Fast dense `u16` array import/export connects directly to the Python neural network's `32^3` tensors.

use crate::block::BlockStateId;
use neurocraft_protocol::{CHUNK_AXIS, CHUNK_VOLUME, voxel_index};

#[derive(Debug, Clone)]
enum StorageRepr {
    /// Entire `32x32x32` chunk contains one block state (0 bytes heap allocation).
    Single(BlockStateId),
    /// Bit-packed indices into `palette` (`bits` in `{2, 4, 8}`).
    Packed {
        bits: u8,
        palette: Vec<BlockStateId>,
        words: Vec<u64>,
    },
    /// Uncompressed fallback when a single `32^3` chunk exceeds 256 unique states.
    Direct(Box<[u16; CHUNK_VOLUME]>),
}

#[derive(Debug, Clone)]
pub struct PalettedVolume {
    repr: StorageRepr,
}

impl Default for PalettedVolume {
    fn default() -> Self {
        Self::new_filled(BlockStateId::AIR)
    }
}

impl PalettedVolume {
    pub const fn new_filled(fill: BlockStateId) -> Self {
        Self {
            repr: StorageRepr::Single(fill),
        }
    }

    #[inline]
    pub fn is_uniform_air(&self) -> bool {
        matches!(self.repr, StorageRepr::Single(id) if id.is_air())
    }

    #[inline]
    pub fn uniform_block(&self) -> Option<BlockStateId> {
        match self.repr {
            StorageRepr::Single(id) => Some(id),
            _ => None,
        }
    }

    #[inline]
    pub fn get(&self, x: usize, y: usize, z: usize) -> BlockStateId {
        debug_assert!(x < CHUNK_AXIS && y < CHUNK_AXIS && z < CHUNK_AXIS);
        self.get_linear(voxel_index(x, y, z))
    }

    #[inline]
    pub fn get_linear(&self, idx: usize) -> BlockStateId {
        match &self.repr {
            StorageRepr::Single(id) => *id,
            StorageRepr::Packed {
                bits,
                palette,
                words,
            } => {
                let per_word = (64 / *bits as usize).max(1);
                let word_idx = idx / per_word;
                let sub_idx = idx % per_word;
                let shift = sub_idx * (*bits as usize);
                let mask = (1u64 << *bits) - 1;
                let pal_idx = ((words[word_idx] >> shift) & mask) as usize;
                palette[pal_idx]
            }
            StorageRepr::Direct(arr) => BlockStateId(arr[idx]),
        }
    }

    /// Sets voxel at `(x, y, z)` and returns the previous `BlockStateId`.
    pub fn set(&mut self, x: usize, y: usize, z: usize, state: BlockStateId) -> BlockStateId {
        debug_assert!(x < CHUNK_AXIS && y < CHUNK_AXIS && z < CHUNK_AXIS);
        self.set_linear(voxel_index(x, y, z), state)
    }

    pub fn set_linear(&mut self, idx: usize, state: BlockStateId) -> BlockStateId {
        match &mut self.repr {
            StorageRepr::Single(cur) => {
                let prev = *cur;
                if prev == state {
                    return prev;
                }
                // Upgrade Single -> 2-bit Packed (up to 4 palette entries)
                let palette = vec![prev, state];
                let bits = 2u8;
                let per_word = 64 / (bits as usize); // 32 entries per u64
                let word_count = CHUNK_VOLUME.div_ceil(per_word);
                let mut words = vec![0u64; word_count];
                let word_idx = idx / per_word;
                let shift = (idx % per_word) * (bits as usize);
                words[word_idx] |= 1u64 << shift;
                self.repr = StorageRepr::Packed {
                    bits,
                    palette,
                    words,
                };
                prev
            }
            StorageRepr::Packed {
                bits,
                palette,
                words,
            } => {
                let cur_bits = *bits;
                let per_word = 64 / (cur_bits as usize);
                let word_idx = idx / per_word;
                let shift = (idx % per_word) * (cur_bits as usize);
                let mask = (1u64 << cur_bits) - 1;
                let old_pal_idx = ((words[word_idx] >> shift) & mask) as usize;
                let prev = palette[old_pal_idx];
                if prev == state {
                    return prev;
                }

                if let Some(existing_idx) = palette.iter().position(|&s| s == state) {
                    words[word_idx] =
                        (words[word_idx] & !(mask << shift)) | ((existing_idx as u64) << shift);
                    return prev;
                }

                let capacity = 1usize << cur_bits;
                if palette.len() < capacity {
                    let new_pal_idx = palette.len();
                    palette.push(state);
                    words[word_idx] =
                        (words[word_idx] & !(mask << shift)) | ((new_pal_idx as u64) << shift);
                    return prev;
                }

                // Grow bit width: 2 -> 4 -> 8 -> Direct16
                let next_bits = match cur_bits {
                    2 => Some(4u8),
                    4 => Some(8u8),
                    _ => None,
                };

                if let Some(nb) = next_bits {
                    let mut new_palette = palette.clone();
                    let new_pal_idx = new_palette.len();
                    new_palette.push(state);

                    let new_per_word = 64 / (nb as usize);
                    let mut new_words = vec![0u64; CHUNK_VOLUME.div_ceil(new_per_word)];

                    for i in 0..CHUNK_VOLUME {
                        let p_idx = if i == idx {
                            new_pal_idx
                        } else {
                            let w = i / per_word;
                            let s = (i % per_word) * (cur_bits as usize);
                            ((words[w] >> s) & mask) as usize
                        };
                        let nw = i / new_per_word;
                        let ns = (i % new_per_word) * (nb as usize);
                        new_words[nw] |= (p_idx as u64) << ns;
                    }

                    self.repr = StorageRepr::Packed {
                        bits: nb,
                        palette: new_palette,
                        words: new_words,
                    };
                } else {
                    let mut direct = Box::new([0u16; CHUNK_VOLUME]);
                    for i in 0..CHUNK_VOLUME {
                        if i == idx {
                            direct[i] = state.0;
                        } else {
                            let w = i / per_word;
                            let s = (i % per_word) * (cur_bits as usize);
                            let p_idx = ((words[w] >> s) & mask) as usize;
                            direct[i] = palette[p_idx].0;
                        }
                    }
                    self.repr = StorageRepr::Direct(direct);
                }
                prev
            }
            StorageRepr::Direct(arr) => {
                let prev = BlockStateId(arr[idx]);
                arr[idx] = state.0;
                prev
            }
        }
    }

    /// Construct optimal compressed storage from a raw `32x32x32` neural tensor (`[u16; 32768]`).
    pub fn from_dense_u16(raw: &[u16; CHUNK_VOLUME]) -> (Self, u32) {
        let first = raw[0];
        let mut all_same = true;
        let mut non_air = 0u32;
        for &v in raw.iter() {
            if v != 0 {
                non_air += 1;
            }
            if v != first {
                all_same = false;
            }
        }
        if all_same {
            return (Self::new_filled(BlockStateId(first)), non_air);
        }

        // Build compact palette up to 256 unique states
        let mut palette: Vec<BlockStateId> = Vec::with_capacity(16);
        let mut lut = [u16::MAX; 1024]; // fast lookup for common IDs < 1024
        let mut overflow_direct = false;

        for &v in raw.iter() {
            let found = if (v as usize) < lut.len() {
                let cached = lut[v as usize];
                if cached != u16::MAX {
                    Some(cached as usize)
                } else {
                    None
                }
            } else {
                palette.iter().position(|p| p.0 == v)
            };

            if found.is_none() {
                if palette.len() >= 256 {
                    overflow_direct = true;
                    break;
                }
                let idx = palette.len();
                palette.push(BlockStateId(v));
                if (v as usize) < lut.len() {
                    lut[v as usize] = idx as u16;
                }
            }
        }

        if overflow_direct {
            return (
                Self {
                    repr: StorageRepr::Direct(Box::new(*raw)),
                },
                non_air,
            );
        }

        let bits: u8 = if palette.len() <= 4 {
            2
        } else if palette.len() <= 16 {
            4
        } else {
            8
        };

        let per_word = 64 / (bits as usize);
        let mut words = vec![0u64; CHUNK_VOLUME.div_ceil(per_word)];

        for (i, &v) in raw.iter().enumerate() {
            let p_idx = if (v as usize) < lut.len() {
                lut[v as usize] as usize
            } else {
                palette.iter().position(|p| p.0 == v).unwrap()
            };
            let w = i / per_word;
            let shift = (i % per_word) * (bits as usize);
            words[w] |= (p_idx as u64) << shift;
        }

        (
            Self {
                repr: StorageRepr::Packed {
                    bits,
                    palette,
                    words,
                },
            },
            non_air,
        )
    }

    /// Export dense `32x32x32` `u16` voxel tensor for neural network inference/training.
    pub fn to_dense_u16(&self) -> Box<[u16; CHUNK_VOLUME]> {
        let mut out = Box::new([0u16; CHUNK_VOLUME]);
        match &self.repr {
            StorageRepr::Single(id) => {
                out.fill(id.0);
            }
            StorageRepr::Packed {
                bits,
                palette,
                words,
            } => {
                let per_word = 64 / (*bits as usize);
                let mask = (1u64 << *bits) - 1;
                for (i, slot) in out.iter_mut().enumerate() {
                    let w = i / per_word;
                    let shift = (i % per_word) * (*bits as usize);
                    let p_idx = ((words[w] >> shift) & mask) as usize;
                    *slot = palette[p_idx].0;
                }
            }
            StorageRepr::Direct(arr) => {
                out.copy_from_slice(arr.as_slice());
            }
        }
        out
    }

    /// Approximate heap bytes consumed by this `32^3` volume.
    pub fn heap_bytes(&self) -> usize {
        match &self.repr {
            StorageRepr::Single(_) => 0,
            StorageRepr::Packed { palette, words, .. } => {
                palette.capacity() * std::mem::size_of::<BlockStateId>()
                    + words.capacity() * std::mem::size_of::<u64>()
            }
            StorageRepr::Direct(_) => CHUNK_VOLUME * std::mem::size_of::<u16>(),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn uniform_chunk_uses_zero_heap_and_upgrades_cleanly() {
        let mut vol = PalettedVolume::default();
        assert_eq!(vol.heap_bytes(), 0);

        for id in 1..=30u16 {
            vol.set(id as usize % 32, (id as usize * 3) % 32, 5, BlockStateId(id));
        }
        for id in 1..=30u16 {
            assert_eq!(
                vol.get(id as usize % 32, (id as usize * 3) % 32, 5),
                BlockStateId(id)
            );
        }
        let dense = vol.to_dense_u16();
        let (repacked, non_air) = PalettedVolume::from_dense_u16(&dense);
        assert_eq!(non_air, 30);
        assert_eq!(*dense, *repacked.to_dense_u16());
    }
}
