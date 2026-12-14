//! Wire protocol between Launcher, Rust Voxel Engine, and Python Neural Core.
//!
//! Supports full runtime morphing of the game's visual & geometric identity:
//! - `VanillaPlus` mode (crisp 16x16 pixel-art Minecraft-style blocks & classic shading)
//! - `CustomGamePbr` mode (AI-streamed high-res PBR textures, smooth terrain slopes, custom 3D meshes,
//!   and progressive real-time world detailing / painting during gameplay).

use serde::{Deserialize, Serialize};
use std::io::{self, Read, Write};

pub const CHUNK_AXIS: usize = 32;
pub const CHUNK_VOLUME: usize = CHUNK_AXIS * CHUNK_AXIS * CHUNK_AXIS;
pub const MAX_FRAME_BYTES: usize = 64 * 1024 * 1024;

/// Canonical resolution of every layer in the GPU `Texture2dArray` (`64x64` RGBA8 = 16,384 bytes).
/// (16x16 Vanilla+ pixel-art textures are upscaled 4x nearest-neighbor into `64x64` layers.)
pub const TEX_LAYER_SIZE: usize = 64;
pub const TEX_ARRAY_LAYERS: usize = 128;
pub const TEX_LAYER_BYTES: usize = TEX_LAYER_SIZE * TEX_LAYER_SIZE * 4;

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq, Default)]
#[serde(rename_all = "snake_case")]
pub enum RenderMode {
    /// Upgraded Vanilla Minecraft: crisp 16x16 pixel-art texels, cubic blocks, classic face shading + AO.
    #[default]
    VanillaPlus,
    /// Full AI-morphed game mode: smooth PBR textures, normal bump, smooth terrain slopes, custom 3D meshes.
    CustomGamePbr,
}

/// Global rendering & meshing style profile (hot-swappable at any moment during gameplay).
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct GraphicsProfile {
    pub mode: RenderMode,
    /// Snap texture UVs to crisp 16x16 pixel-art grid.
    pub pixel_snap: bool,
    /// Convert exposed terrain surfaces (sand, grass, dirt, regolith) into continuous smooth slopes.
    pub smooth_terrain: bool,
    /// Procedural normal-map bump strength derived from texture detail (`0.0` in Vanilla+, `0.5..1.5` in PBR).
    pub bump_strength: f32,
    /// Specular & Fresnel sky reflection intensity multiplier.
    pub specular_strength: f32,
}

impl GraphicsProfile {
    pub fn vanilla_plus() -> Self {
        Self {
            mode: RenderMode::VanillaPlus,
            pixel_snap: true,
            smooth_terrain: false,
            bump_strength: 0.0,
            specular_strength: 0.18,
        }
    }

    pub fn custom_game_pbr() -> Self {
        Self {
            mode: RenderMode::CustomGamePbr,
            pixel_snap: false,
            smooth_terrain: true,
            bump_strength: 0.85,
            specular_strength: 1.0,
        }
    }
}

impl Default for GraphicsProfile {
    fn default() -> Self {
        Self::vanilla_plus()
    }
}

/// Geometric archetype of a block in the world.
#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq, Default)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum BlockMeshKind {
    /// Standard 1x1x1 voxel cube (greedy-merged across coplanar neighbors).
    #[default]
    Cube,
    /// Terrain block that smoothly blends corner heights into continuous slopes when `smooth_terrain` is active.
    TerrainSurface,
    /// Instantiates a custom 3D triangle mesh from the runtime `MeshRegistry` (palms, streetlamps, props).
    CustomMesh { mesh_id: u16 },
}

/// Runtime-registrable PBR + Textured + Custom-Mesh block definition.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct PbrBlockDef {
    pub id: u16,
    pub key: String,
    pub display_name: String,
    pub albedo: [f32; 4],
    pub roughness: f32,
    pub metallic: f32,
    pub emissive: f32,
    pub solid: bool,
    pub opaque: bool,
    pub hardness: f32,
    #[serde(default)]
    pub top_tex_layer: u16,
    #[serde(default)]
    pub side_tex_layer: u16,
    #[serde(default)]
    pub bottom_tex_layer: u16,
    #[serde(default = "default_tex_scale")]
    pub tex_scale: f32,
    #[serde(default)]
    pub mesh_kind: BlockMeshKind,
}

fn default_tex_scale() -> f32 {
    1.0
}

/// Live GPU texture upload (`64x64` RGBA8 encoded in standard Base64).
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct TextureLayerUpload {
    pub layer_id: u16,
    pub name: String,
    /// Base64-encoded `64 * 64 * 4 = 16,384` RGBA8 bytes (or `16 * 16 * 4 = 1,024` bytes auto-upscaled 4x).
    pub rgba_b64: String,
}

/// Single vertex of an AI-synthesized custom 3D mesh (local space around origin `[0, 0, 0]`).
#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq)]
pub struct CustomMeshVertex {
    pub pos: [f32; 3],
    pub normal: [f32; 3],
    pub uv: [f32; 2],
    pub color: [f32; 4],
    /// `[roughness, metallic, emissive]`
    pub pbr: [f32; 3],
    pub tex_layer: u16,
}

/// Arbitrary 3D triangle mesh streamed by the AI to replace blocky cubes or entity boxes.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct CustomMeshUpload {
    pub mesh_id: u16,
    pub name: String,
    pub vertices: Vec<CustomMeshVertex>,
    pub indices: Vec<u32>,
}

/// Global world lighting, atmosphere, and physics parameters controlled by the AI Director.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct EnvironmentState {
    pub sky_zenith: [f32; 3],
    pub sky_horizon: [f32; 3],
    pub fog_color: [f32; 3],
    pub fog_density: f32,
    pub sun_dir: [f32; 3],
    pub sun_color: [f32; 3],
    pub gravity: f32,
    pub time_of_day: f32,
}

impl Default for EnvironmentState {
    fn default() -> Self {
        Self {
            sky_zenith: [0.20, 0.48, 0.92],
            sky_horizon: [0.68, 0.84, 0.98],
            fog_color: [0.70, 0.85, 0.98],
            fog_density: 0.0032,
            sun_dir: [0.48, 0.78, 0.40],
            sun_color: [1.0, 0.97, 0.90],
            gravity: 26.0,
            time_of_day: 0.28,
        }
    }
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum EntityKind {
    Npc,
    Vehicle,
    PhysicsProp,
}

/// Non-grid dynamic 3D entity (vehicles, NPCs, physics objects) with optional custom 3D mesh binding.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct DynamicEntityDef {
    pub entity_id: u64,
    pub kind: EntityKind,
    pub name: String,
    pub position: [f64; 3],
    pub velocity: [f32; 3],
    pub yaw: f32,
    pub half_extents: [f32; 3],
    pub color: [f32; 3],
    pub behavior_tag: String,
    #[serde(default)]
    pub mesh_id: Option<u16>,
}

/// World blueprint synthesized from the user's creation prompt.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct WorldManifest {
    pub world_name: String,
    pub prompt: String,
    pub theme_summary: String,
    pub seed: u64,
    #[serde(default)]
    pub graphics: GraphicsProfile,
    pub environment: EnvironmentState,
    pub custom_blocks: Vec<PbrBlockDef>,
    #[serde(default)]
    pub custom_textures: Vec<TextureLayerUpload>,
    #[serde(default)]
    pub custom_meshes: Vec<CustomMeshUpload>,
    pub spawn_pos: [f64; 3],
    pub story_hook: String,
}

/// Discrete player actions observed by the neural World Director.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum PlayerEvent {
    BlockBroken {
        pos: [i64; 3],
        old_block_id: u16,
    },
    BlockPlaced {
        pos: [i64; 3],
        new_block_id: u16,
    },
    ChatPrompt {
        message: String,
    },
    EnteredChunk {
        chunk_pos: [i32; 3],
    },
    EntityInteracted {
        entity_id: u64,
        action: String,
    },
}

/// Messages sent from Launcher or Rust Engine -> Python Neural Server.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(tag = "msg", rename_all = "snake_case")]
pub enum ClientToAiMsg {
    InitWorld {
        world_name: String,
        prompt: String,
        seed: u64,
    },
    RequestChunks {
        chunks: Vec<[i32; 3]>,
    },
    PlayerTick {
        tick: u64,
        position: [f64; 3],
        velocity: [f32; 3],
        look_dir: [f32; 3],
        events: Vec<PlayerEvent>,
    },
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct VoxelEdit {
    pub pos: [i64; 3],
    pub block_id: u16,
}

/// Messages streamed from Python Neural Server -> Launcher or Rust Engine (both at boot & live mid-game).
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(tag = "msg", rename_all = "snake_case")]
pub enum AiToClientMsg {
    WorldInitialized {
        manifest: WorldManifest,
    },
    SetGraphicsProfile {
        profile: GraphicsProfile,
        remesh_world: bool,
    },
    RegisterBlocks {
        blocks: Vec<PbrBlockDef>,
        #[serde(default)]
        remesh_world: bool,
    },
    UploadTextures {
        textures: Vec<TextureLayerUpload>,
    },
    UploadCustomMeshes {
        meshes: Vec<CustomMeshUpload>,
        #[serde(default)]
        remesh_world: bool,
    },
    ChunkData {
        chunk_pos: [i32; 3],
        rle_voxels: Vec<u16>,
    },
    VoxelPatch {
        reason: String,
        edits: Vec<VoxelEdit>,
    },
    UpdateEnvironment {
        environment: EnvironmentState,
        narrative: Option<String>,
    },
    SpawnOrUpdateEntities {
        entities: Vec<DynamicEntityDef>,
    },
    DirectorMessage {
        speaker: String,
        text: String,
    },
}

/// Canonical voxel linear index inside a `32x32x32` cubic chunk: `(y * 32 + z) * 32 + x`.
#[inline]
pub const fn voxel_index(x: usize, y: usize, z: usize) -> usize {
    (y * CHUNK_AXIS + z) * CHUNK_AXIS + x
}

/// Compress `32,768` voxel IDs into `[block_id, count, ...]` RLE pairs.
pub fn encode_chunk_rle(voxels: &[u16; CHUNK_VOLUME]) -> Vec<u16> {
    let mut out = Vec::with_capacity(256);
    let mut current = voxels[0];
    let mut run: u16 = 1;

    for &b in &voxels[1..] {
        if b == current && run < u16::MAX {
            run += 1;
        } else {
            out.push(current);
            out.push(run);
            current = b;
            run = 1;
        }
    }
    out.push(current);
    out.push(run);
    out
}

/// Decompress `[block_id, count, ...]` RLE pairs back into `32,768` voxel IDs.
pub fn decode_chunk_rle(rle: &[u16]) -> Result<Box<[u16; CHUNK_VOLUME]>, String> {
    if rle.len() % 2 != 0 {
        return Err(format!("RLE array length must be even, got {}", rle.len()));
    }
    let mut out = vec![0u16; CHUNK_VOLUME].into_boxed_slice();
    let mut cursor = 0usize;

    for pair in rle.chunks_exact(2) {
        let block_id = pair[0];
        let count = pair[1] as usize;
        if cursor + count > CHUNK_VOLUME {
            return Err(format!(
                "RLE overflow: cursor {} + count {} > {}",
                cursor, count, CHUNK_VOLUME
            ));
        }
        out[cursor..cursor + count].fill(block_id);
        cursor += count;
    }

    if cursor != CHUNK_VOLUME {
        return Err(format!(
            "RLE underflow: decoded {} voxels, expected {}",
            cursor, CHUNK_VOLUME
        ));
    }

    out.try_into()
        .map_err(|_| "Failed to convert boxed slice into chunk array".to_string())
}

// ---------------- Zero-Dependency Base64 Codec for Live Texture Streaming ----------------

const B64_CHARS: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";

pub fn base64_encode(data: &[u8]) -> String {
    let mut out = String::with_capacity(data.len().div_ceil(3) * 4);
    for chunk in data.chunks(3) {
        let b0 = chunk[0] as u32;
        let b1 = if chunk.len() > 1 { chunk[1] as u32 } else { 0 };
        let b2 = if chunk.len() > 2 { chunk[2] as u32 } else { 0 };
        let triple = (b0 << 16) | (b1 << 8) | b2;

        out.push(B64_CHARS[((triple >> 18) & 0x3F) as usize] as char);
        out.push(B64_CHARS[((triple >> 12) & 0x3F) as usize] as char);
        if chunk.len() > 1 {
            out.push(B64_CHARS[((triple >> 6) & 0x3F) as usize] as char);
        } else {
            out.push('=');
        }
        if chunk.len() > 2 {
            out.push(B64_CHARS[(triple & 0x3F) as usize] as char);
        } else {
            out.push('=');
        }
    }
    out
}

pub fn base64_decode(input: &str) -> Result<Vec<u8>, String> {
    let clean: Vec<u8> = input
        .bytes()
        .filter(|b| !b.is_ascii_whitespace())
        .collect();
    if clean.len() % 4 != 0 {
        return Err(format!("Invalid base64 length {}", clean.len()));
    }
    let mut lut = [255u8; 256];
    for (i, &c) in B64_CHARS.iter().enumerate() {
        lut[c as usize] = i as u8;
    }

    let mut out = Vec::with_capacity((clean.len() / 4) * 3);
    for quad in clean.chunks_exact(4) {
        let v0 = lut[quad[0] as usize];
        let v1 = lut[quad[1] as usize];
        let v2 = if quad[2] == b'=' { 0 } else { lut[quad[2] as usize] };
        let v3 = if quad[3] == b'=' { 0 } else { lut[quad[3] as usize] };
        if v0 == 255 || v1 == 255 || v2 == 255 || v3 == 255 {
            return Err("Invalid base64 character".into());
        }
        let triple = ((v0 as u32) << 18) | ((v1 as u32) << 12) | ((v2 as u32) << 6) | (v3 as u32);
        out.push(((triple >> 16) & 0xFF) as u8);
        if quad[2] != b'=' {
            out.push(((triple >> 8) & 0xFF) as u8);
        }
        if quad[3] != b'=' {
            out.push((triple & 0xFF) as u8);
        }
    }
    Ok(out)
}

/// Write a length-prefixed JSON protocol frame.
pub fn write_frame<W: Write, T: Serialize>(writer: &mut W, msg: &T) -> io::Result<()> {
    let bytes =
        serde_json::to_vec(msg).map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))?;
    if bytes.len() > MAX_FRAME_BYTES {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            "Frame exceeds MAX_FRAME_BYTES",
        ));
    }
    let len = (bytes.len() as u32).to_be_bytes();
    writer.write_all(&len)?;
    writer.write_all(&bytes)?;
    writer.flush()
}

/// Read a length-prefixed JSON protocol frame.
pub fn read_frame<R: Read, T: for<'de> Deserialize<'de>>(reader: &mut R) -> io::Result<T> {
    let mut len_buf = [0u8; 4];
    reader.read_exact(&mut len_buf)?;
    let len = u32::from_be_bytes(len_buf) as usize;
    if len > MAX_FRAME_BYTES {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            format!("Frame size {} exceeds limit {}", len, MAX_FRAME_BYTES),
        ));
    }
    let mut payload = vec![0u8; len];
    reader.read_exact(&mut payload)?;
    serde_json::from_slice(&payload).map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rle_roundtrip_preserves_chunk() {
        let mut raw = Box::new([0u16; CHUNK_VOLUME]);
        for y in 0..8 {
            for z in 0..CHUNK_AXIS {
                for x in 0..CHUNK_AXIS {
                    raw[voxel_index(x, y, z)] = if (x + z) % 7 == 0 { 4 } else { 2 };
                }
            }
        }
        let encoded = encode_chunk_rle(&raw);
        assert!(encoded.len() < CHUNK_VOLUME);
        let decoded = decode_chunk_rle(&encoded).expect("valid RLE");
        assert_eq!(*raw, *decoded);
    }

    #[test]
    fn base64_codec_roundtrip() {
        let sample: Vec<u8> = (0..=255).collect();
        let b64 = base64_encode(&sample);
        let back = base64_decode(&b64).expect("valid b64");
        assert_eq!(sample, back);
    }
}
