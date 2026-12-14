//! Hybrid Morphing Mesher:
//! 1. `VanillaPlus` / `BlockMeshKind::Cube`: 6-Face Greedy Mesher with upright wall UVs & 4-corner AO.
//! 2. `CustomGamePbr` + `smooth_terrain`: Smooth 3D height-interpolated slopes for natural beaches/hills.
//! 3. `BlockMeshKind::CustomMesh` & `DynamicEntityDef.mesh_id`: Instantiates arbitrary AI-streamed
//!    3D triangle meshes (sculpted sports cars with wheels, 3D curved palm trees, streetlamps, props).

use crate::block::BlockStateId;
use crate::coords::{BlockPos, ChunkPos, Face};
use crate::world::World;
use bytemuck::{Pod, Zeroable};
use glam::Vec3;
use neurocraft_protocol::{
    BlockMeshKind, CHUNK_AXIS, CustomMeshUpload, DynamicEntityDef, RenderMode,
};

/// GPU-ready PBR + Texture-Array voxel/mesh vertex (`72 bytes`).
#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
pub struct VoxelVertex {
    pub position: [f32; 3],
    pub normal: [f32; 3],
    pub uv: [f32; 2],
    pub albedo: [f32; 4],
    /// `[roughness, metallic, emissive, ambient_occlusion]`
    pub pbr: [f32; 4],
    /// `[tex_layer_index, tex_scale]`
    pub tex_info: [f32; 2],
}

#[derive(Debug, Default, Clone)]
pub struct ChunkMeshData {
    pub vertices: Vec<VoxelVertex>,
    pub indices: Vec<u32>,
}

impl ChunkMeshData {
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.indices.is_empty()
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct MaskCell {
    block: BlockStateId,
    ao: [u8; 4],
}

pub fn build_chunk_greedy_mesh(world: &World, chunk_pos: ChunkPos) -> ChunkMeshData {
    let Some(chunk) = world.get_chunk(chunk_pos) else {
        return ChunkMeshData::default();
    };
    if chunk.is_empty() {
        return ChunkMeshData::default();
    }

    let origin = chunk_pos.origin_block();
    let custom_mode = world.graphics.mode == RenderMode::CustomGamePbr;
    let use_smooth_terrain = custom_mode && world.graphics.smooth_terrain;

    let mut mesh = ChunkMeshData {
        vertices: Vec::with_capacity(2048),
        indices: Vec::with_capacity(3072),
    };

    // Pass A: Instantiate custom 3D block meshes & smooth terrain top slopes when in CustomGamePbr mode
    if custom_mode {
        for ly in 0..CHUNK_AXIS {
            for lz in 0..CHUNK_AXIS {
                for lx in 0..CHUNK_AXIS {
                    let block = chunk.get(lx, ly, lz);
                    if block.is_air() {
                        continue;
                    }
                    let def = world.registry.get(block);
                    let wpos = BlockPos::new(
                        origin.x + lx as i64,
                        origin.y + ly as i64,
                        origin.z + lz as i64,
                    );

                    match def.mesh_kind {
                        BlockMeshKind::CustomMesh { mesh_id } => {
                            if let Some(cm) = world.custom_meshes.get(&mesh_id) {
                                append_custom_mesh_instance(
                                    &mut mesh,
                                    cm,
                                    Vec3::new(
                                        wpos.x as f32 + 0.5,
                                        wpos.y as f32,
                                        wpos.z as f32 + 0.5,
                                    ),
                                    0.0,
                                );
                            }
                        }
                        BlockMeshKind::TerrainSurface if use_smooth_terrain => {
                            let above = world.get_block(wpos.offset(0, 1, 0));
                            if !world.registry.is_opaque_cube(above) {
                                emit_smooth_terrain_cap(world, &mut mesh, wpos, block);
                            }
                        }
                        _ => {}
                    }
                }
            }
        }
    }

    // Pass B: 6-face Greedy Mesher for all standard cubic faces
    let mut mask = [None::<MaskCell>; CHUNK_AXIS * CHUNK_AXIS];

    for face in Face::ALL {
        let (d_axis, u_axis, v_axis, positive_side) = face_basis(face);
        let normal_i = face.normal_i64();
        let normal_f = face.normal_f32();

        for d in 0..CHUNK_AXIS {
            mask.fill(None);
            let mut any_visible = false;

            for v in 0..CHUNK_AXIS {
                for u in 0..CHUNK_AXIS {
                    let mut local = [0usize; 3];
                    local[d_axis] = d;
                    local[u_axis] = u;
                    local[v_axis] = v;

                    let block = chunk.get(local[0], local[1], local[2]);
                    if block.is_air() {
                        continue;
                    }
                    let def = world.registry.get(block);

                    // Skip cubes replaced by custom 3D prop meshes in CustomGamePbr mode
                    if custom_mode && matches!(def.mesh_kind, BlockMeshKind::CustomMesh { .. }) {
                        continue;
                    }

                    let world_pos = BlockPos::new(
                        origin.x + local[0] as i64,
                        origin.y + local[1] as i64,
                        origin.z + local[2] as i64,
                    );
                    let neighbor_pos = world_pos.offset(normal_i[0], normal_i[1], normal_i[2]);
                    let neighbor_block = world.get_block(neighbor_pos);

                    // If smooth terrain already emitted a continuous top slope for this surface block, skip its flat +Y & upper step sides
                    if use_smooth_terrain && matches!(def.mesh_kind, BlockMeshKind::TerrainSurface)
                    {
                        let above = world.get_block(world_pos.offset(0, 1, 0));
                        if !world.registry.is_opaque_cube(above)
                            && matches!(
                                face,
                                Face::PosY | Face::PosX | Face::NegX | Face::PosZ | Face::NegZ
                            )
                        {
                            continue;
                        }
                    }

                    let self_opaque = world.registry.is_opaque_cube(block);
                    let neighbor_opaque = world.registry.is_opaque_cube(neighbor_block);
                    let visible = if self_opaque {
                        !neighbor_opaque
                    } else {
                        neighbor_block != block && !neighbor_opaque
                    };

                    if !visible {
                        continue;
                    }

                    let ao = compute_face_ao(world, neighbor_pos, u_axis, v_axis);
                    mask[v * CHUNK_AXIS + u] = Some(MaskCell { block, ao });
                    any_visible = true;
                }
            }

            if !any_visible {
                continue;
            }

            for v in 0..CHUNK_AXIS {
                let mut u = 0;
                while u < CHUNK_AXIS {
                    let Some(cell) = mask[v * CHUNK_AXIS + u] else {
                        u += 1;
                        continue;
                    };

                    let mut w = 1;
                    while u + w < CHUNK_AXIS && mask[v * CHUNK_AXIS + (u + w)] == Some(cell) {
                        w += 1;
                    }

                    let mut h = 1;
                    'height: while v + h < CHUNK_AXIS {
                        for k in 0..w {
                            if mask[(v + h) * CHUNK_AXIS + (u + k)] != Some(cell) {
                                break 'height;
                            }
                        }
                        h += 1;
                    }

                    for dv in 0..h {
                        for du in 0..w {
                            mask[(v + dv) * CHUNK_AXIS + (u + du)] = None;
                        }
                    }

                    let def = world.registry.get(cell.block);
                    let tex_layer = match face {
                        Face::PosY => def.top_tex_layer,
                        Face::NegY => def.bottom_tex_layer,
                        _ => def.side_tex_layer,
                    } as f32;

                    let plane_coord = if positive_side {
                        (d + 1) as f32
                    } else {
                        d as f32
                    };

                    let mut base = [0.0f32; 3];
                    base[d_axis] = plane_coord;
                    base[u_axis] = u as f32;
                    base[v_axis] = v as f32;

                    let mut du_vec = [0.0f32; 3];
                    du_vec[u_axis] = w as f32;
                    let mut dv_vec = [0.0f32; 3];
                    dv_vec[v_axis] = h as f32;

                    let world_base = [
                        origin.x as f32 + base[0],
                        origin.y as f32 + base[1],
                        origin.z as f32 + base[2],
                    ];

                    let p00 = world_base;
                    let p10 = [
                        world_base[0] + du_vec[0],
                        world_base[1] + du_vec[1],
                        world_base[2] + du_vec[2],
                    ];
                    let p11 = [
                        p10[0] + dv_vec[0],
                        p10[1] + dv_vec[1],
                        p10[2] + dv_vec[2],
                    ];
                    let p01 = [
                        world_base[0] + dv_vec[0],
                        world_base[1] + dv_vec[1],
                        world_base[2] + dv_vec[2],
                    ];

                    let ao_vals = [
                        ao_to_float(cell.ao[0]),
                        ao_to_float(cell.ao[1]),
                        ao_to_float(cell.ao[2]),
                        ao_to_float(cell.ao[3]),
                    ];

                    // Ensure vertical side faces ALWAYS orient texture V=0 at the TOP (+Y) of each block!
                    let wf = w as f32;
                    let hf = h as f32;
                    let (uv00, uv10, uv11, uv01) = if u_axis == 1 {
                        // +X and -Z: u is Y (0=bottom, wf=top), v is horizontal (0..hf)
                        ([0.0, wf], [0.0, 0.0], [hf, 0.0], [hf, wf])
                    } else if v_axis == 1 {
                        // -X and +Z: u is horizontal (0..wf), v is Y (0=bottom, hf=top)
                        ([0.0, hf], [wf, hf], [wf, 0.0], [0.0, 0.0])
                    } else {
                        // +Y and -Y horizontal caps
                        ([0.0, 0.0], [wf, 0.0], [wf, hf], [0.0, hf])
                    };

                    let base_idx = mesh.vertices.len() as u32;
                    let t_info = [tex_layer, def.tex_scale];

                    mesh.vertices.extend_from_slice(&[
                        VoxelVertex {
                            position: p00,
                            normal: normal_f,
                            uv: uv00,
                            albedo: def.albedo,
                            pbr: [def.roughness, def.metallic, def.emissive, ao_vals[0]],
                            tex_info: t_info,
                        },
                        VoxelVertex {
                            position: p10,
                            normal: normal_f,
                            uv: uv10,
                            albedo: def.albedo,
                            pbr: [def.roughness, def.metallic, def.emissive, ao_vals[1]],
                            tex_info: t_info,
                        },
                        VoxelVertex {
                            position: p11,
                            normal: normal_f,
                            uv: uv11,
                            albedo: def.albedo,
                            pbr: [def.roughness, def.metallic, def.emissive, ao_vals[2]],
                            tex_info: t_info,
                        },
                        VoxelVertex {
                            position: p01,
                            normal: normal_f,
                            uv: uv01,
                            albedo: def.albedo,
                            pbr: [def.roughness, def.metallic, def.emissive, ao_vals[3]],
                            tex_info: t_info,
                        },
                    ]);

                    if cell.ao[0] + cell.ao[2] < cell.ao[1] + cell.ao[3] {
                        mesh.indices.extend_from_slice(&[
                            base_idx + 1,
                            base_idx + 2,
                            base_idx + 3,
                            base_idx + 1,
                            base_idx + 3,
                            base_idx,
                        ]);
                    } else {
                        mesh.indices.extend_from_slice(&[
                            base_idx,
                            base_idx + 1,
                            base_idx + 2,
                            base_idx,
                            base_idx + 2,
                            base_idx + 3,
                        ]);
                    }

                    u += w;
                }
            }
        }
    }

    mesh
}

/// Emits a smooth 3D terrain quad (plus downward skirts where needed) by averaging the 4 corner heights
/// across neighboring terrain columns — turning staircase voxels into smooth beaches, hills, and dunes.
fn emit_smooth_terrain_cap(
    world: &World,
    mesh: &mut ChunkMeshData,
    pos: BlockPos,
    block: BlockStateId,
) {
    let def = world.registry.get(block);
    let base_top = (pos.y + 1) as f32;

    let corner_h = |cx: i64, cz: i64| -> f32 {
        let mut sum = 0.0f32;
        let mut count = 0.0f32;
        for dz in -1..=0i64 {
            for dx in -1..=0i64 {
                if let Some(h) = find_nearby_surface_top(world, cx + dx, pos.y, cz + dz) {
                    if (h - base_top).abs() <= 2.2 {
                        sum += h;
                        count += 1.0;
                    }
                }
            }
        }
        if count > 0.0 { sum / count } else { base_top }
    };

    let h00 = corner_h(pos.x, pos.z);
    let h10 = corner_h(pos.x + 1, pos.z);
    let h11 = corner_h(pos.x + 1, pos.z + 1);
    let h01 = corner_h(pos.x, pos.z + 1);

    let fx = pos.x as f32;
    let fz = pos.z as f32;

    let v00 = Vec3::new(fx, h00, fz);
    let v01 = Vec3::new(fx, h01, fz + 1.0);
    let v11 = Vec3::new(fx + 1.0, h11, fz + 1.0);
    let v10 = Vec3::new(fx + 1.0, h10, fz);

    // CCW winding looking down +Y (`(v01 - v00) x (v10 - v00)` points +Y)
    let n1 = (v01 - v00).cross(v11 - v00).normalize_or_zero();
    let n2 = (v11 - v00).cross(v10 - v00).normalize_or_zero();
    let avg_n = ((n1 + n2) * 0.5).normalize_or_zero();
    let normal = if avg_n.y > 0.01 {
        avg_n.to_array()
    } else {
        [0.0, 1.0, 0.0]
    };

    let t_info = [def.top_tex_layer as f32, def.tex_scale];
    let pbr = [def.roughness, def.metallic, def.emissive, 0.96];
    let base_idx = mesh.vertices.len() as u32;

    mesh.vertices.extend_from_slice(&[
        VoxelVertex {
            position: v00.to_array(),
            normal,
            uv: [0.0, 0.0],
            albedo: def.albedo,
            pbr,
            tex_info: t_info,
        },
        VoxelVertex {
            position: v01.to_array(),
            normal,
            uv: [1.0, 0.0],
            albedo: def.albedo,
            pbr,
            tex_info: t_info,
        },
        VoxelVertex {
            position: v11.to_array(),
            normal,
            uv: [1.0, 1.0],
            albedo: def.albedo,
            pbr,
            tex_info: t_info,
        },
        VoxelVertex {
            position: v10.to_array(),
            normal,
            uv: [0.0, 1.0],
            albedo: def.albedo,
            pbr,
            tex_info: t_info,
        },
    ]);
    mesh.indices.extend_from_slice(&[
        base_idx,
        base_idx + 1,
        base_idx + 2,
        base_idx,
        base_idx + 2,
        base_idx + 3,
    ]);
}

fn find_nearby_surface_top(world: &World, wx: i64, ref_y: i64, wz: i64) -> Option<f32> {
    for dy in (-2..=2i64).rev() {
        let p = BlockPos::new(wx, ref_y + dy, wz);
        let b = world.get_block(p);
        if !b.is_air() && world.registry.is_solid(b) {
            let above = world.get_block(p.offset(0, 1, 0));
            if !world.registry.is_opaque_cube(above) {
                return Some((ref_y + dy + 1) as f32);
            }
        }
    }
    None
}

pub fn append_custom_mesh_instance(
    dst: &mut ChunkMeshData,
    custom: &CustomMeshUpload,
    origin: Vec3,
    yaw: f32,
) {
    if custom.indices.is_empty() || custom.vertices.is_empty() {
        return;
    }
    let (s, c) = yaw.sin_cos();
    let base = dst.vertices.len() as u32;

    for v in &custom.vertices {
        let rx = v.pos[0] * c - v.pos[2] * s;
        let rz = v.pos[0] * s + v.pos[2] * c;
        let nx = v.normal[0] * c - v.normal[2] * s;
        let nz = v.normal[0] * s + v.normal[2] * c;

        dst.vertices.push(VoxelVertex {
            position: [origin.x + rx, origin.y + v.pos[1], origin.z + rz],
            normal: [nx, v.normal[1], nz],
            uv: v.uv,
            albedo: v.color,
            pbr: [v.pbr[0], v.pbr[1], v.pbr[2], 0.95],
            tex_info: [v.tex_layer as f32, 1.0],
        });
    }
    for &idx in &custom.indices {
        dst.indices.push(base + idx);
    }
}

/// Builds dynamic entity meshes — using sculpted custom 3D meshes (`mesh_id`) when available in
/// `CustomGamePbr` mode, or falling back to blocky Minecraft-style entity boxes in `VanillaPlus` mode.
pub fn build_dynamic_entities_mesh<'a>(
    world: &World,
    entities: impl Iterator<Item = &'a DynamicEntityDef>,
) -> ChunkMeshData {
    let mut mesh = ChunkMeshData::default();
    let allow_custom = world.graphics.mode == RenderMode::CustomGamePbr;

    for ent in entities {
        let pos = Vec3::new(
            ent.position[0] as f32,
            ent.position[1] as f32,
            ent.position[2] as f32,
        );

        if allow_custom {
            if let Some(mid) = ent.mesh_id {
                if let Some(cm) = world.custom_meshes.get(&mid) {
                    append_custom_mesh_instance(&mut mesh, cm, pos, ent.yaw);
                    continue;
                }
            }
        }

        append_oriented_box(
            &mut mesh,
            pos,
            Vec3::from_array(ent.half_extents),
            ent.yaw,
            [ent.color[0], ent.color[1], ent.color[2], 1.0],
            match ent.kind {
                neurocraft_protocol::EntityKind::Vehicle => [0.14, 0.85, 0.15, 1.0],
                neurocraft_protocol::EntityKind::Npc => [0.65, 0.05, 0.05, 1.0],
                neurocraft_protocol::EntityKind::PhysicsProp => [0.45, 0.25, 0.0, 1.0],
            },
        );
    }
    mesh
}

fn append_oriented_box(
    mesh: &mut ChunkMeshData,
    center: Vec3,
    half: Vec3,
    yaw: f32,
    albedo: [f32; 4],
    pbr: [f32; 4],
) {
    let (s, c) = yaw.sin_cos();
    let rot = |v: Vec3| -> [f32; 3] {
        let rx = v.x * c - v.z * s;
        let rz = v.x * s + v.z * c;
        [center.x + rx, center.y + v.y, center.z + rz]
    };
    let rot_n = |n: Vec3| -> [f32; 3] { [n.x * c - n.z * s, n.y, n.x * s + n.z * c] };

    let faces: [([Vec3; 4], Vec3); 6] = [
        (
            [
                Vec3::new(half.x, -half.y, -half.z),
                Vec3::new(half.x, half.y, -half.z),
                Vec3::new(half.x, half.y, half.z),
                Vec3::new(half.x, -half.y, half.z),
            ],
            Vec3::X,
        ),
        (
            [
                Vec3::new(-half.x, -half.y, -half.z),
                Vec3::new(-half.x, -half.y, half.z),
                Vec3::new(-half.x, half.y, half.z),
                Vec3::new(-half.x, half.y, -half.z),
            ],
            Vec3::NEG_X,
        ),
        (
            [
                Vec3::new(-half.x, half.y, -half.z),
                Vec3::new(-half.x, half.y, half.z),
                Vec3::new(half.x, half.y, half.z),
                Vec3::new(half.x, half.y, -half.z),
            ],
            Vec3::Y,
        ),
        (
            [
                Vec3::new(-half.x, -half.y, -half.z),
                Vec3::new(half.x, -half.y, -half.z),
                Vec3::new(half.x, -half.y, half.z),
                Vec3::new(-half.x, -half.y, half.z),
            ],
            Vec3::NEG_Y,
        ),
        (
            [
                Vec3::new(-half.x, -half.y, half.z),
                Vec3::new(half.x, -half.y, half.z),
                Vec3::new(half.x, half.y, half.z),
                Vec3::new(-half.x, half.y, half.z),
            ],
            Vec3::Z,
        ),
        (
            [
                Vec3::new(-half.x, -half.y, -half.z),
                Vec3::new(-half.x, half.y, -half.z),
                Vec3::new(half.x, half.y, -half.z),
                Vec3::new(half.x, -half.y, -half.z),
            ],
            Vec3::NEG_Z,
        ),
    ];

    for (corners, n) in faces {
        let base = mesh.vertices.len() as u32;
        let rn = rot_n(n);
        for (i, corner) in corners.iter().enumerate() {
            let uv = match i {
                0 => [0.0, 0.0],
                1 => [1.0, 0.0],
                2 => [1.0, 1.0],
                _ => [0.0, 1.0],
            };
            mesh.vertices.push(VoxelVertex {
                position: rot(*corner),
                normal: rn,
                uv,
                albedo,
                pbr,
                tex_info: [0.0, 1.0],
            });
        }
        mesh.indices
            .extend_from_slice(&[base, base + 1, base + 2, base, base + 2, base + 3]);
    }
}

#[inline]
const fn face_basis(face: Face) -> (usize, usize, usize, bool) {
    match face {
        Face::PosX => (0, 1, 2, true),
        Face::NegX => (0, 2, 1, false),
        Face::PosY => (1, 2, 0, true),
        Face::NegY => (1, 0, 2, false),
        Face::PosZ => (2, 0, 1, true),
        Face::NegZ => (2, 1, 0, false),
    }
}

fn compute_face_ao(world: &World, air_pos: BlockPos, u_axis: usize, v_axis: usize) -> [u8; 4] {
    let sample_opaque = |du: i64, dv: i64| -> bool {
        let mut d = [0i64; 3];
        d[u_axis] = du;
        d[v_axis] = dv;
        let b = world.get_block(air_pos.offset(d[0], d[1], d[2]));
        world.registry.is_opaque_cube(b)
    };

    let n_um = sample_opaque(-1, 0);
    let n_up = sample_opaque(1, 0);
    let n_vm = sample_opaque(0, -1);
    let n_vp = sample_opaque(0, 1);

    let c_mm = sample_opaque(-1, -1);
    let c_pm = sample_opaque(1, -1);
    let c_pp = sample_opaque(1, 1);
    let c_mp = sample_opaque(-1, 1);

    [
        vertex_ao(n_um, n_vm, c_mm),
        vertex_ao(n_up, n_vm, c_pm),
        vertex_ao(n_up, n_vp, c_pp),
        vertex_ao(n_um, n_vp, c_mp),
    ]
}

#[inline]
const fn vertex_ao(side1: bool, side2: bool, corner: bool) -> u8 {
    if side1 && side2 {
        0
    } else {
        3 - (side1 as u8 + side2 as u8 + corner as u8)
    }
}

#[inline]
const fn ao_to_float(level: u8) -> f32 {
    match level {
        0 => 0.35,
        1 => 0.58,
        2 => 0.80,
        _ => 1.00,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn greedy_mesher_merges_32x32_flat_slab_into_6_quads() {
        let mut world = World::new();
        for z in 0..32 {
            for x in 0..32 {
                world.set_block(BlockPos::new(x, 0, z), BlockStateId(6));
            }
        }
        let mesh = build_chunk_greedy_mesh(&world, ChunkPos::new(0, 0, 0));
        assert_eq!(mesh.vertices.len(), 24);
        assert_eq!(mesh.indices.len(), 36);
    }
}
