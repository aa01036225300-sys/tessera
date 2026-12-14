//! Dynamic PBR + Textured + Custom-Mesh Block Registry.

use neurocraft_protocol::{BlockMeshKind, PbrBlockDef};
use std::collections::HashMap;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub struct BlockStateId(pub u16);

impl BlockStateId {
    pub const AIR: Self = Self(0);

    #[inline]
    pub const fn is_air(self) -> bool {
        self.0 == 0
    }
}

pub struct BlockRegistry {
    by_id: Vec<Option<PbrBlockDef>>,
    by_key: HashMap<String, BlockStateId>,
}

impl Default for BlockRegistry {
    fn default() -> Self {
        Self::with_builtin_defaults()
    }
}

impl BlockRegistry {
    pub fn with_builtin_defaults() -> Self {
        let mut reg = Self {
            by_id: Vec::with_capacity(64),
            by_key: HashMap::new(),
        };

        let white = [1.0, 1.0, 1.0, 1.0];

        let builtins = [
            PbrBlockDef {
                id: 0,
                key: "core:air".into(),
                display_name: "Air".into(),
                albedo: [0.0, 0.0, 0.0, 0.0],
                roughness: 1.0,
                metallic: 0.0,
                emissive: 0.0,
                solid: false,
                opaque: false,
                hardness: 0.0,
                top_tex_layer: 0,
                side_tex_layer: 0,
                bottom_tex_layer: 0,
                tex_scale: 1.0,
                mesh_kind: BlockMeshKind::Cube,
            },
            PbrBlockDef {
                id: 1,
                key: "core:stone".into(),
                display_name: "Cobblestone / Stone".into(),
                albedo: white,
                roughness: 0.88,
                metallic: 0.02,
                emissive: 0.0,
                solid: true,
                opaque: true,
                hardness: 1.5,
                top_tex_layer: 1,
                side_tex_layer: 1,
                bottom_tex_layer: 1,
                tex_scale: 1.0,
                mesh_kind: BlockMeshKind::Cube,
            },
            PbrBlockDef {
                id: 2,
                key: "core:dirt".into(),
                display_name: "Dirt".into(),
                albedo: white,
                roughness: 0.95,
                metallic: 0.0,
                emissive: 0.0,
                solid: true,
                opaque: true,
                hardness: 0.6,
                top_tex_layer: 2,
                side_tex_layer: 2,
                bottom_tex_layer: 2,
                tex_scale: 1.0,
                mesh_kind: BlockMeshKind::TerrainSurface,
            },
            PbrBlockDef {
                id: 3,
                key: "core:grass".into(),
                display_name: "Grass Block".into(),
                albedo: white,
                roughness: 0.85,
                metallic: 0.0,
                emissive: 0.0,
                solid: true,
                opaque: true,
                hardness: 0.6,
                top_tex_layer: 3,
                side_tex_layer: 4,
                bottom_tex_layer: 2,
                tex_scale: 1.0,
                mesh_kind: BlockMeshKind::TerrainSurface,
            },
            PbrBlockDef {
                id: 4,
                key: "core:sand".into(),
                display_name: "Sand".into(),
                albedo: white,
                roughness: 0.82,
                metallic: 0.0,
                emissive: 0.0,
                solid: true,
                opaque: true,
                hardness: 0.5,
                top_tex_layer: 5,
                side_tex_layer: 5,
                bottom_tex_layer: 5,
                tex_scale: 1.0,
                mesh_kind: BlockMeshKind::TerrainSurface,
            },
            PbrBlockDef {
                id: 5,
                key: "core:water".into(),
                display_name: "Water".into(),
                albedo: white,
                roughness: 0.06,
                metallic: 0.05,
                emissive: 0.0,
                solid: false,
                opaque: false,
                hardness: -1.0,
                top_tex_layer: 6,
                side_tex_layer: 6,
                bottom_tex_layer: 6,
                tex_scale: 1.0,
                mesh_kind: BlockMeshKind::Cube,
            },
            PbrBlockDef {
                id: 6,
                key: "core:asphalt".into(),
                display_name: "Wet Asphalt".into(),
                albedo: white,
                roughness: 0.28,
                metallic: 0.05,
                emissive: 0.0,
                solid: true,
                opaque: true,
                hardness: 2.0,
                top_tex_layer: 7,
                side_tex_layer: 7,
                bottom_tex_layer: 7,
                tex_scale: 1.0,
                mesh_kind: BlockMeshKind::Cube,
            },
            PbrBlockDef {
                id: 7,
                key: "core:road_line".into(),
                display_name: "Road Marking / Gold".into(),
                albedo: white,
                roughness: 0.35,
                metallic: 0.1,
                emissive: 0.25,
                solid: true,
                opaque: true,
                hardness: 2.0,
                top_tex_layer: 8,
                side_tex_layer: 8,
                bottom_tex_layer: 8,
                tex_scale: 1.0,
                mesh_kind: BlockMeshKind::Cube,
            },
            PbrBlockDef {
                id: 8,
                key: "core:concrete".into(),
                display_name: "Smooth Stone / Concrete".into(),
                albedo: white,
                roughness: 0.72,
                metallic: 0.0,
                emissive: 0.0,
                solid: true,
                opaque: true,
                hardness: 2.2,
                top_tex_layer: 9,
                side_tex_layer: 9,
                bottom_tex_layer: 9,
                tex_scale: 1.0,
                mesh_kind: BlockMeshKind::Cube,
            },
            PbrBlockDef {
                id: 9,
                key: "core:glass_tower".into(),
                display_name: "Glass".into(),
                albedo: white,
                roughness: 0.06,
                metallic: 0.35,
                emissive: 0.04,
                solid: true,
                opaque: true,
                hardness: 0.8,
                top_tex_layer: 10,
                side_tex_layer: 10,
                bottom_tex_layer: 10,
                tex_scale: 1.0,
                mesh_kind: BlockMeshKind::Cube,
            },
            PbrBlockDef {
                id: 10,
                key: "core:neon_magenta".into(),
                display_name: "Magenta Neon / Lantern".into(),
                albedo: white,
                roughness: 0.15,
                metallic: 0.0,
                emissive: 2.4,
                solid: true,
                opaque: true,
                hardness: 0.5,
                top_tex_layer: 11,
                side_tex_layer: 11,
                bottom_tex_layer: 11,
                tex_scale: 1.0,
                mesh_kind: BlockMeshKind::Cube,
            },
            PbrBlockDef {
                id: 11,
                key: "core:neon_cyan".into(),
                display_name: "Cyan Neon / Lantern".into(),
                albedo: white,
                roughness: 0.15,
                metallic: 0.0,
                emissive: 2.4,
                solid: true,
                opaque: true,
                hardness: 0.5,
                top_tex_layer: 12,
                side_tex_layer: 12,
                bottom_tex_layer: 12,
                tex_scale: 1.0,
                mesh_kind: BlockMeshKind::Cube,
            },
            PbrBlockDef {
                id: 12,
                key: "core:chrome".into(),
                display_name: "Iron / Brushed Chrome".into(),
                albedo: white,
                roughness: 0.14,
                metallic: 0.92,
                emissive: 0.0,
                solid: true,
                opaque: true,
                hardness: 4.0,
                top_tex_layer: 13,
                side_tex_layer: 13,
                bottom_tex_layer: 13,
                tex_scale: 1.0,
                mesh_kind: BlockMeshKind::Cube,
            },
            PbrBlockDef {
                id: 13,
                key: "core:wood_log".into(),
                display_name: "Wood Log".into(),
                albedo: white,
                roughness: 0.88,
                metallic: 0.0,
                emissive: 0.0,
                solid: true,
                opaque: true,
                hardness: 1.2,
                top_tex_layer: 15,
                side_tex_layer: 14,
                bottom_tex_layer: 15,
                tex_scale: 1.0,
                mesh_kind: BlockMeshKind::Cube,
            },
            PbrBlockDef {
                id: 14,
                key: "core:leaves".into(),
                display_name: "Leaves".into(),
                albedo: white,
                roughness: 0.78,
                metallic: 0.0,
                emissive: 0.0,
                solid: true,
                opaque: true,
                hardness: 0.3,
                top_tex_layer: 16,
                side_tex_layer: 16,
                bottom_tex_layer: 16,
                tex_scale: 1.0,
                mesh_kind: BlockMeshKind::Cube,
            },
            PbrBlockDef {
                id: 15,
                key: "core:warm_window".into(),
                display_name: "Glowstone / Lit Window".into(),
                albedo: white,
                roughness: 0.14,
                metallic: 0.05,
                emissive: 1.7,
                solid: true,
                opaque: true,
                hardness: 0.6,
                top_tex_layer: 17,
                side_tex_layer: 17,
                bottom_tex_layer: 17,
                tex_scale: 1.0,
                mesh_kind: BlockMeshKind::Cube,
            },
            PbrBlockDef {
                id: 16,
                key: "core:oak_planks".into(),
                display_name: "Oak Planks".into(),
                albedo: white,
                roughness: 0.84,
                metallic: 0.0,
                emissive: 0.0,
                solid: true,
                opaque: true,
                hardness: 1.2,
                top_tex_layer: 18,
                side_tex_layer: 18,
                bottom_tex_layer: 18,
                tex_scale: 1.0,
                mesh_kind: BlockMeshKind::Cube,
            },
            PbrBlockDef {
                id: 22,
                key: "core:bricks".into(),
                display_name: "Bricks".into(),
                albedo: white,
                roughness: 0.86,
                metallic: 0.0,
                emissive: 0.0,
                solid: true,
                opaque: true,
                hardness: 2.0,
                top_tex_layer: 19,
                side_tex_layer: 19,
                bottom_tex_layer: 19,
                tex_scale: 1.0,
                mesh_kind: BlockMeshKind::Cube,
            },
        ];

        for def in builtins {
            reg.register_or_update(def);
        }
        reg
    }

    pub fn register_or_update(&mut self, def: PbrBlockDef) -> BlockStateId {
        let idx = def.id as usize;
        if idx >= self.by_id.len() {
            self.by_id.resize(idx + 1, None);
        }
        let state_id = BlockStateId(def.id);
        self.by_key.insert(def.key.clone(), state_id);
        self.by_id[idx] = Some(def);
        state_id
    }

    #[inline]
    pub fn get(&self, id: BlockStateId) -> &PbrBlockDef {
        self.by_id
            .get(id.0 as usize)
            .and_then(|opt| opt.as_ref())
            .unwrap_or_else(|| self.by_id[0].as_ref().expect("air exists"))
    }

    #[inline]
    pub fn id_by_key(&self, key: &str) -> Option<BlockStateId> {
        self.by_key.get(key).copied()
    }

    #[inline]
    pub fn is_solid(&self, id: BlockStateId) -> bool {
        !id.is_air() && self.get(id).solid
    }

    /// Custom 3D prop meshes (like 3D palm trees or curved streetlamps) do not occlude neighbor cubes!
    #[inline]
    pub fn is_opaque_cube(&self, id: BlockStateId) -> bool {
        if id.is_air() {
            return false;
        }
        let def = self.get(id);
        def.opaque && !matches!(def.mesh_kind, BlockMeshKind::CustomMesh { .. })
    }
}
