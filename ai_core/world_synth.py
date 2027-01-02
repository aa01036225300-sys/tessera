"""
Semantic Prompt Compiler, Morphing Graphics Controller & Progressive Live World Painter.

Behavior:
1. Default / `"обычный ванильный майнкрафт"` prompt:
   - `GraphicsProfile = vanilla_plus` (crisp 16x16 pixel-art textures, cubic blocks, classic MC shading + AO).
   - Generates rolling grassy hills, sandy lakeshore, oak trees, and a cozy wooden cabin.
2. `"ГТА 6..."` / Custom Game prompts:
   - `GraphicsProfile = custom_game_pbr` (smooth 64x64 AI-painted PBR textures, bump normals,
     continuous smooth 3D terrain slopes, and sculpted non-cubic 3D meshes for cars, curved palm trees, NPCs).
3. Live Progressive Detailing (`process_player_tick`):
   - While the player is playing, the AI continuously paints and streams new textures (`UploadTextures`),
     synthesizes new 3D meshes (`UploadCustomMeshes`, e.g., curved highway streetlamps & holographic billboards),
     and places new details into the live world (`VoxelPatch`) without pausing a single frame!
   - Also supports instant full-game live morphing mid-session via `ChatPrompt` (`V` / `G` hotkeys in engine).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Dict, List, Tuple

from ai_core.asset_painter import (
    build_curved_palm_tree_3d_mesh,
    build_humanoid_npc_3d_mesh,
    build_streetlamp_3d_mesh,
    build_supercar_3d_mesh,
    synthesize_gta_pbr_textures,
    synthesize_live_billboard_texture,
)

CHUNK_AXIS = 32
CHUNK_VOLUME = CHUNK_AXIS * CHUNK_AXIS * CHUNK_AXIS


def voxel_index(x: int, y: int, z: int) -> int:
    return (y * CHUNK_AXIS + z) * CHUNK_AXIS + x


def encode_chunk_rle(voxels: List[int]) -> List[int]:
    assert len(voxels) == CHUNK_VOLUME
    out: List[int] = []
    cur = voxels[0]
    run = 1
    for b in voxels[1:]:
        if b == cur and run < 65535:
            run += 1
        else:
            out.append(cur)
            out.append(run)
            cur = b
            run = 1
    out.append(cur)
    out.append(run)
    return out


def vanilla_plus_graphics() -> Dict[str, Any]:
    return {
        "mode": "vanilla_plus",
        "pixel_snap": True,
        "smooth_terrain": False,
        "bump_strength": 0.0,
        "specular_strength": 0.18,
    }


def mars_graphics() -> Dict[str, Any]:
    """Martian atmosphere: dusty red sky, butterscotch fog, low gravity, harsh sun."""
    return {
        "mode": "mars_colony",
        "pixel_snap": False,
        "smooth_terrain": True,
        "bump_strength": 0.45,
        "specular_strength": 0.35,
    }


def venus_graphics() -> Dict[str, Any]:
    """Venusian atmosphere: thick yellow-orange sulfuric acid clouds, crushing pressure, 0.9g."""
    return {
        "mode": "venus_colony",
        "pixel_snap": False,
        "smooth_terrain": True,
        "bump_strength": 0.3,
        "specular_strength": 0.15,
    }


def europa_graphics() -> Dict[str, Any]:
    """Europan atmosphere: thin ice-covered sky, blue tint, 0.13g, subsurface ocean."""
    return {
        "mode": "europa_colony",
        "pixel_snap": False,
        "smooth_terrain": True,
        "bump_strength": 0.25,
        "specular_strength": 0.5,
    }


def custom_pbr_graphics() -> Dict[str, Any]:
    return {
        "mode": "custom_game_pbr",
        "pixel_snap": False,
        "smooth_terrain": True,
        "bump_strength": 0.85,
        "specular_strength": 1.0,
    }


@dataclass
class ActiveWorldSession:
    world_name: str
    prompt: str
    seed: int
    archetype: str = "vanilla_plus"
    heat_level: float = 0.0
    broken_blocks: int = 0
    placed_blocks: int = 0
    progressive_stage: int = 0
    graphics: Dict[str, Any] = field(default_factory=vanilla_plus_graphics)
    environment: Dict[str, Any] = field(default_factory=dict)
    custom_blocks: List[Dict[str, Any]] = field(default_factory=list)
    custom_textures: List[Dict[str, Any]] = field(default_factory=list)
    custom_meshes: List[Dict[str, Any]] = field(default_factory=list)
    entities: List[Dict[str, Any]] = field(default_factory=list)
    story_hook: str = ""
    theme_summary: str = ""


class WorldSynthesizer:
    def init_world(
        self, world_name: str, prompt: str, seed: int
    ) -> Tuple[ActiveWorldSession, Dict[str, Any]]:
        p_low = prompt.lower().strip()

        is_vanilla = (not p_low) or any(
            k in p_low for k in ("ванил", "обычн", "vanilla", "classic minecraft", "майнкрафт")
        ) and not any(k in p_low for k in ("гта", "gta", "киберпанк", "марс", "другую игру", "венера", "venus", "европа", "europa"))

        if is_vanilla:
            return self._init_vanilla_plus(world_name, prompt, seed)

        if any(k in p_low for k in ("венера", "venus", "звезда утренняя", "evening star")):
            return self._init_venus_colony(world_name, prompt, seed)
        if any(k in p_low for k in ("европа", "europa", "ледяная луна", "ice moon")):
            return self._init_europa_colony(world_name, prompt, seed)
        if any(k in p_low for k in ("марс", "mars", "космос", "space")):
            return self._init_mars_colony(world_name, prompt, seed)
        else:
            archetype = "vice_metropolis"

        return self._init_custom_game(world_name, prompt, seed, archetype)

    def _init_vanilla_plus(
        self, world_name: str, prompt: str, seed: int
    ) -> Tuple[ActiveWorldSession, Dict[str, Any]]:
        gfx = vanilla_plus_graphics()
        env = {
            "sky_zenith": [0.20, 0.48, 0.92],
            "sky_horizon": [0.68, 0.84, 0.98],
            "fog_color": [0.70, 0.85, 0.98],
            "fog_density": 0.0030,
            "sun_dir": [0.48, 0.78, 0.40],
            "sun_color": [1.0, 0.97, 0.90],
            "gravity": 26.0,
            "time_of_day": 0.28,
        }
        theme_summary = "Vanilla+ Minecraft: чёткий 16×16 пиксель-арт, мягкий AO-свет, дубовая роща, озеро и хижина"
        story_hook = "Классический кубический мир. В любой момент попроси ИИ (или нажми G), чтобы превратить игру в другой сеттинг с новыми 3D-мешами и PBR-графикой!"

        # Restore default cubic blocks with built-in 16x16 pixel-art texture layers
        reset_blocks = [
            self._block_def(4, "core:sand", "Sand", 0.82, 0.0, 0.0, 5, 5, 5, "terrain_surface"),
            self._block_def(5, "core:water", "Water", 0.06, 0.05, 0.0, 6, 6, 6, "cube", solid=False, opaque=False),
            self._block_def(6, "core:asphalt", "Basalt", 0.75, 0.05, 0.0, 7, 7, 7, "cube"),
            self._block_def(8, "core:concrete", "Smooth Stone", 0.72, 0.0, 0.0, 9, 9, 9, "cube"),
            self._block_def(9, "core:glass_tower", "Framed Glass", 0.08, 0.2, 0.0, 10, 10, 10, "cube"),
            self._block_def(15, "core:warm_window", "Glowstone", 0.2, 0.0, 1.6, 17, 17, 17, "cube"),
        ]

        session = ActiveWorldSession(
            world_name=world_name,
            prompt=prompt,
            seed=seed,
            archetype="vanilla_plus",
            graphics=gfx,
            environment=env,
            custom_blocks=reset_blocks,
            custom_textures=[],
            custom_meshes=[],
            entities=[],
            story_hook=story_hook,
            theme_summary=theme_summary,
        )
        manifest = {
            "world_name": world_name,
            "prompt": prompt,
            "theme_summary": theme_summary,
            "seed": seed,
            "graphics": gfx,
            "environment": env,
            "custom_blocks": reset_blocks,
            "custom_textures": [],
            "custom_meshes": [],
            "spawn_pos": [-8.5, 20.0, -31.5],
            "story_hook": story_hook,
        }
        return session, manifest

    def _init_mars_colony(
        self, world_name: str, prompt: str, seed: int
    ) -> Tuple[ActiveWorldSession, Dict[str, Any]]:
        gfx = mars_graphics()
        env = {
            "sky_zenith": [0.52, 0.30, 0.20],
            "sky_horizon": [0.95, 0.62, 0.38],
            "fog_color": [0.85, 0.52, 0.30],
            "fog_density": 0.0055,
            "sun_dir": [0.35, 0.72, 0.55],
            "sun_color": [1.0, 0.82, 0.62],
            "gravity": 12.0,
            "time_of_day": 0.55,
        }
        theme_summary = "Mars Colony: rust-red regolith, butterscotch sky, 0.38g, habitat domes and solar arrays"
        story_hook = "Red planet outpost. Build habitats, deploy solar arrays, and survive the thin atmosphere. Low gravity lets you leap across craters."

        # Mars-themed blocks: red regolith, subsurface ice, habitat wall, solar panel, airlock glass
        reset_blocks = [
            self._block_def(4, "mars:red_regolith", "Red Regolith", 0.95, 0.02, 0.0, 26, 26, 26, "terrain_surface"),
            self._block_def(5, "mars:subsurface_ice", "Subsurface Ice", 0.08, 0.0, 0.0, 27, 27, 27, "cube", solid=False, opaque=False),
            self._block_def(6, "mars:habitat_wall", "Habitat Wall", 0.78, 0.04, 0.0, 21, 21, 21, "cube"),
            self._block_def(7, "mars:solar_panel", "Solar Array", 0.12, 0.06, 0.95, 22, 22, 22, "cube", solid=False, opaque=False),
            self._block_def(8, "mars:airlock_glass", "Airlock Glass", 0.35, 0.45, 0.55, 23, 23, 23, "cube", solid=False, opaque=False),
            self._block_def(9, "mars:dust_dune", "Dust Dune", 0.92, 0.04, 0.0, 24, 24, 24, "terrain_surface"),
        ]

        # Mars colony entities: rover + habitat dome
        entities = [
            {
                "entity_id": 101,
                "kind": "vehicle",
                "name": "Mars Rover (6-wheel)",
                "position": [-4.0, 12.5, -6.0],
                "velocity": [0.0, 0.0, 0.0],
                "yaw": 0.0,
                "half_extents": [1.1, 0.85, 2.4],
                "color": [0.85, 0.45, 0.25, 1.0],
                "behavior_tag": "surface_surveyor",
                "mesh_id": 10,
            },
            {
                "entity_id": 201,
                "kind": "structure",
                "name": "Habitat Dome Alpha",
                "position": [12.0, 13.0, -14.0],
                "velocity": [0.0, 0.0, 0.0],
                "yaw": 0.0,
                "half_extents": [6.0, 4.5, 6.0],
                "color": [0.90, 0.85, 0.80, 1.0],
                "behavior_tag": "life_support_hub",
                "mesh_id": 11,
            },
        ]

        session = ActiveWorldSession(
            world_name=world_name,
            prompt=prompt,
            seed=seed,
            archetype="mars_colony",
            graphics=gfx,
            environment=env,
            custom_blocks=reset_blocks,
            custom_textures=[],
            custom_meshes=[],
            entities=entities,
            story_hook=story_hook,
            theme_summary=theme_summary,
        )
        manifest = {
            "world_name": world_name,
            "prompt": prompt,
            "theme_summary": theme_summary,
            "seed": seed,
            "graphics": gfx,
            "environment": env,
            "custom_blocks": reset_blocks,
            "custom_textures": [],
            "custom_meshes": [],
            "spawn_pos": [-6.0, 15.0, -8.0],
            "story_hook": story_hook,
        }
        return session, manifest

    def _init_venus_colony(
        self, world_name: str, prompt: str, seed: int
    ) -> Tuple[ActiveWorldSession, Dict[str, Any]]:
        gfx = venus_graphics()
        env = {
            "sky_zenith": [0.62, 0.38, 0.18],
            "sky_horizon": [0.92, 0.55, 0.20],
            "fog_color": [0.95, 0.62, 0.30],
            "fog_density": 0.012,
            "sun_dir": [0.30, 0.70, 0.50],
            "sun_color": [1.0, 0.88, 0.70],
            "gravity": 22.0,
            "time_of_day": 0.45,
        }
        theme_summary = "Venus Colony: yellow-orange sulfuric acid clouds, crushing pressure, 0.9g, floating habitat platforms"
        story_hook = "High-altitude Venus outpost. Floating platforms above the cloud deck, sulfur-resistant materials, extreme pressure habitats."

        # Venus-themed blocks: sulfur-resistant regolith, pressure hull, floating platform, solar reflector, atmospheric processor
        reset_blocks = [
            self._block_def(4, "venus:yellow_regolith", "Yellow Regolith", 0.92, 0.04, 0.0, 26, 26, 26, "terrain_surface"),
            self._block_def(5, "venus:sulfuric_acid", "Sulfuric Acid Pool", 0.08, 0.0, 0.0, 27, 27, 27, "cube", solid=False, opaque=False),
            self._block_def(6, "venus:pressure_hull", "Pressure Hull", 0.88, 0.06, 0.0, 21, 21, 21, "cube"),
            self._block_def(7, "venus:solar_reflector", "Solar Reflector", 0.15, 0.02, 0.0, 22, 22, 22, "cube", solid=False, opaque=False),
            self._block_def(8, "venus:atmosphere_processor", "Atmosphere Processor", 0.70, 0.05, 0.0, 23, 23, 23, "cube", solid=False, opaque=False),
            self._block_def(9, "venus:cloud_platform", "Cloud Platform", 0.85, 0.03, 0.0, 24, 24, 24, "terrain_surface"),
        ]

        # Venus colony entities: atmospheric probe + floating habitat
        entities = [
            {
                "entity_id": 101,
                "kind": "vehicle",
                "name": "Venus Atmospheric Probe",
                "position": [-4.0, 15.0, -6.0],
                "velocity": [0.0, -0.5, 0.0],
                "yaw": 0.0,
                "half_extents": [0.9, 0.9, 0.9],
                "color": [0.95, 0.85, 0.60, 1.0],
                "behavior_tag": "atmospheric_surveyor",
                "mesh_id": 10,
            },
            {
                "entity_id": 201,
                "kind": "structure",
                "name": "Floating Habitat Gamma",
                "position": [14.0, 18.0, -12.0],
                "velocity": [0.0, 0.0, 0.0],
                "yaw": 0.0,
                "half_extents": [8.0, 3.0, 8.0],
                "color": [0.92, 0.80, 0.70, 1.0],
                "behavior_tag": "cloud_city_habitat",
                "mesh_id": 11,
            },
        ]

        session = ActiveWorldSession(
            world_name=world_name,
            prompt=prompt,
            seed=seed,
            archetype="venus_colony",
            graphics=gfx,
            environment=env,
            custom_blocks=reset_blocks,
            custom_textures=[],
            custom_meshes=[],
            entities=entities,
            story_hook=story_hook,
            theme_summary=theme_summary,
        )
        manifest = {
            "world_name": world_name,
            "prompt": prompt,
            "theme_summary": theme_summary,
            "seed": seed,
            "graphics": gfx,
            "environment": env,
            "custom_blocks": reset_blocks,
            "custom_textures": [],
            "custom_meshes": [],
            "spawn_pos": [-4.0, 20.0, -8.0],
            "story_hook": story_hook,
        }
        return session, manifest

    def _init_europa_colony(
        self, world_name: str, prompt: str, seed: int
    ) -> Tuple[ActiveWorldSession, Dict[str, Any]]:
        gfx = europa_graphics()
        env = {
            "sky_zenith": [0.10, 0.30, 0.60],
            "sky_horizon": [0.20, 0.40, 0.80],
            "fog_color": [0.80, 0.90, 1.00],
            "fog_density": 0.008,
            "sun_dir": [0.25, 0.65, 0.55],
            "sun_color": [1.0, 0.90, 0.95],
            "gravity": 3.2,
            "time_of_day": 0.35,
        }
        theme_summary = "Europa Colony: thin ice-covered sky, blue tint, 0.13g, subsurface ocean habitats"
        story_hook = "Ice moon outpost. Drill through the ice crust to reach the subsurface ocean. Low gravity, radiation-shielded habitats."

        # Europa-themed blocks: ice crust, subsurface ocean, radiation shield, hydroponic farm, drill head
        reset_blocks = [
            self._block_def(4, "europa:ice_crust", "Ice Crust", 0.85, 0.02, 0.0, 26, 26, 26, "terrain_surface"),
            self._block_def(5, "europa:subsurface_ocean", "Subsurface Ocean", 0.05, 0.0, 0.0, 27, 27, 27, "cube", solid=False, opaque=False),
            self._block_def(6, "europa:radiation_shield", "Radiation Shield", 0.90, 0.05, 0.0, 21, 21, 21, "cube"),
            self._block_def(7, "europa:hydroponic_farm", "Hydroponic Farm", 0.40, 0.10, 0.0, 22, 22, 22, "cube", solid=False, opaque=False),
            self._block_def(8, "europa:drill_head", "Ice Drill Head", 0.95, 0.04, 0.0, 23, 23, 23, "cube", solid=False, opaque=False),
            self._block_def(9, "europa:frost_fog", "Frost Fog", 0.70, 0.06, 0.0, 24, 24, 24, "terrain_surface"),
        ]

        # Europa colony entities: ice drill + ocean habitat
        entities = [
            {
                "entity_id": 101,
                "kind": "vehicle",
                "name": "Europa Ice Drill",
                "position": [-4.0, 14.0, -6.0],
                "velocity": [0.0, 0.0, 0.0],
                "yaw": 0.0,
                "half_extents": [0.8, 0.8, 1.2],
                "color": [0.80, 0.85, 0.90, 1.0],
                "behavior_tag": "ice_drilling",
                "mesh_id": 10,
            },
            {
                "entity_id": 201,
                "kind": "structure",
                "name": "Ocean Habitat Alpha",
                "position": [12.0, 13.0, -14.0],
                "velocity": [0.0, 0.0, 0.0],
                "yaw": 0.0,
                "half_extents": [6.0, 4.0, 6.0],
                "color": [0.70, 0.80, 0.95, 1.0],
                "behavior_tag": "ocean_research",
                "mesh_id": 11,
            },
        ]

        session = ActiveWorldSession(
            world_name=world_name,
            prompt=prompt,
            seed=seed,
            archetype="europa_colony",
            graphics=gfx,
            environment=env,
            custom_blocks=reset_blocks,
            custom_textures=[],
            custom_meshes=[],
            entities=entities,
            story_hook=story_hook,
            theme_summary=theme_summary,
        )
        manifest = {
            "world_name": world_name,
            "prompt": prompt,
            "theme_summary": theme_summary,
            "seed": seed,
            "graphics": gfx,
            "environment": env,
            "custom_blocks": reset_blocks,
            "custom_textures": [],
            "custom_meshes": [],
            "spawn_pos": [-4.0, 18.0, -8.0],
            "story_hook": story_hook,
        }
        return session, manifest

    def _init_custom_game(
        self, world_name: str, prompt: str, seed: int, archetype: str
    ) -> Tuple[ActiveWorldSession, Dict[str, Any]]:
        gfx = custom_pbr_graphics()
        night_mode = any(k in prompt.lower() for k in ("ночь", "night", "киберпанк", "cyberpunk"))

        env = (
            {
                "sky_zenith": [0.05, 0.05, 0.18],
                "sky_horizon": [0.42, 0.14, 0.48],
                "fog_color": [0.28, 0.10, 0.36],
                "fog_density": 0.0038,
                "sun_dir": [-0.55, 0.22, -0.45],
                "sun_color": [1.0, 0.48, 0.62],
                "gravity": 25.0,
                "time_of_day": 0.78,
            }
            if night_mode
            else {
                "sky_zenith": [0.14, 0.22, 0.58],
                "sky_horizon": [0.98, 0.52, 0.40],
                "fog_color": [0.90, 0.50, 0.45],
                "fog_density": 0.0034,
                "sun_dir": [-0.62, 0.34, -0.42],
                "sun_color": [1.0, 0.72, 0.50],
                "gravity": 25.0,
                "time_of_day": 0.66,
            }
        )

        # 1. Synthesize high-res 64x64 seamless PBR textures (replacing 16x16 pixel art!)
        textures = synthesize_gta_pbr_textures()

        # 2. Synthesize custom non-cubic 3D meshes (sculpted supercars with round wheels, curved 3D palm trees, 3D NPC!)
        meshes = [
            build_supercar_3d_mesh(1, "ai:vice_cheetah_gt_3d", [0.96, 0.14, 0.34], [1.0, 0.15, 0.75]),
            build_supercar_3d_mesh(2, "ai:infernus_cyan_3d", [0.10, 0.82, 0.96], [0.10, 0.95, 1.0]),
            build_curved_palm_tree_3d_mesh(3),
            build_humanoid_npc_3d_mesh(5),
        ]

        # 3. Rebind blocks to high-res 64x64 PBR texture layers, smooth terrain slopes, and custom 3D meshes!
        custom_blocks = [
            self._block_def(4, "core:sand", "Smooth Coastal Sand", 0.76, 0.0, 0.0, 26, 26, 26, "terrain_surface"),
            self._block_def(5, "core:water", "Tropical Ocean", 0.05, 0.08, 0.0, 27, 27, 27, "cube", solid=False, opaque=False),
            self._block_def(6, "core:asphalt", "Wet Micro-Asphalt", 0.22, 0.06, 0.0, 20, 20, 20, "cube"),
            self._block_def(8, "core:concrete", "Travertine Sidewalk", 0.58, 0.02, 0.0, 21, 21, 21, "cube"),
            self._block_def(9, "core:glass_tower", "Curtain-Wall Glass", 0.05, 0.42, 0.04, 22, 22, 22, "cube"),
            self._block_def(15, "core:warm_window", "Lit Penthouse Suite", 0.10, 0.08, 1.85, 23, 23, 23, "cube"),
            self._block_def(17, "ai:art_deco_coral", "Fluted Art-Deco Coral", 0.54, 0.02, 0.0, 24, 24, 24, "cube"),
            self._block_def(18, "ai:miami_mint", "Ocean Drive Mint Facade", 0.46, 0.06, 0.14, 25, 25, 25, "cube"),
            {
                "id": 19,
                "key": "ai:palm_tree_3d",
                "display_name": "3D Curved Tropical Palm",
                "albedo": [1.0, 1.0, 1.0, 1.0],
                "roughness": 0.75,
                "metallic": 0.0,
                "emissive": 0.0,
                "solid": True,
                "opaque": False,
                "hardness": 1.2,
                "top_tex_layer": 0,
                "side_tex_layer": 0,
                "bottom_tex_layer": 0,
                "tex_scale": 1.0,
                "mesh_kind": {"kind": "custom_mesh", "mesh_id": 3},
            },
        ]

        entities = [
            {
                "entity_id": 101,
                "kind": "vehicle",
                "name": "Cheetah Vice GT (3D)",
                "position": [-1.4, 11.72, -13.5],
                "velocity": [0.0, 0.0, 3.2],
                "yaw": 0.0,
                "half_extents": [1.05, 0.68, 2.25],
                "color": [0.96, 0.14, 0.34],
                "behavior_tag": "highway_cruiser_north",
                "mesh_id": 1,
            },
            {
                "entity_id": 102,
                "kind": "vehicle",
                "name": "Infernus Neon Cyan (3D)",
                "position": [4.2, 11.72, 2.0],
                "velocity": [0.0, 0.0, -3.5],
                "yaw": 3.14159,
                "half_extents": [1.05, 0.65, 2.25],
                "color": [0.10, 0.82, 0.96],
                "behavior_tag": "highway_cruiser_south",
                "mesh_id": 2,
            },
            {
                "entity_id": 201,
                "kind": "npc",
                "name": "Ocean Drive Fixer (3D)",
                "position": [9.2, 11.90, -10.0],
                "velocity": [0.0, 0.0, 0.0],
                "yaw": -1.57,
                "half_extents": [0.35, 0.90, 0.35],
                "color": [0.95, 0.82, 0.25],
                "behavior_tag": "story_contact",
                "mesh_id": 5,
            },
        ]

        theme_summary = "AI Custom Game (Vice Metropolis): 64×64 PBR-текстуры с bump-рельефом, гладкий песчаный пляж, изогнутые 3D-пальмы и 3D-спорткары с колёсами"
        story_hook = "ИИ заменил графику, текстуры и меши под GTA-сеттинг и продолжает дорисовывать улицы фонарями и неоновыми билбордами прямо на ходу."

        session = ActiveWorldSession(
            world_name=world_name,
            prompt=prompt,
            seed=seed,
            archetype=archetype,
            graphics=gfx,
            environment=env,
            custom_blocks=custom_blocks,
            custom_textures=textures,
            custom_meshes=meshes,
            entities=entities,
            story_hook=story_hook,
            theme_summary=theme_summary,
        )

        manifest = {
            "world_name": world_name,
            "prompt": prompt,
            "theme_summary": theme_summary,
            "seed": seed,
            "graphics": gfx,
            "environment": env,
            "custom_blocks": custom_blocks,
            "custom_textures": textures,
            "custom_meshes": meshes,
            "spawn_pos": [-18.5, 20.0, -28.5],
            "story_hook": story_hook,
        }
        return session, manifest

    @staticmethod
    def _block_def(
        bid: int,
        key: str,
        name: str,
        roughness: float,
        metallic: float,
        emissive: float,
        top_tex: int,
        side_tex: int,
        bot_tex: int,
        mesh_kind_name: str,
        solid: bool = True,
        opaque: bool = True,
    ) -> Dict[str, Any]:
        return {
            "id": bid,
            "key": key,
            "display_name": name,
            "albedo": [1.0, 1.0, 1.0, 1.0],
            "roughness": roughness,
            "metallic": metallic,
            "emissive": emissive,
            "solid": solid,
            "opaque": opaque,
            "hardness": 1.5,
            "top_tex_layer": top_tex,
            "side_tex_layer": side_tex,
            "bottom_tex_layer": bot_tex,
            "tex_scale": 1.0,
            "mesh_kind": {"kind": mesh_kind_name},
        }

    def generate_chunk(self, session: ActiveWorldSession, cx: int, cy: int, cz: int) -> List[int]:
        if cy < 0 or cy > 3:
            return [0] * CHUNK_VOLUME
        voxels = [0] * CHUNK_VOLUME
        ox, oy, oz = cx * CHUNK_AXIS, cy * CHUNK_AXIS, cz * CHUNK_AXIS

        if session.archetype == "vanilla_plus":
            self._fill_vanilla_plus_chunk(voxels, ox, oy, oz)
        else:
            self._fill_vice_city_chunk(voxels, ox, oy, oz, session.seed)
        return voxels

    def _fill_vanilla_plus_chunk(self, voxels: List[int], ox: int, oy: int, oz: int) -> None:
        for lz in range(CHUNK_AXIS):
            wz = oz + lz
            for lx in range(CHUNK_AXIS):
                wx = ox + lx
                h = self._vanilla_height(wx, wz)
                for wy in range(max(oy, 0), min(max(h + 1, 9), oy + CHUNK_AXIS)):
                    if wy < h - 3:
                        bid = 1
                    elif wy < h:
                        bid = 4 if h <= 9 else 2
                    elif wy == h:
                        bid = 4 if h <= 9 else 3
                    elif wy <= 8:
                        bid = 5
                    else:
                        bid = 0
                    if bid:
                        voxels[voxel_index(lx, wy - oy, lz)] = bid

        # Classic cubic oak trees & lakeside cabin
        for tx, tz in ((6, -8), (15, -14), (22, -4), (10, 6), (-4, 10), (20, 12)):
            gh = self._vanilla_height(tx, tz)
            if gh >= 10:
                self._stamp_voxel_tree(voxels, ox, oy, oz, tx, gh + 1, tz)

        self._stamp_lakeside_cabin(voxels, ox, oy, oz, 8, -20)

    @staticmethod
    def _vanilla_height(wx: int, wz: int) -> int:
        fx, fz = wx * 0.055, wz * 0.055
        hills = round(math.sin(fx) * 3.8 + math.cos(fz) * 3.2 + math.sin((fx + fz) * 0.6) * 2.4)
        lake_bias = round(max(-5.0, (wx + 4) * 0.35)) if wx < -4 else 0
        return max(4, 11 + hills + lake_bias)

    @staticmethod
    def _set_if_in_chunk(voxels: List[int], ox: int, oy: int, oz: int, wx: int, wy: int, wz: int, bid: int) -> None:
        if ox <= wx < ox + CHUNK_AXIS and oy <= wy < oy + CHUNK_AXIS and oz <= wz < oz + CHUNK_AXIS:
            voxels[voxel_index(wx - ox, wy - oy, wz - oz)] = bid

    def _stamp_voxel_tree(self, voxels: List[int], ox: int, oy: int, oz: int, tx: int, ty: int, tz: int) -> None:
        for dy in (2, 3):
            for dz in range(-2, 3):
                for dx in range(-2, 3):
                    if abs(dx) == 2 and abs(dz) == 2 and dy == 3:
                        continue
                    self._set_if_in_chunk(voxels, ox, oy, oz, tx + dx, ty + dy, tz + dz, 14)
        for dy in (4, 5):
            for dz in range(-1, 2):
                for dx in range(-1, 2):
                    if dy == 5 and abs(dx) == 1 and abs(dz) == 1:
                        continue
                    self._set_if_in_chunk(voxels, ox, oy, oz, tx + dx, ty + dy, tz + dz, 14)
        for dy in range(5):
            self._set_if_in_chunk(voxels, ox, oy, oz, tx, ty + dy, tz, 13)

    def _stamp_lakeside_cabin(self, voxels: List[int], ox: int, oy: int, oz: int, cx: int, cz: int) -> None:
        by = max(10, self._vanilla_height(cx, cz))
        for dz in range(-3, 4):
            for dx in range(-3, 4):
                self._set_if_in_chunk(voxels, ox, oy, oz, cx + dx, by, cz + dz, 1)
                wall = abs(dx) == 3 or abs(dz) == 3
                corner = abs(dx) == 3 and abs(dz) == 3
                for dy in range(1, 5):
                    if corner:
                        bid = 13
                    elif wall:
                        if dz == -3 and dx == 0 and dy <= 2:
                            bid = 0
                        elif dy == 2 and (dx == 0 or dz == 0):
                            bid = 9
                        else:
                            bid = 16
                    else:
                        bid = 0
                    self._set_if_in_chunk(voxels, ox, oy, oz, cx + dx, by + dy, cz + dz, bid)
        for step in range(4):
            span = 4 - step
            for dz in range(-4, 5):
                for dx in range(-span, span + 1):
                    self._set_if_in_chunk(voxels, ox, oy, oz, cx + dx, by + 5 + step, cz + dz, 16)
        # Classic red-brick chimney + glowing lantern + cobblestone path to lake!
        for cy_off in range(1, 10):
            self._set_if_in_chunk(voxels, ox, oy, oz, cx + 2, by + cy_off, cz + 2, 22)
        self._set_if_in_chunk(voxels, ox, oy, oz, cx, by + 3, cz, 15)
        self._set_if_in_chunk(voxels, ox, oy, oz, cx - 1, by + 3, cz - 4, 15)
        for pz in range(cz - 7, cz - 3):
            gh = self._vanilla_height(cx, pz)
            self._set_if_in_chunk(voxels, ox, oy, oz, cx, gh, pz, 1)
            self._set_if_in_chunk(voxels, ox, oy, oz, cx - 1, gh, pz, 1)

    def _fill_vice_city_chunk(self, voxels: List[int], ox: int, oy: int, oz: int, seed: int) -> None:
        for lz in range(CHUNK_AXIS):
            wz = oz + lz
            for lx in range(CHUNK_AXIS):
                wx = ox + lx

                if wx < -18:
                    for wy in range(max(oy, 0), min(8, oy + CHUNK_AXIS)):
                        voxels[voxel_index(lx, wy - oy, lz)] = 1 if wy < 3 else (4 if wy == 3 else 5)
                    continue

                if wx < -5:
                    # Smooth continuous beach slope rising from ocean (y=7) up to highway promenade (y=10)!
                    beach_top = 7 + (wx + 18) // 4
                    for wy in range(max(oy, 0), min(beach_top + 1, oy + CHUNK_AXIS)):
                        voxels[voxel_index(lx, wy - oy, lz)] = 1 if wy < 4 else 4

                    # Place a single custom 3D Curved Palm Tree block (`id=19`) every 12m along the beach!
                    if wx == -8 and (wz % 12 == 0):
                        palm_y = beach_top + 1
                        if oy <= palm_y < oy + CHUNK_AXIS:
                            voxels[voxel_index(lx, palm_y - oy, lz)] = 19
                    continue

                if wx <= 7:
                    for wy in range(max(oy, 0), min(11, oy + CHUNK_AXIS)):
                        if wy < 10:
                            bid = 1
                        elif wx == 1 and (wz % 6 < 3):
                            bid = 7
                        elif wx in (-5, 7):
                            bid = 8
                        else:
                            bid = 6
                        voxels[voxel_index(lx, wy - oy, lz)] = bid
                    continue

                for wy in range(max(oy, 0), min(11, oy + CHUNK_AXIS)):
                    voxels[voxel_index(lx, wy - oy, lz)] = 1 if wy < 9 else 8

                lot_x = (wx - 10) // 22
                lot_z = wz // 22
                bx = (wx - 10) % 22
                bz = wz % 22

                h_mix = abs((lot_x * 73856093) ^ (lot_z * 19349663) ^ seed)
                tower_h = 24 + (h_mix % 50)
                facade_mat = 17 if (h_mix % 3 == 0) else (18 if (h_mix % 3 == 1) else 8)
                neon_mat = 10 if (h_mix % 2 == 0) else 11

                if 2 <= bx <= 18 and 2 <= bz <= 18:
                    top_y = 10 + tower_h
                    lo = max(oy, 11)
                    hi = min(top_y + 1, oy + CHUNK_AXIS)
                    on_wall = bx in (2, 18) or bz in (2, 18)
                    is_corner = bx in (2, 18) and bz in (2, 18)

                    for wy in range(lo, hi):
                        if not on_wall:
                            if wy % 5 == 0 or wy == top_y:
                                voxels[voxel_index(lx, wy - oy, lz)] = 8
                        elif is_corner:
                            voxels[voxel_index(lx, wy - oy, lz)] = neon_mat
                        elif wy == top_y or wy == top_y - 1:
                            voxels[voxel_index(lx, wy - oy, lz)] = 12 if wy == top_y else neon_mat
                        elif wy % 4 == 0:
                            voxels[voxel_index(lx, wy - oy, lz)] = facade_mat
                        else:
                            lit = ((wx * 3 + wz * 5 + wy * 7 + h_mix) % 8) == 0
                            voxels[voxel_index(lx, wy - oy, lz)] = 15 if lit else 9

    def process_player_tick(
        self,
        session: ActiveWorldSession,
        tick: int,
        position: List[float],
        velocity: List[float],
        look_dir: List[float],
        events: List[Dict[str, Any]],
    ) -> List[Dict[str, Any]]:
        """
        Live Real-Time World Director & Progressive Asset Painter ("дорисовывание во время игры"):
        1. Progressively paints new 64x64 textures & synthesizes new 3D streetlamp/billboard meshes on the fly!
        2. Moves 3D highway traffic smoothly.
        3. Handles live full-game morphing (`ChatPrompt`: Vanilla+ <-> GTA 6 / Custom Game) & player actions!
        """
        responses: List[Dict[str, Any]] = []

        # --- A. Progressive Real-Time World Painting & Detailing (in CustomGamePbr mode) ---
        if session.archetype != "vanilla_plus":
            if session.progressive_stage == 0:
                session.progressive_stage = 1
                # Live-paint a brand-new 64x64 holographic neon billboard texture & register block 20!
                billboard_tex = synthesize_live_billboard_texture()
                billboard_block = self._block_def(
                    20,
                    "ai:neon_billboard",
                    "Live-Painted Synthwave Billboard",
                    0.15,
                    0.05,
                    1.9,
                    28,
                    28,
                    28,
                    "cube",
                )
                responses.append({"msg": "upload_textures", "textures": [billboard_tex]})
                responses.append(
                    {"msg": "register_blocks", "blocks": [billboard_block], "remesh_world": False}
                )
                # Paint glowing billboards onto the Ocean Drive building facade live!
                bb_edits = [
                    {"pos": [12, y, z], "block_id": 20}
                    for y in range(18, 22)
                    for z in range(-16, -12)
                ]
                responses.append(
                    {
                        "msg": "voxel_patch",
                        "reason": "ИИ дорисовал на лету неоновый билборд 64×64 на фасаде небоскрёба",
                        "edits": bb_edits,
                    }
                )

            elif session.progressive_stage == 1:
                session.progressive_stage = 2
                # Live-synthesize a new 3D Curved Chrome Highway Streetlamp mesh & line Ocean Drive!
                lamp_mesh = build_streetlamp_3d_mesh(4)
                lamp_block = {
                    "id": 21,
                    "key": "ai:streetlamp_3d",
                    "display_name": "3D Curved Chrome Streetlamp",
                    "albedo": [1.0, 1.0, 1.0, 1.0],
                    "roughness": 0.14,
                    "metallic": 0.94,
                    "emissive": 0.0,
                    "solid": True,
                    "opaque": False,
                    "hardness": 2.5,
                    "top_tex_layer": 0,
                    "side_tex_layer": 0,
                    "bottom_tex_layer": 0,
                    "tex_scale": 1.0,
                    "mesh_kind": {"kind": "custom_mesh", "mesh_id": 4},
                }
                responses.append(
                    {"msg": "upload_custom_meshes", "meshes": [lamp_mesh], "remesh_world": False}
                )
                responses.append(
                    {"msg": "register_blocks", "blocks": [lamp_block], "remesh_world": False}
                )
                lamp_edits = [
                    {"pos": [7, 11, z], "block_id": 21} for z in range(-24, 30, 12)
                ]
                responses.append(
                    {
                        "msg": "voxel_patch",
                        "reason": "ИИ синтезировал 3D-меш изогнутых фонарей и расставил их вдоль шоссе",
                        "edits": lamp_edits,
                    }
                )

        # --- B. Advance 3D Highway Vehicles ---
        moved = False
        for ent in session.entities:
            if ent["kind"] == "vehicle":
                ent["position"][2] += ent["velocity"][2] * 0.25
                if ent["position"][2] > 48.0:
                    ent["position"][2] = -48.0
                elif ent["position"][2] < -48.0:
                    ent["position"][2] = 48.0
                moved = True
        if moved:
            responses.append({"msg": "spawn_or_update_entities", "entities": session.entities})

        # --- C. React to Discrete Player Events & Live Morph Requests ---
        for ev in events:
            ev_type = ev.get("type")

            if ev_type == "chat_prompt":
                msg_text = ev.get("message", "")
                new_sess, manifest = self.init_world(session.world_name, msg_text, session.seed)
                session.archetype = new_sess.archetype
                session.graphics = new_sess.graphics
                session.environment = new_sess.environment
                session.custom_blocks = new_sess.custom_blocks
                session.custom_textures = new_sess.custom_textures
                session.custom_meshes = new_sess.custom_meshes
                session.entities = new_sess.entities
                session.progressive_stage = 0

                if session.custom_textures:
                    responses.append({"msg": "upload_textures", "textures": session.custom_textures})
                if session.custom_meshes:
                    responses.append(
                        {"msg": "upload_custom_meshes", "meshes": session.custom_meshes, "remesh_world": False}
                    )
                if session.custom_blocks:
                    responses.append(
                        {"msg": "register_blocks", "blocks": session.custom_blocks, "remesh_world": False}
                    )
                responses.append(
                    {"msg": "set_graphics_profile", "profile": session.graphics, "remesh_world": True}
                )
                responses.append(
                    {
                        "msg": "update_environment",
                        "environment": session.environment,
                        "narrative": f"ИИ перестроил графику, текстуры и 3D-меши под запрос: '{msg_text}'",
                    }
                )
                responses.append({"msg": "spawn_or_update_entities", "entities": session.entities})

            elif ev_type == "block_broken":
                session.broken_blocks += 1
                session.heat_level = min(5.0, session.heat_level + 0.5)
                bx, by, bz = ev["pos"]
                if session.archetype != "vanilla_plus" and session.broken_blocks % 2 == 1:
                    patrol_mesh_id = 30 + (session.broken_blocks % 5)
                    patrol_mesh = build_supercar_3d_mesh(
                        patrol_mesh_id,
                        "ai:vcpd_interceptor_3d",
                        [0.12, 0.28, 0.92],
                        [1.0, 0.12, 0.18],
                    )
                    responses.append(
                        {"msg": "upload_custom_meshes", "meshes": [patrol_mesh], "remesh_world": False}
                    )
                    patrol = {
                        "entity_id": 500 + session.broken_blocks,
                        "kind": "vehicle",
                        "name": "VCPD 3D Interceptor",
                        "position": [1.5, 11.72, float(bz - 12)],
                        "velocity": [0.0, 0.0, 5.5],
                        "yaw": 0.0,
                        "half_extents": [1.08, 0.70, 2.25],
                        "color": [0.12, 0.28, 0.92],
                        "behavior_tag": "police_pursuit",
                        "mesh_id": patrol_mesh_id,
                    }
                    session.entities.append(patrol)
                    responses.append({"msg": "spawn_or_update_entities", "entities": [patrol]})

        return responses
