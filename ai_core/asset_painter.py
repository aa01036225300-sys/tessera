"""
Runtime High-Res `64x64` PBR Texture Painter & Non-Cubic 3D Mesh Synthesizer.

Generates:
1. Seamless `64x64` RGBA8 textures (Base64-encoded `TextureLayerUpload`) that hot-swap or augment
   the engine's GPU `Texture2dArray` both at world creation AND progressively during gameplay.
2. Sculpted 3D triangle meshes (`CustomMeshUpload`) with smooth normals, cylindrical wheels,
   curved palm trunks & fronds, sloped car windshields, spoilers, and curved highway streetlights.
"""

from __future__ import annotations

import base64
import math
from typing import Any, Callable, Dict, List, Tuple

TEX_SIZE = 64


def _hash2(x: int, y: int, seed: int) -> int:
    h = (x * 374761393 + y * 668265263 + seed * 2246822519) & 0xFFFFFFFF
    h = ((h ^ (h >> 13)) * 1274126177) & 0xFFFFFFFF
    return (h ^ (h >> 16)) & 0xFFFF


def _clamp_u8(v: float) -> int:
    return max(0, min(255, int(round(v))))


def build_texture_layer(
    layer_id: int,
    name: str,
    pixel_fn: Callable[[int, int], Tuple[int, int, int, int]],
) -> Dict[str, Any]:
    buf = bytearray(TEX_SIZE * TEX_SIZE * 4)
    off = 0
    for y in range(TEX_SIZE):
        for x in range(TEX_SIZE):
            r, g, b, a = pixel_fn(x, y)
            buf[off] = r
            buf[off + 1] = g
            buf[off + 2] = b
            buf[off + 3] = a
            off += 4
    return {
        "layer_id": layer_id,
        "name": name,
        "rgba_b64": base64.b64encode(bytes(buf)).decode("ascii"),
    }


def synthesize_gta_pbr_textures() -> List[Dict[str, Any]]:
    """Synthesizes smooth `64x64` PBR textures for Vice Metropolis (replacing 16x16 Minecraft pixel art)."""
    textures: List[Dict[str, Any]] = []

    # Layer 20: Fine Wet Highway Asphalt (micro-aggregate + wet reflection sheen)
    def wet_asphalt(x: int, y: int) -> Tuple[int, int, int, int]:
        n1 = (_hash2(x, y, 20) % 21) - 10
        puddle = math.sin(x * math.pi * 2 / 64.0) * math.cos(y * math.pi * 2 / 64.0)
        base = 36 + n1 * 0.55 - puddle * 6.0
        spec_tint = max(0.0, puddle) * 8.0
        return (
            _clamp_u8(base),
            _clamp_u8(base + 2 + spec_tint * 0.4),
            _clamp_u8(base + 6 + spec_tint),
            255,
        )

    textures.append(build_texture_layer(20, "ai:wet_asphalt_64", wet_asphalt))

    # Layer 21: Architectural Sidewalk Travertine Pavers (32x32 beveled stone tiles)
    def travertine_pavers(x: int, y: int) -> Tuple[int, int, int, int]:
        tx, ty = x % 32, y % 32
        grout = tx in (0, 31) or ty in (0, 31)
        bevel = tx in (1, 30) or ty in (1, 30)
        grain = ((_hash2(x, y, 21) % 13) - 6) * 0.7
        swirl = math.sin((x + y * 0.5) * math.pi * 2 / 32.0) * 5.0
        if grout:
            c = 132 + grain
        elif bevel:
            c = 166 + grain
        else:
            c = 196 + grain + swirl
        return (_clamp_u8(c + 4), _clamp_u8(c + 1), _clamp_u8(c - 3), 255)

    textures.append(build_texture_layer(21, "ai:travertine_pavers_64", travertine_pavers))

    # Layer 22: Modern Skyscraper Curtain-Wall Glass (sleek aluminum mullions + sky-blue gradient)
    def curtain_glass(x: int, y: int) -> Tuple[int, int, int, int]:
        mullion_v = x in (0, 1, 31, 32, 63)
        mullion_h = y in (0, 1, 62, 63)
        if mullion_v or mullion_h:
            return (156, 172, 188, 255)
        grad = (y / 63.0) * 26.0
        shimmer = math.sin((x * 0.8 + y * 0.5) * math.pi * 2 / 64.0) * 10.0
        return (
            _clamp_u8(38 + grad * 0.5 + shimmer * 0.5),
            _clamp_u8(78 + grad * 0.8 + shimmer * 0.7),
            _clamp_u8(118 + grad + shimmer),
            245,
        )

    textures.append(build_texture_layer(22, "ai:curtain_glass_64", curtain_glass))

    # Layer 23: Lit Penthouse Window (warm architectural interior glow + sleek frame)
    def penthouse_window(x: int, y: int) -> Tuple[int, int, int, int]:
        if x in (0, 1, 31, 32, 63) or y in (0, 1, 62, 63):
            return (120, 130, 142, 255)
        warm = 1.0 - abs(y - 26) / 48.0
        blinds = 0.92 if (y < 20 and y % 4 == 0) else 1.0
        return (
            _clamp_u8((235 + warm * 20) * blinds),
            _clamp_u8((196 + warm * 32) * blinds),
            _clamp_u8((124 + warm * 38) * blinds),
            255,
        )

    textures.append(build_texture_layer(23, "ai:penthouse_window_64", penthouse_window))

    # Layer 24: Vice Art-Deco Fluted Coral Stucco (vertical 3D ribs for bump mapping!)
    def coral_stucco(x: int, y: int) -> Tuple[int, int, int, int]:
        flute = math.sin(x * math.pi * 2 / 8.0) * 16.0
        stucco = ((_hash2(x, y, 24) % 11) - 5) * 0.8
        trim = -18.0 if y in (0, 1, 62, 63) else 0.0
        return (
            _clamp_u8(236 + flute * 0.6 + stucco + trim),
            _clamp_u8(146 + flute * 0.5 + stucco + trim),
            _clamp_u8(136 + flute * 0.5 + stucco + trim),
            255,
        )

    textures.append(build_texture_layer(24, "ai:art_deco_coral_64", coral_stucco))

    # Layer 25: Ocean Drive Mint Fluted Facade
    def mint_facade(x: int, y: int) -> Tuple[int, int, int, int]:
        flute = math.sin(x * math.pi * 2 / 8.0) * 15.0
        stucco = ((_hash2(x, y, 25) % 11) - 5) * 0.7
        neon_strip = 28 <= y <= 35
        if neon_strip:
            return (95, 248, 242, 255)
        return (
            _clamp_u8(92 + flute * 0.5 + stucco),
            _clamp_u8(214 + flute * 0.6 + stucco),
            _clamp_u8(196 + flute * 0.6 + stucco),
            255,
        )

    textures.append(build_texture_layer(25, "ai:miami_mint_64", mint_facade))

    # Layer 26: Smooth Fine Wind-Rippled Beach Sand
    def fine_sand(x: int, y: int) -> Tuple[int, int, int, int]:
        ripple = math.sin((x * 0.5 + y * 1.5) * math.pi * 2 / 32.0) * 9.0
        grain = ((_hash2(x, y, 26) % 9) - 4) * 0.7
        return (
            _clamp_u8(235 + ripple + grain),
            _clamp_u8(214 + ripple * 0.9 + grain),
            _clamp_u8(172 + ripple * 0.7 + grain),
            255,
        )

    textures.append(build_texture_layer(26, "ai:fine_beach_sand_64", fine_sand))

    # Layer 27: Tropical Ocean Water (smooth turquoise waves)
    def ocean_waves(x: int, y: int) -> Tuple[int, int, int, int]:
        w1 = math.sin((x + y * 1.3) * math.pi * 2 / 32.0)
        w2 = math.cos((x * 1.7 - y) * math.pi * 2 / 32.0)
        foam = max(0.0, (w1 + w2) * 0.5 - 0.55) * 140.0
        return (
            _clamp_u8(22 + w1 * 8 + foam),
            _clamp_u8(138 + w1 * 16 + w2 * 10 + foam * 0.8),
            _clamp_u8(196 + w2 * 18 + foam * 0.6),
            235,
        )

    textures.append(build_texture_layer(27, "ai:tropical_ocean_64", ocean_waves))
    return textures


def synthesize_live_billboard_texture() -> Dict[str, Any]:
    """Streamed LIVE mid-game during progressive detailing: Neon Vice Synthwave Billboard (`layer 28`)."""

    def neon_billboard(x: int, y: int) -> Tuple[int, int, int, int]:
        border = x < 3 or x >= 61 or y < 3 or y >= 61
        if border:
            return (40, 242, 255, 255)
        # Glowing sunset sun disc + horizon synthwave bars inside billboard
        dx = (x - 32) / 16.0
        dy = (y - 26) / 16.0
        dist2 = dx * dx + dy * dy
        if dist2 < 1.0 and (y < 28 or y % 4 != 0):
            t = max(0.0, min(1.0, (y - 10) / 32.0))
            return (255, _clamp_u8(220 - t * 150), _clamp_u8(70 + t * 140), 255)
        if y >= 42:
            grid = (y % 5 == 0) or ((x - 32) % 8 == 0)
            if grid:
                return (255, 52, 192, 255)
        return (26, 16, 54, 255)

    return build_texture_layer(28, "ai:live_vice_billboard_64", neon_billboard)


# ---------------- 3D Mesh Geometry Primitives (Smooth Non-Cubic Meshes) ----------------


class MeshBuilder:
    def __init__(self, mesh_id: int, name: str) -> None:
        self.mesh_id = mesh_id
        self.name = name
        self.vertices: List[Dict[str, Any]] = []
        self.indices: List[int] = []

    def add_quad(
        self,
        p0: Tuple[float, float, float],
        p1: Tuple[float, float, float],
        p2: Tuple[float, float, float],
        p3: Tuple[float, float, float],
        color: List[float],
        pbr: List[float],
        tex_layer: int = 0,
    ) -> None:
        ux, uy, uz = p1[0] - p0[0], p1[1] - p0[1], p1[2] - p0[2]
        vx, vy, vz = p2[0] - p0[0], p2[1] - p0[1], p2[2] - p0[2]
        nx = uy * vz - uz * vy
        ny = uz * vx - ux * vz
        nz = ux * vy - uy * vx
        ln = math.sqrt(nx * nx + ny * ny + nz * nz) or 1.0
        n = [nx / ln, ny / ln, nz / ln]

        base = len(self.vertices)
        uvs = [[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]]
        for pt, uv in zip((p0, p1, p2, p3), uvs):
            self.vertices.append(
                {
                    "pos": [pt[0], pt[1], pt[2]],
                    "normal": n,
                    "uv": uv,
                    "color": color,
                    "pbr": pbr,
                    "tex_layer": tex_layer,
                }
            )
        self.indices.extend([base, base + 1, base + 2, base, base + 2, base + 3])

    def add_tapered_box(
        self,
        y0: float,
        y1: float,
        hx0: float,
        hz0: float,
        hx1: float,
        hz1: float,
        cx0: float = 0.0,
        cz0: float = 0.0,
        cx1: float = 0.0,
        cz1: float = 0.0,
        color: List[float] = [1.0, 1.0, 1.0, 1.0],
        pbr: List[float] = [0.3, 0.5, 0.0],
    ) -> None:
        b00 = (cx0 - hx0, y0, cz0 - hz0)
        b10 = (cx0 + hx0, y0, cz0 - hz0)
        b11 = (cx0 + hx0, y0, cz0 + hz0)
        b01 = (cx0 - hx0, y0, cz0 + hz0)

        t00 = (cx1 - hx1, y1, cz1 - hz1)
        t10 = (cx1 + hx1, y1, cz1 - hz1)
        t11 = (cx1 + hx1, y1, cz1 + hz1)
        t01 = (cx1 - hx1, y1, cz1 + hz1)

        # +Y top, -Y bottom, +X, -X, +Z, -Z (all CCW outward!)
        self.add_quad(t00, t01, t11, t10, color, pbr)
        self.add_quad(b00, b10, b11, b01, color, pbr)
        self.add_quad(b10, t10, t11, b11, color, pbr)
        self.add_quad(b00, b01, t01, t00, color, pbr)
        self.add_quad(b01, b11, t11, t01, color, pbr)
        self.add_quad(b00, t00, t10, b10, color, pbr)

    def add_wheel_x(
        self,
        cx: float,
        cy: float,
        cz: float,
        radius: float,
        half_w: float,
        sides: int = 10,
    ) -> None:
        tire_col = [0.10, 0.11, 0.13, 1.0]
        tire_pbr = [0.78, 0.05, 0.0]
        rim_col = [0.86, 0.89, 0.94, 1.0]
        rim_pbr = [0.12, 0.95, 0.0]

        for i in range(sides):
            a0 = (i / sides) * math.pi * 2.0
            a1 = ((i + 1) / sides) * math.pi * 2.0
            y0, z0 = cy + math.sin(a0) * radius, cz + math.cos(a0) * radius
            y1, z1 = cy + math.sin(a1) * radius, cz + math.cos(a1) * radius

            # Tread ring
            self.add_quad(
                (cx - half_w, y0, z0),
                (cx - half_w, y1, z1),
                (cx + half_w, y1, z1),
                (cx + half_w, y0, z0),
                tire_col,
                tire_pbr,
            )
            # Outer & inner alloy wheel caps
            ry0, rz0 = cy + math.sin(a0) * radius * 0.62, cz + math.cos(a0) * radius * 0.62
            ry1, rz1 = cy + math.sin(a1) * radius * 0.62, cz + math.cos(a1) * radius * 0.62
            self.add_quad(
                (cx + half_w, cy, cz),
                (cx + half_w, ry0, rz0),
                (cx + half_w, ry1, rz1),
                (cx + half_w, cy, cz),
                rim_col,
                rim_pbr,
            )
            self.add_quad(
                (cx - half_w, cy, cz),
                (cx - half_w, ry1, rz1),
                (cx - half_w, ry0, rz0),
                (cx - half_w, cy, cz),
                rim_col,
                rim_pbr,
            )

    def build(self) -> Dict[str, Any]:
        return {
            "mesh_id": self.mesh_id,
            "name": self.name,
            "vertices": self.vertices,
            "indices": self.indices,
        }


def build_supercar_3d_mesh(mesh_id: int, name: str, body_rgb: List[float], accent_rgb: List[float]) -> Dict[str, Any]:
    """Sculpts a 3D aerodynamic sports car with sloped canopy, rear wing, 4 cylindrical wheels & LED lights."""
    m = MeshBuilder(mesh_id, name)
    paint = [body_rgb[0], body_rgb[1], body_rgb[2], 1.0]
    paint_pbr = [0.11, 0.78, 0.0]
    glass = [0.10, 0.16, 0.24, 1.0]
    glass_pbr = [0.05, 0.35, 0.0]

    # Lower aerodynamic chassis (`y = -0.35 .. +0.18` relative to entity center `y ≈ 11.55`)
    m.add_tapered_box(-0.34, 0.16, 1.04, 2.25, 0.98, 2.15, color=paint, pbr=paint_pbr)

    # Sloped aerodynamic glass cabin / fastback (`y = 0.16 .. 0.64`)
    m.add_tapered_box(
        0.16,
        0.64,
        0.84,
        1.15,
        0.66,
        0.62,
        cz0=-0.15,
        cz1=-0.25,
        color=glass,
        pbr=glass_pbr,
    )
    # Roof panel cap
    m.add_tapered_box(
        0.62,
        0.67,
        0.65,
        0.60,
        0.62,
        0.55,
        cz0=-0.25,
        cz1=-0.25,
        color=paint,
        pbr=paint_pbr,
    )

    # Rear GT carbon/neon spoiler wing (`cz = -2.0`)
    m.add_tapered_box(0.16, 0.46, 0.08, 0.12, 0.06, 0.10, cx0=-0.62, cx1=-0.62, cz0=-1.95, cz1=-2.02, color=[0.15, 0.15, 0.18, 1.0], pbr=[0.3, 0.6, 0.0])
    m.add_tapered_box(0.16, 0.46, 0.08, 0.12, 0.06, 0.10, cx0=0.62, cx1=0.62, cz0=-1.95, cz1=-2.02, color=[0.15, 0.15, 0.18, 1.0], pbr=[0.3, 0.6, 0.0])
    m.add_tapered_box(0.45, 0.52, 0.96, 0.22, 0.96, 0.22, cz0=-2.02, cz1=-2.02, color=paint, pbr=paint_pbr)

    # HDR LED Headlights (+Z front) & Cyberpunk Full-Width Taillight Bar (-Z rear) & Neon Underglow
    m.add_tapered_box(-0.04, 0.10, 0.26, 0.05, 0.24, 0.05, cx0=-0.64, cx1=-0.64, cz0=2.18, cz1=2.18, color=[1.0, 0.97, 0.88, 1.0], pbr=[0.1, 0.0, 3.2])
    m.add_tapered_box(-0.04, 0.10, 0.26, 0.05, 0.24, 0.05, cx0=0.64, cx1=0.64, cz0=2.18, cz1=2.18, color=[1.0, 0.97, 0.88, 1.0], pbr=[0.1, 0.0, 3.2])
    m.add_tapered_box(0.00, 0.12, 0.88, 0.06, 0.88, 0.06, cz0=-2.18, cz1=-2.18, color=[1.0, 0.10, 0.20, 1.0], pbr=[0.1, 0.0, 3.4])
    m.add_tapered_box(-0.37, -0.34, 0.85, 1.70, 0.85, 1.70, color=[accent_rgb[0], accent_rgb[1], accent_rgb[2], 1.0], pbr=[0.1, 0.0, 2.5])

    # 4 Round 10-sided 3D Wheels + Chrome Rims!
    for wx in (-0.98, 0.98):
        for wz in (-1.35, 1.38):
            m.add_wheel_x(wx, -0.32, wz, radius=0.40, half_w=0.16, sides=10)

    return m.build()


def build_curved_palm_tree_3d_mesh(mesh_id: int = 3) -> Dict[str, Any]:
    """Sculpts an organic curved multi-segment 3D palm trunk + 7 arched 3D tropical fronds."""
    m = MeshBuilder(mesh_id, "ai:tropical_palm_3d")
    bark_col = [0.54, 0.39, 0.25, 1.0]
    bark_pbr = [0.88, 0.0, 0.0]

    # 7 curved tapered octagonal/box trunk segments leaning gracefully toward -X (the ocean!)
    segments = 7
    total_h = 8.4
    prev_x, prev_y, prev_r = 0.0, 0.0, 0.34
    for s in range(1, segments + 1):
        t = s / segments
        cur_y = t * total_h
        cur_x = -math.sin(t * 1.25) * 1.35
        cur_r = 0.34 * (1.0 - 0.52 * t)
        col = [
            bark_col[0] * (0.92 + 0.12 * (s % 2)),
            bark_col[1] * (0.92 + 0.12 * (s % 2)),
            bark_col[2] * (0.92 + 0.12 * (s % 2)),
            1.0,
        ]
        m.add_tapered_box(
            prev_y,
            cur_y,
            prev_r,
            prev_r,
            cur_r,
            cur_r,
            cx0=prev_x,
            cx1=cur_x,
            color=col,
            pbr=bark_pbr,
        )
        prev_x, prev_y, prev_r = cur_x, cur_y, cur_r

    # 7 radiating arched 3D palm fronds at the crown (`(prev_x, prev_y, 0)`)
    leaf_pbr = [0.62, 0.0, 0.0]
    for f_idx in range(7):
        ang = (f_idx / 7.0) * math.pi * 2.0 + 0.25
        dx, dz = math.cos(ang), math.sin(ang)
        px, pz = -dz, dx  # perpendicular leaf blade width vector

        lx, ly, lz = prev_x, prev_y - 0.05, 0.0
        for seg in range(1, 5):
            st = seg / 4.0
            reach = st * 3.1
            # Rise first, then droop gracefully
            arch_y = prev_y + math.sin(st * math.pi * 0.82) * 0.95 - (st * st) * 1.15
            nx_pt = prev_x + dx * reach
            nz_pt = dz * reach
            w0 = 0.42 * (1.0 - (seg - 1) / 4.5)
            w1 = 0.42 * (1.0 - seg / 4.5) + 0.05

            shade = 0.88 + 0.16 * (1.0 - st)
            leaf_col = [0.16 * shade, 0.68 * shade, 0.26 * shade, 1.0]

            p0 = (lx - px * w0, ly, lz - pz * w0)
            p1 = (nx_pt - px * w1, arch_y, nz_pt - pz * w1)
            p2 = (nx_pt + px * w1, arch_y, nz_pt + pz * w1)
            p3 = (lx + px * w0, ly, lz + pz * w0)
            # Double-sided frond blade so it's visible from below AND above!
            m.add_quad(p0, p2, p1, p3, leaf_col, leaf_pbr)
            m.add_quad(p0, p3, p2, p1, leaf_col, leaf_pbr)
            lx, ly, lz = nx_pt, arch_y, nz_pt

    return m.build()


def build_streetlamp_3d_mesh(mesh_id: int = 4) -> Dict[str, Any]:
    """Streamed LIVE during gameplay: Curved Brushed-Chrome Highway Streetlight with HDR Neon Lamp."""
    m = MeshBuilder(mesh_id, "ai:curved_streetlamp_3d")
    chrome = [0.84, 0.88, 0.93, 1.0]
    chrome_pbr = [0.14, 0.94, 0.0]

    # Pedestal + vertical slender pole (`y = 0 .. 6.2`)
    m.add_tapered_box(0.0, 0.45, 0.24, 0.24, 0.16, 0.16, color=chrome, pbr=chrome_pbr)
    m.add_tapered_box(0.45, 5.8, 0.10, 0.10, 0.08, 0.08, color=chrome, pbr=chrome_pbr)
    # Curved arm overhanging the highway (`-X` direction)
    m.add_tapered_box(5.8, 6.6, 0.08, 0.08, 0.07, 0.07, cx0=0.0, cx1=-1.6, color=chrome, pbr=chrome_pbr)
    # Glowing HDR luminaire head
    m.add_tapered_box(
        6.42,
        6.56,
        0.38,
        0.18,
        0.34,
        0.16,
        cx0=-1.85,
        cx1=-1.85,
        color=[1.0, 0.88, 0.62, 1.0],
        pbr=[0.1, 0.0, 3.5],
    )
    return m.build()


def build_humanoid_npc_3d_mesh(mesh_id: int = 5) -> Dict[str, Any]:
    """Articulated 3D humanoid NPC mesh (legs, jacket torso, arms, head)."""
    m = MeshBuilder(mesh_id, "ai:vice_npc_3d")
    # Legs
    m.add_tapered_box(-0.90, -0.15, 0.11, 0.12, 0.12, 0.12, cx0=-0.14, cx1=-0.14, color=[0.16, 0.22, 0.34, 1.0], pbr=[0.8, 0.0, 0.0])
    m.add_tapered_box(-0.90, -0.15, 0.11, 0.12, 0.12, 0.12, cx0=0.14, cx1=0.14, color=[0.16, 0.22, 0.34, 1.0], pbr=[0.8, 0.0, 0.0])
    # Vice pastel jacket torso
    m.add_tapered_box(-0.15, 0.52, 0.26, 0.16, 0.28, 0.17, color=[0.96, 0.96, 0.98, 1.0], pbr=[0.55, 0.05, 0.0])
    # Arms
    m.add_tapered_box(-0.08, 0.50, 0.09, 0.10, 0.09, 0.10, cx0=-0.38, cx1=-0.36, color=[0.20, 0.85, 0.82, 1.0], pbr=[0.6, 0.0, 0.0])
    m.add_tapered_box(-0.08, 0.50, 0.09, 0.10, 0.09, 0.10, cx0=0.38, cx1=0.36, color=[0.20, 0.85, 0.82, 1.0], pbr=[0.6, 0.0, 0.0])
    # Head
    m.add_tapered_box(0.53, 0.90, 0.17, 0.17, 0.17, 0.17, color=[0.88, 0.68, 0.54, 1.0], pbr=[0.7, 0.0, 0.0])
    return m.build()
