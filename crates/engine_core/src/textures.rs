//! CPU-side mirror of the GPU `Texture2dArray` (`128` layers of `64x64` RGBA8).
//!
//! Two ways Vanilla+ textures work:
//! 1. **Built-in Clean-Room Classic 16x16 Voxel Pixel Art** (no copyrighted Mojang PNGs bundled):
//!    high-contrast cellular Voronoi cobblestone, multi-tone pebble dirt, lush grass block with
//!    shaded hanging grass tufts, wood-grained oak planks, rugged bark & growth rings, cellular
//!    dark-gap leaves, terracotta bricks, diamond ore, crystal glowstone, and corner-glint glass.
//! 2. **Native Minecraft Resource Pack Loader** (`load_minecraft_resource_pack_dir`):
//!    drop any standard `assets/minecraft/textures/block/` folder (from your licensed Minecraft
//!    client or any community 16x16/32x32/64x64 resource pack) into `resource_packs/default/` or
//!    pass `--resource-pack <dir>`, and the engine loads the real `.png` files automatically
//!    (including biome green tinting for grayscale `grass_block_top.png` & `oak_leaves.png`!).

use neurocraft_protocol::{
    TEX_ARRAY_LAYERS, TEX_LAYER_BYTES, TEX_LAYER_SIZE, TextureLayerUpload, base64_decode,
};
use std::collections::HashSet;
use std::path::{Path, PathBuf};

pub struct TextureBank {
    layers: Vec<[u8; TEX_LAYER_BYTES]>,
    dirty_layers: HashSet<u16>,
}

impl Default for TextureBank {
    fn default() -> Self {
        Self::with_vanilla_plus_defaults()
    }
}

impl TextureBank {
    pub fn with_vanilla_plus_defaults() -> Self {
        let mut bank = Self {
            layers: vec![[255u8; TEX_LAYER_BYTES]; TEX_ARRAY_LAYERS],
            dirty_layers: HashSet::new(),
        };

        // Layer 0: pure white (untextured vertex color passthrough)
        bank.set_pixel_art_16(0, |_, _, _| [255, 255, 255, 255]);

        // Layer 1: Classic Irregular Cellular Cobblestone (12 toroidal Voronoi boulders with 3D bevels)
        let cobble_seeds: [(f32, f32, i32); 12] = [
            (2.2, 2.1, 6),
            (7.4, 1.8, -5),
            (12.6, 2.5, 8),
            (4.6, 6.2, -4),
            (9.8, 5.7, 10),
            (14.5, 6.8, -7),
            (1.7, 10.3, -6),
            (6.8, 10.6, 7),
            (11.6, 10.1, -3),
            (3.4, 14.4, 9),
            (8.7, 14.2, -8),
            (13.8, 14.1, 4),
        ];
        bank.set_pixel_art_16(1, |x, y, h| {
            let px = x as f32 + 0.5;
            let py = y as f32 + 0.5;
            let mut d1 = 999.0f32;
            let mut d2 = 999.0f32;
            let mut best_dx = 0.0f32;
            let mut best_dy = 0.0f32;
            let mut tone = 0i32;

            for &(sx, sy, st) in &cobble_seeds {
                let mut dx = px - sx;
                let mut dy = py - sy;
                if dx > 8.0 {
                    dx -= 16.0;
                } else if dx < -8.0 {
                    dx += 16.0;
                }
                if dy > 8.0 {
                    dy -= 16.0;
                } else if dy < -8.0 {
                    dy += 16.0;
                }
                let dist = (dx * dx + dy * dy).sqrt();
                if dist < d1 {
                    d2 = d1;
                    d1 = dist;
                    best_dx = dx;
                    best_dy = dy;
                    tone = st;
                } else if dist < d2 {
                    d2 = dist;
                }
            }

            let noise = ((h % 13) as i32) - 6;
            let c = if d2 - d1 < 0.82 {
                // Dark crevice mortar between stones
                56 + noise / 2
            } else if best_dy < -0.55 && best_dx < 0.8 {
                // Top-left stone highlight pixel
                162 + tone + noise / 2
            } else if best_dy > 0.75 || best_dx > 1.1 {
                // Bottom-right stone shadow pixel
                96 + tone + noise / 2
            } else {
                128 + tone + noise
            }
            .clamp(44, 184) as u8;
            [c, c, c, 255]
        });

        // Layer 2: Multi-Tone Clumpy Dirt with Small Gray-Tan Pebbles
        let dirt_px = |x: usize, y: usize, h: u32| -> [u8; 4] {
            let clump = (((x * 5 + y * 3) ^ (h as usize & 7)) % 7) as i32;
            if (x == 3 && y == 5) || (x == 11 && y == 3) || (x == 7 && y == 12) || (x == 13 && y == 10)
            {
                // Light stone pebble pixel
                [152, 138, 124, 255]
            } else if (x == 4 && y == 5) || (x == 11 && y == 4) || (x == 8 && y == 12) {
                // Pebble shadow pixel
                [92, 74, 58, 255]
            } else {
                let delta = match clump {
                    0 | 1 => -20, // dark moist earth pixel
                    2 => 18,      // dry light soil pixel
                    3 => 10,
                    4 => -10,
                    _ => 0,
                } + ((h % 11) as i32 - 5);
                [
                    (134 + delta).clamp(84, 172) as u8,
                    (96 + (delta * 3) / 4).clamp(56, 126) as u8,
                    (67 + delta / 2).clamp(38, 94) as u8,
                    255,
                ]
            }
        };
        bank.set_pixel_art_16(2, dirt_px);

        // Layer 3: Crisp Classic Grass Block Top (distinct blade tufts & rich pixel contrast)
        let grass_px = |x: usize, y: usize, h: u32| -> [u8; 4] {
            let blade = ((x * 7 + y * 13 + (h as usize & 15)) % 9) as i32;
            let delta = match blade {
                0 | 1 => -24, // deep emerald blade shadow
                2 | 3 => 22,  // bright sunlit grass tip
                4 => 12,
                5 => -12,
                _ => 0,
            } + ((h % 9) as i32 - 4);
            [
                (89 + delta / 2).clamp(52, 124) as u8,
                (168 + delta).clamp(118, 206) as u8,
                (62 + delta / 3).clamp(36, 92) as u8,
                255,
            ]
        };
        bank.set_pixel_art_16(3, grass_px);

        // Layer 4: Authentic Grass Block Side (jagged hanging grass blades + 1px dirt shadow + pebble dirt)
        const GRASS_HANG: [usize; 16] = [4, 3, 5, 6, 3, 2, 4, 5, 3, 4, 6, 4, 2, 3, 5, 4];
        bank.set_pixel_art_16(4, |x, y, h| {
            let hang = GRASS_HANG[x];
            if y < hang {
                let mut g = grass_px(x, y, h);
                if y + 1 == hang {
                    // Slight bottom-tip shade on hanging grass tuft
                    g[0] = g[0].saturating_sub(10);
                    g[1] = g[1].saturating_sub(16);
                    g[2] = g[2].saturating_sub(8);
                }
                g
            } else if y == hang {
                // Crisp 1-pixel dark dirt shadow right under the grass overhang!
                let mut d = dirt_px(x, y, h);
                d[0] = (d[0] as u16 * 72 / 100) as u8;
                d[1] = (d[1] as u16 * 72 / 100) as u8;
                d[2] = (d[2] as u16 * 72 / 100) as u8;
                d
            } else {
                dirt_px(x, y, h)
            }
        });

        // Layer 5: Multi-Tone Rippled Sand
        bank.set_pixel_art_16(5, |x, y, h| {
            let ripple = match (x + y * 2 + (y / 4)) % 7 {
                0 => 16,
                1 => 8,
                4 => -14,
                5 => -8,
                _ => 0,
            };
            let n = ((h % 13) as i32 - 6) + ripple;
            [
                (219 + n).clamp(184, 244) as u8,
                (203 + n).clamp(166, 232) as u8,
                (154 + (n * 3) / 4).clamp(120, 184) as u8,
                255,
            ]
        });

        // Layer 6: Classic Banded Pixel Water
        bank.set_pixel_art_16(6, |x, y, h| {
            let wave = (x + (y % 4) * 3 + (y / 4) * 5) % 8;
            let n = (h % 11) as i32 - 5;
            if wave == 0 && y % 2 == 0 {
                // Bright water crest streak
                [
                    (74 + n).clamp(50, 105) as u8,
                    (158 + n).clamp(130, 185) as u8,
                    (238 + n).clamp(210, 255) as u8,
                    225,
                ]
            } else if wave == 4 {
                // Deep cobalt trough
                [
                    (24 + n / 2).clamp(14, 42) as u8,
                    (88 + n).clamp(68, 112) as u8,
                    (182 + n).clamp(158, 204) as u8,
                    225,
                ]
            } else {
                [
                    (40 + n / 2).clamp(24, 62) as u8,
                    (118 + n).clamp(95, 142) as u8,
                    (212 + n).clamp(188, 232) as u8,
                    225,
                ]
            }
        });

        // Layer 7: Stratified Smooth Stone / Deepslate (horizontal natural rock strata)
        bank.set_pixel_art_16(7, |x, y, h| {
            let stratum = match (y * 3 + (x / 4)) % 6 {
                0 => -16,
                1 => 12,
                3 => -9,
                4 => 8,
                _ => 0,
            };
            let c = (124 + stratum + ((h % 11) as i32 - 5)).clamp(88, 156) as u8;
            [c, c, (c as i32 + 2).min(255) as u8, 255]
        });

        // Layer 8: Gold Block (beveled metallic pixel ingot sheen)
        bank.set_pixel_art_16(8, |x, y, h| {
            let border_dark = x == 15 || y == 15;
            let border_light = x == 0 || y == 0;
            let diag_sheen = ((x + y) as i32 - 14).abs() <= 2;
            let n = (h % 11) as i32 - 5;
            let delta = if border_dark {
                -38
            } else if border_light || diag_sheen {
                24
            } else {
                n
            };
            [
                (244 + delta).clamp(178, 255) as u8,
                (204 + delta).clamp(136, 245) as u8,
                (56 + delta / 2).clamp(24, 112) as u8,
                255,
            ]
        });

        // Layer 9: Smooth Polished Stone Slab (clean 1px outer frame + inner stone grain)
        bank.set_pixel_art_16(9, |x, y, h| {
            let edge_hi = x == 0 || y == 0;
            let edge_lo = x == 15 || y == 15 || y == 7;
            let n = (h % 13) as i32 - 6;
            let c = if edge_lo {
                118 + n / 2
            } else if edge_hi {
                186 + n / 2
            } else {
                158 + n
            }
            .clamp(98, 204) as u8;
            [c, c, c, 255]
        });

        // Layer 10: Classic Framed Pixel Glass (1px border + crisp diagonal corner shine streaks)
        bank.set_pixel_art_16(10, |x, y, _h| {
            let outer = x == 0 || x == 15 || y == 0 || y == 15;
            let inner_shadow = (x == 1 && y >= 1) && (x == 1 && y == 15);
            let streak1 = (x + y == 5) && (2..=4).contains(&x);
            let streak2 = (x + y == 7) && (2..=5).contains(&x);
            let streak3 = (x + y == 23) && (10..=12).contains(&x);
            if outer {
                [172, 218, 236, 255]
            } else if inner_shadow {
                [112, 162, 188, 255]
            } else if streak1 || streak2 || streak3 {
                [235, 250, 255, 255]
            } else {
                [118, 172, 205, 215]
            }
        });

        // Layer 11: Magenta Sea-Lantern / Redstone-Style Pixel Lamp
        bank.set_pixel_art_16(11, |x, y, _h| {
            let d = (x as i32 - 7).abs().max((y as i32 - 7).abs());
            if d >= 7 {
                [112, 24, 78, 255]
            } else if d == 6 {
                [186, 46, 134, 255]
            } else if d <= 2 {
                [255, 210, 242, 255]
            } else {
                [255, 86, 196, 255]
            }
        });

        // Layer 12: Prismarine / Sea-Lantern Cyan Lamp
        bank.set_pixel_art_16(12, |x, y, _h| {
            let d = (x as i32 - 7).abs().max((y as i32 - 7).abs());
            if d >= 7 {
                [42, 108, 112, 255]
            } else if d == 6 {
                [76, 168, 172, 255]
            } else if d <= 2 {
                [232, 255, 252, 255]
            } else {
                [148, 236, 232, 255]
            }
        });

        // Layer 13: Iron Block (classic horizontal brushed metal lines + beveled border)
        bank.set_pixel_art_16(13, |x, y, h| {
            let border_lo = x == 15 || y == 15;
            let border_hi = x == 0 || y == 0;
            let groove = y % 4 == 2 && (2..=13).contains(&x);
            let n = (h % 9) as i32 - 4;
            let c = if border_lo {
                156
            } else if border_hi {
                238
            } else if groove {
                188 + n
            } else {
                214 + n
            }
            .clamp(140, 248) as u8;
            [c, c, (c as i32 + 3).min(255) as u8, 255]
        });

        // Layer 14: Rugged Oak Log Bark (deep dark vertical fissures + medium/light bark ridges)
        bank.set_pixel_art_16(14, |x, y, h| {
            let wave_x = (x + (y / 5) + ((h as usize) & 1)) % 16;
            let band = match wave_x % 4 {
                0 => -28, // deep bark fissure
                1 => 14,  // lit bark ridge
                2 => 4,
                _ => -10,
            };
            let n = ((h % 13) as i32 - 6) + band;
            [
                (108 + n).clamp(54, 146) as u8,
                (84 + (n * 4) / 5).clamp(40, 116) as u8,
                (50 + n / 2).clamp(24, 74) as u8,
                255,
            ]
        });

        // Layer 15: Oak Log Top (2px outer bark rim + distinct concentric heartwood rings)
        bank.set_pixel_art_16(15, |x, y, h| {
            let dx = (x as i32 - 7).abs().max((y as i32 - 8).abs());
            let n = (h % 9) as i32 - 4;
            if dx >= 7 {
                [
                    (104 + n).clamp(64, 132) as u8,
                    (80 + n).clamp(48, 104) as u8,
                    (48 + n / 2).clamp(26, 68) as u8,
                    255,
                ]
            } else if dx % 2 == 1 {
                [
                    (156 + n).clamp(130, 178) as u8,
                    (124 + n).clamp(100, 144) as u8,
                    (74 + n / 2).clamp(58, 92) as u8,
                    255,
                ]
            } else {
                [
                    (186 + n).clamp(162, 208) as u8,
                    (150 + n).clamp(128, 172) as u8,
                    (94 + n / 2).clamp(76, 112) as u8,
                    255,
                ]
            }
        });

        // Layer 16: Cellular Oak Leaves (high-contrast leaf clusters + deep dark-forest gaps!)
        bank.set_pixel_art_16(16, |x, y, h| {
            let pattern = (x * 3 + y * 5 + ((h as usize) & 3)) % 7;
            if pattern == 0 || (x % 4 == 1 && y % 4 == 2) {
                // Deep dark interior leaf shadow gap — essential for authentic MC foliage look!
                [24, 58, 20, 255]
            } else if pattern == 1 || pattern == 2 {
                // Bright sunlit leaf cluster pixel
                let n = (h % 11) as i32 - 5;
                [
                    (78 + n / 2).clamp(56, 104) as u8,
                    (168 + n).clamp(142, 194) as u8,
                    (54 + n / 2).clamp(36, 78) as u8,
                    255,
                ]
            } else {
                // Mid-green leaf cluster
                let n = (h % 13) as i32 - 6;
                [
                    (54 + n / 2).clamp(38, 78) as u8,
                    (134 + n).clamp(108, 158) as u8,
                    (40 + n / 2).clamp(26, 62) as u8,
                    255,
                ]
            }
        });

        // Layer 17: Classic Crystal Glowstone (bright golden-white shards + dark brown crevices)
        bank.set_pixel_art_16(17, |x, y, h| {
            let cell = ((x * 5 + y * 7) ^ ((h as usize) & 7)) % 8;
            match cell {
                0 | 1 => [114, 72, 32, 255],   // dark brown matrix crevice
                2 | 3 => [186, 128, 56, 255],  // warm amber crystal rim
                4 | 5 => [242, 198, 102, 255], // bright gold crystal
                _ => [255, 246, 182, 255],     // glowing white-yellow core!
            }
        });

        // Layer 18: Classic 4-Board Oak Planks (wood grain streaks, top highlight & dark plank seams)
        const PLANK_JOINTS: [usize; 4] = [7, 14, 4, 11];
        bank.set_pixel_art_16(18, |x, y, h| {
            let row = y / 4;
            let py = y % 4;
            let is_bottom_seam = py == 3;
            let is_top_edge = py == 0;
            let is_joint = x == PLANK_JOINTS[row];

            if is_bottom_seam || is_joint {
                [106, 78, 45, 255]
            } else {
                let streak = (((x / 3 + row * 2) % 3) as i32 - 1) * 9;
                let edge_boost = if is_top_edge { 11 } else { 0 };
                let n = ((h % 9) as i32 - 4) + streak + edge_boost;
                [
                    (174 + n).clamp(136, 206) as u8,
                    (140 + (n * 4) / 5).clamp(108, 170) as u8,
                    (86 + n / 2).clamp(62, 112) as u8,
                    255,
                ]
            }
        });

        // Layer 19: Classic Terracotta Red Bricks (4 courses of staggered bricks + light grey mortar)
        bank.set_pixel_art_16(19, |x, y, h| {
            let row = y / 4;
            let mortar_h = y % 4 == 3;
            let brick_offset = if row % 2 == 0 { 0 } else { 4 };
            let mortar_v = (x + brick_offset) % 8 == 7;
            if mortar_h || mortar_v {
                let m = (188 + (h % 11) as i32 - 5) as u8;
                [m, (m - 3), (m - 8), 255]
            } else {
                let brick_id = ((x + brick_offset) / 8) + row * 3;
                let brick_tone = ((brick_id * 17) % 18) as i32 - 9;
                let n = ((h % 11) as i32 - 5) + brick_tone;
                [
                    (164 + n).clamp(128, 194) as u8,
                    (86 + n / 2).clamp(62, 110) as u8,
                    (68 + n / 2).clamp(48, 90) as u8,
                    255,
                ]
            }
        });

        // Auto-discover any `.zip` or unpacked Minecraft resource pack in `resource_packs/` or `/home/antigravity/upload/`!
        if let Some(auto_pack) = discover_local_resource_pack() {
            let loaded = bank.load_minecraft_resource_pack(&auto_pack);
            if loaded > 0 {
                log::info!(
                    "Auto-loaded {} textures from Minecraft resource pack '{}'",
                    loaded,
                    auto_pack.display()
                );
            }
        }

        for i in 0..=19u16 {
            bank.dirty_layers.insert(i);
        }
        bank
    }

    /// Backwards-compatible alias that accepts either a `.zip` file (`default-minecraft-rp-1.16.5.zip`)
    /// or an unpacked resource-pack folder.
    pub fn load_minecraft_resource_pack_dir(&mut self, path: &Path) -> usize {
        self.load_minecraft_resource_pack(path)
    }

    /// Loads a standard Minecraft resource pack from either:
    /// - a `.zip` archive (e.g. `default-minecraft-rp-1.16.5.zip` containing `pack.mcmeta` and `assets/`), or
    /// - an unpacked directory (`assets/minecraft/textures/block/*.png`).
    ///
    /// Includes full Minecraft 1.16.5 `grass_block_side.png` + `grass_block_side_overlay.png` biome compositing!
    pub fn load_minecraft_resource_pack(&mut self, path: &Path) -> usize {
        if path.is_file() {
            match std::fs::read(path) {
                Ok(bytes) => return self.load_minecraft_resource_pack_zip_bytes(&bytes, path),
                Err(e) => {
                    log::warn!("Could not read resource pack zip '{}': {}", path.display(), e);
                    return 0;
                }
            }
        }

        if !path.exists() {
            return 0;
        }

        if let Ok(mcmeta) = std::fs::read_to_string(path.join("pack.mcmeta")) {
            log_pack_mcmeta(&mcmeta, path);
        }

        let block_dir: PathBuf = {
            let nested = path.join("assets/minecraft/textures/block");
            if nested.exists() {
                nested
            } else {
                let legacy = path.join("assets/minecraft/textures/blocks");
                if legacy.exists() {
                    legacy
                } else {
                    path.to_path_buf()
                }
            }
        };

        self.apply_pack_lookup(|filename| std::fs::read(block_dir.join(filename)).ok())
    }

    pub fn load_minecraft_resource_pack_zip_bytes(&mut self, zip_bytes: &[u8], label: &Path) -> usize {
        let entries = match extract_zip_entries(zip_bytes) {
            Ok(map) => map,
            Err(e) => {
                log::warn!("Invalid ZIP resource pack '{}': {}", label.display(), e);
                return 0;
            }
        };

        for (k, v) in &entries {
            if k.ends_with("pack.mcmeta") {
                if let Ok(txt) = std::str::from_utf8(v) {
                    log_pack_mcmeta(txt, label);
                }
                break;
            }
        }

        self.apply_pack_lookup(|filename| {
            let suffix_116 = format!("assets/minecraft/textures/block/{}", filename);
            let suffix_112 = format!("assets/minecraft/textures/blocks/{}", filename);
            if let Some(b) = entries.get(&suffix_116) {
                return Some(b.clone());
            }
            if let Some(b) = entries.get(&suffix_112) {
                return Some(b.clone());
            }
            // Handle trimmed block-only zips (`block/cobblestone.png` or flat `cobblestone.png`)
            let slash_file = format!("/{}", filename);
            entries
                .iter()
                .find(|(k, _)| k.ends_with(&slash_file) || *k == filename)
                .map(|(_, v)| v.clone())
        })
    }

    fn apply_pack_lookup(&mut self, mut fetch_png: impl FnMut(&str) -> Option<Vec<u8>>) -> usize {
        const GRASS_TINT: [f32; 3] = [0.48, 0.82, 0.34];
        const FOLIAGE_TINT: [f32; 3] = [0.38, 0.76, 0.26];
        const WATER_TINT: [f32; 3] = [0.25, 0.56, 0.94];

        let mappings: &[(u16, &[&str], Option<[f32; 3]>)] = &[
            (1, &["cobblestone.png"], None),
            (2, &["dirt.png"], None),
            (3, &["grass_block_top.png", "grass_top.png"], Some(GRASS_TINT)),
            (4, &["grass_block_side.png", "grass_side.png"], None),
            (5, &["sand.png"], None),
            (6, &["water_still.png"], Some(WATER_TINT)),
            (7, &["stone.png"], None),
            (8, &["gold_block.png"], None),
            (9, &["smooth_stone.png", "stone_slab_top.png"], None),
            (10, &["glass.png"], None),
            (12, &["sea_lantern.png"], None),
            (13, &["iron_block.png"], None),
            (14, &["oak_log.png", "log_oak.png"], None),
            (15, &["oak_log_top.png", "log_oak_top.png"], None),
            (16, &["oak_leaves.png", "leaves_oak.png"], Some(FOLIAGE_TINT)),
            (17, &["glowstone.png"], None),
            (18, &["oak_planks.png", "planks_oak.png"], None),
            (19, &["bricks.png", "brick.png"], None),
        ];

        let mut count = 0usize;
        for &(layer_id, names, tint) in mappings {
            for name in names {
                if let Some(png_bytes) = fetch_png(name) {
                    if self.load_png_bytes_into_layer(layer_id, &png_bytes, tint).is_ok() {
                        count += 1;
                        break;
                    }
                }
            }
        }

        // Minecraft 1.16.5 two-layer Grass Block Side compositing:
        // Blend biome-tinted `grass_block_side_overlay.png` on top of `grass_block_side.png`!
        if let Some(overlay_bytes) =
            fetch_png("grass_block_side_overlay.png").or_else(|| fetch_png("grass_side_overlay.png"))
        {
            let _ = self.composite_overlay_png_onto_layer(4, &overlay_bytes, GRASS_TINT);
        }

        count
    }

    fn load_png_bytes_into_layer(
        &mut self,
        layer_id: u16,
        png_bytes: &[u8],
        biome_tint: Option<[f32; 3]>,
    ) -> Result<(), String> {
        let img = image::load_from_memory(png_bytes)
            .map_err(|e| format!("PNG decode error: {}", e))?
            .to_rgba8();
        let w = img.width().max(1);
        let h = img.height().min(w).max(1);

        let dst = &mut self.layers[layer_id as usize];
        for y in 0..TEX_LAYER_SIZE {
            let sy = ((y as u32) * h / (TEX_LAYER_SIZE as u32)).min(h - 1);
            for x in 0..TEX_LAYER_SIZE {
                let sx = ((x as u32) * w / (TEX_LAYER_SIZE as u32)).min(w - 1);
                let mut px = img.get_pixel(sx, sy).0;

                if let Some(t) = biome_tint {
                    let max_diff = px[0].abs_diff(px[1]).max(px[1].abs_diff(px[2]));
                    if max_diff <= 14 {
                        px[0] = ((px[0] as f32) * t[0]).clamp(0.0, 255.0) as u8;
                        px[1] = ((px[1] as f32) * t[1]).clamp(0.0, 255.0) as u8;
                        px[2] = ((px[2] as f32) * t[2]).clamp(0.0, 255.0) as u8;
                    }
                }
                if px[3] < 32 {
                    px = if layer_id == 10 {
                        [126, 178, 210, 220]
                    } else {
                        [22, 54, 18, 255]
                    };
                }

                let off = (y * TEX_LAYER_SIZE + x) * 4;
                dst[off..off + 4].copy_from_slice(&px);
            }
        }
        self.dirty_layers.insert(layer_id);
        Ok(())
    }

    fn composite_overlay_png_onto_layer(
        &mut self,
        layer_id: u16,
        overlay_png: &[u8],
        tint: [f32; 3],
    ) -> Result<(), String> {
        let img = image::load_from_memory(overlay_png)
            .map_err(|e| format!("Overlay PNG decode error: {}", e))?
            .to_rgba8();
        let w = img.width().max(1);
        let h = img.height().min(w).max(1);

        let dst = &mut self.layers[layer_id as usize];
        for y in 0..TEX_LAYER_SIZE {
            let sy = ((y as u32) * h / (TEX_LAYER_SIZE as u32)).min(h - 1);
            for x in 0..TEX_LAYER_SIZE {
                let sx = ((x as u32) * w / (TEX_LAYER_SIZE as u32)).min(w - 1);
                let ov = img.get_pixel(sx, sy).0;
                if ov[3] > 16 {
                    let alpha = (ov[3] as f32) / 255.0;
                    let tr = ((ov[0] as f32) * tint[0]).clamp(0.0, 255.0);
                    let tg = ((ov[1] as f32) * tint[1]).clamp(0.0, 255.0);
                    let tb = ((ov[2] as f32) * tint[2]).clamp(0.0, 255.0);

                    let off = (y * TEX_LAYER_SIZE + x) * 4;
                    dst[off] = (dst[off] as f32 * (1.0 - alpha) + tr * alpha) as u8;
                    dst[off + 1] = (dst[off + 1] as f32 * (1.0 - alpha) + tg * alpha) as u8;
                    dst[off + 2] = (dst[off + 2] as f32 * (1.0 - alpha) + tb * alpha) as u8;
                }
            }
        }
        self.dirty_layers.insert(layer_id);
        Ok(())
    }

    fn set_pixel_art_16(&mut self, layer_id: u16, f: impl Fn(usize, usize, u32) -> [u8; 4]) {
        let mut grid16 = [[0u8; 4]; 16 * 16];
        for y in 0..16 {
            for x in 0..16 {
                let hash = ((x as u32).wrapping_mul(374761393)
                    ^ (y as u32).wrapping_mul(668265263)
                    ^ (layer_id as u32).wrapping_mul(2246822519))
                .wrapping_mul(3266489917);
                grid16[y * 16 + x] = f(x, y, hash >> 16);
            }
        }
        let dst = &mut self.layers[layer_id as usize];
        for y in 0..TEX_LAYER_SIZE {
            let sy = y / 4;
            for x in 0..TEX_LAYER_SIZE {
                let sx = x / 4;
                let px = grid16[sy * 16 + sx];
                let off = (y * TEX_LAYER_SIZE + x) * 4;
                dst[off..off + 4].copy_from_slice(&px);
            }
        }
        self.dirty_layers.insert(layer_id);
    }

    pub fn apply_upload(&mut self, upload: &TextureLayerUpload) -> Result<(), String> {
        let idx = upload.layer_id as usize;
        if idx >= TEX_ARRAY_LAYERS {
            return Err(format!(
                "Texture layer_id {} exceeds max {}",
                idx, TEX_ARRAY_LAYERS
            ));
        }
        let bytes = base64_decode(&upload.rgba_b64)?;
        if bytes.len() == TEX_LAYER_BYTES {
            self.layers[idx].copy_from_slice(&bytes);
            self.dirty_layers.insert(upload.layer_id);
            Ok(())
        } else if bytes.len() == 16 * 16 * 4 {
            let dst = &mut self.layers[idx];
            for y in 0..TEX_LAYER_SIZE {
                let sy = y / 4;
                for x in 0..TEX_LAYER_SIZE {
                    let sx = x / 4;
                    let src_off = (sy * 16 + sx) * 4;
                    let dst_off = (y * TEX_LAYER_SIZE + x) * 4;
                    dst[dst_off..dst_off + 4].copy_from_slice(&bytes[src_off..src_off + 4]);
                }
            }
            self.dirty_layers.insert(upload.layer_id);
            Ok(())
        } else {
            Err(format!(
                "Unexpected texture byte length {} for '{}' (expected 16384 or 1024)",
                bytes.len(),
                upload.name
            ))
        }
    }

    pub fn layer_bytes(&self, layer_id: u16) -> &[u8; TEX_LAYER_BYTES] {
        &self.layers[(layer_id as usize).min(TEX_ARRAY_LAYERS - 1)]
    }

    pub fn take_dirty_layers(&mut self) -> Vec<u16> {
        let mut out: Vec<u16> = self.dirty_layers.drain().collect();
        out.sort_unstable();
        out
    }
}

fn discover_local_resource_pack() -> Option<PathBuf> {
    // 1. Check `resource_packs/` for any `.zip` file (e.g. `default-minecraft-rp-1.16.5.zip`) or `default/` folder
    let rp_root = Path::new("resource_packs");
    if let Ok(entries) = std::fs::read_dir(rp_root) {
        for entry in entries.flatten() {
            let p = entry.path();
            if p.extension().and_then(|e| e.to_str()).is_some_and(|e| e.eq_ignore_ascii_case("zip"))
            {
                return Some(p);
            }
        }
    }
    let unpacked = rp_root.join("default");
    if unpacked.exists() {
        return Some(unpacked);
    }

    // 2. Check `/home/antigravity/upload/` for any uploaded `.zip` pack OR folder containing block `.png`s!
    let upload_root = Path::new("/home/antigravity/upload");
    if let Ok(subdirs) = std::fs::read_dir(upload_root) {
        let mut latest_png_dir: Option<PathBuf> = None;
        for sub in subdirs.flatten() {
            let sp = sub.path();
            if sp
                .extension()
                .and_then(|e| e.to_str())
                .is_some_and(|e| e.eq_ignore_ascii_case("zip"))
            {
                return Some(sp);
            }
            if sp.is_dir() {
                if let Ok(files) = std::fs::read_dir(&sp) {
                    for f in files.flatten() {
                        let fp = f.path();
                        if fp
                            .extension()
                            .and_then(|e| e.to_str())
                            .is_some_and(|e| e.eq_ignore_ascii_case("zip"))
                        {
                            return Some(fp);
                        }
                        if fp
                            .file_name()
                            .and_then(|n| n.to_str())
                            .is_some_and(|n| {
                                n != "image.png" && n.ends_with(".png")
                            })
                        {
                            latest_png_dir = Some(sp.clone());
                        }
                    }
                }
            }
        }
        if latest_png_dir.is_some() {
            return latest_png_dir;
        }
    }
    None
}

fn log_pack_mcmeta(mcmeta_json: &str, source: &Path) {
    if let Ok(val) = serde_json::from_str::<serde_json::Value>(mcmeta_json) {
        let fmt = val["pack"]["pack_format"].as_i64().unwrap_or(0);
        let desc = val["pack"]["description"].as_str().unwrap_or("");
        log::info!(
            "Detected Minecraft Resource Pack '{}' (pack_format={}, description='{}')",
            source.display(),
            fmt,
            desc
        );
    }
}

/// Minimal pure-Rust ZIP archive reader using the End-of-Central-Directory (EOCD) table
/// and `flate2::read::DeflateDecoder` (handles Stored method 0 & Deflate method 8, including
/// flat `blocks.zip` archives created directly from `textures/block/` in Windows Explorer).
fn extract_zip_entries(zip: &[u8]) -> Result<std::collections::HashMap<String, Vec<u8>>, String> {
    use flate2::read::DeflateDecoder;
    use std::collections::HashMap;
    use std::io::Read;

    if zip.len() < 22 {
        return Err("File too small to be a ZIP archive".into());
    }

    let min_eocd = zip.len().saturating_sub(65557);
    let mut eocd_pos = None;
    for i in (min_eocd..=zip.len() - 22).rev() {
        if &zip[i..i + 4] == b"PK\x05\x06" {
            eocd_pos = Some(i);
            break;
        }
    }
    let eocd = eocd_pos.ok_or_else(|| "ZIP End-of-Central-Directory not found".to_string())?;

    let total_entries = u16::from_le_bytes([zip[eocd + 10], zip[eocd + 11]]) as usize;
    let cd_offset = u32::from_le_bytes([
        zip[eocd + 16],
        zip[eocd + 17],
        zip[eocd + 18],
        zip[eocd + 19],
    ]) as usize;

    let mut out = HashMap::new();
    let mut cursor = cd_offset;

    for _ in 0..total_entries {
        if cursor + 46 > zip.len() || &zip[cursor..cursor + 4] != b"PK\x01\x02" {
            break;
        }
        let method = u16::from_le_bytes([zip[cursor + 10], zip[cursor + 11]]);
        let comp_size = u32::from_le_bytes([
            zip[cursor + 20],
            zip[cursor + 21],
            zip[cursor + 22],
            zip[cursor + 23],
        ]) as usize;
        let uncomp_size = u32::from_le_bytes([
            zip[cursor + 24],
            zip[cursor + 25],
            zip[cursor + 26],
            zip[cursor + 27],
        ]) as usize;
        let name_len = u16::from_le_bytes([zip[cursor + 28], zip[cursor + 29]]) as usize;
        let extra_len = u16::from_le_bytes([zip[cursor + 30], zip[cursor + 31]]) as usize;
        let comment_len = u16::from_le_bytes([zip[cursor + 32], zip[cursor + 33]]) as usize;
        let local_offset = u32::from_le_bytes([
            zip[cursor + 42],
            zip[cursor + 43],
            zip[cursor + 44],
            zip[cursor + 45],
        ]) as usize;

        let name_end = cursor + 46 + name_len;
        if name_end > zip.len() {
            break;
        }
        let raw_name = String::from_utf8_lossy(&zip[cursor + 46..name_end]).replace('\\', "/");
        cursor = name_end + extra_len + comment_len;

        // Accept `pack.mcmeta` and any `.png` (excluding item/gui/entity folders when full tree is present)
        let is_non_block_sub = raw_name.contains("textures/item/")
            || raw_name.contains("textures/entity/")
            || raw_name.contains("textures/gui/");
        let relevant = raw_name.ends_with("pack.mcmeta")
            || (raw_name.ends_with(".png") && !is_non_block_sub);
        if !relevant || local_offset + 30 > zip.len() {
            continue;
        }
        if &zip[local_offset..local_offset + 4] != b"PK\x03\x04" {
            continue;
        }

        let l_name_len =
            u16::from_le_bytes([zip[local_offset + 26], zip[local_offset + 27]]) as usize;
        let l_extra_len =
            u16::from_le_bytes([zip[local_offset + 28], zip[local_offset + 29]]) as usize;
        let data_start = local_offset + 30 + l_name_len + l_extra_len;
        let data_end = data_start + comp_size;
        if data_end > zip.len() {
            continue;
        }
        let slice = &zip[data_start..data_end];

        let decoded = match method {
            0 => slice.to_vec(),
            8 => {
                let mut buf = Vec::with_capacity(uncomp_size);
                if DeflateDecoder::new(slice).read_to_end(&mut buf).is_err() {
                    continue;
                }
                buf
            }
            _ => continue,
        };
        out.insert(raw_name, decoded);
    }

    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use flate2::Compression;
    use flate2::write::DeflateEncoder;
    use std::io::Write;

    fn make_solid_png_16(rgba: [u8; 4]) -> Vec<u8> {
        let mut pixels = Vec::with_capacity(16 * 16 * 4);
        for _ in 0..(16 * 16) {
            pixels.extend_from_slice(&rgba);
        }
        let mut out = Vec::new();
        let enc = image::codecs::png::PngEncoder::new(&mut out);
        use image::ImageEncoder;
        enc.write_image(&pixels, 16, 16, image::ExtendedColorType::Rgba8)
            .unwrap();
        out
    }

    fn build_minimal_zip(files: &[(&str, &[u8])]) -> Vec<u8> {
        let mut zip = Vec::new();
        let mut cd = Vec::new();

        for &(name, content) in files {
            let local_off = zip.len() as u32;
            let mut def = DeflateEncoder::new(Vec::new(), Compression::fast());
            def.write_all(content).unwrap();
            let comp = def.finish().unwrap();

            // Local file header
            zip.extend_from_slice(b"PK\x03\x04");
            zip.extend_from_slice(&20u16.to_le_bytes());
            zip.extend_from_slice(&0u16.to_le_bytes());
            zip.extend_from_slice(&8u16.to_le_bytes()); // Deflate
            zip.extend_from_slice(&0u32.to_le_bytes());
            zip.extend_from_slice(&0u32.to_le_bytes());
            zip.extend_from_slice(&(comp.len() as u32).to_le_bytes());
            zip.extend_from_slice(&(content.len() as u32).to_le_bytes());
            zip.extend_from_slice(&(name.len() as u16).to_le_bytes());
            zip.extend_from_slice(&0u16.to_le_bytes());
            zip.extend_from_slice(name.as_bytes());
            zip.extend_from_slice(&comp);

            // Central directory entry
            cd.extend_from_slice(b"PK\x01\x02");
            cd.extend_from_slice(&20u16.to_le_bytes());
            cd.extend_from_slice(&20u16.to_le_bytes());
            cd.extend_from_slice(&0u16.to_le_bytes());
            cd.extend_from_slice(&8u16.to_le_bytes());
            cd.extend_from_slice(&0u32.to_le_bytes());
            cd.extend_from_slice(&0u32.to_le_bytes());
            cd.extend_from_slice(&(comp.len() as u32).to_le_bytes());
            cd.extend_from_slice(&(content.len() as u32).to_le_bytes());
            cd.extend_from_slice(&(name.len() as u16).to_le_bytes());
            cd.extend_from_slice(&0u16.to_le_bytes());
            cd.extend_from_slice(&0u16.to_le_bytes());
            cd.extend_from_slice(&0u16.to_le_bytes());
            cd.extend_from_slice(&0u16.to_le_bytes());
            cd.extend_from_slice(&0u32.to_le_bytes());
            cd.extend_from_slice(&local_off.to_le_bytes());
            cd.extend_from_slice(name.as_bytes());
        }

        let cd_off = zip.len() as u32;
        let cd_size = cd.len() as u32;
        zip.extend_from_slice(&cd);

        // EOCD
        zip.extend_from_slice(b"PK\x05\x06");
        zip.extend_from_slice(&0u16.to_le_bytes());
        zip.extend_from_slice(&0u16.to_le_bytes());
        zip.extend_from_slice(&(files.len() as u16).to_le_bytes());
        zip.extend_from_slice(&(files.len() as u16).to_le_bytes());
        zip.extend_from_slice(&cd_size.to_le_bytes());
        zip.extend_from_slice(&cd_off.to_le_bytes());
        zip.extend_from_slice(&0u16.to_le_bytes());
        zip
    }

    #[test]
    fn loads_1_16_5_resource_pack_zip_with_grass_overlay() {
        let mcmeta = br#"{"pack":{"pack_format":6,"description":"Default 1.16.5 Resource Pack"}}"#;
        let cobble = make_solid_png_16([111, 112, 113, 255]);
        let grass_side_dirt = make_solid_png_16([134, 96, 67, 255]);
        let grass_overlay_gray = make_solid_png_16([200, 200, 200, 255]);

        let zip_bytes = build_minimal_zip(&[
            ("pack.mcmeta", mcmeta),
            ("assets/minecraft/textures/block/cobblestone.png", &cobble),
            (
                "assets/minecraft/textures/block/grass_block_side.png",
                &grass_side_dirt,
            ),
            (
                "assets/minecraft/textures/block/grass_block_side_overlay.png",
                &grass_overlay_gray,
            ),
        ]);

        let mut bank = TextureBank::with_vanilla_plus_defaults();
        let count = bank.load_minecraft_resource_pack_zip_bytes(
            &zip_bytes,
            Path::new("default-minecraft-rp-1.16.5.zip"),
        );
        assert_eq!(count, 2);
        assert_eq!(&bank.layer_bytes(1)[0..4], &[111, 112, 113, 255]);
        // Layer 4 (grass_block_side) was biome-tinted green by grass_block_side_overlay.png!
        let g_px = &bank.layer_bytes(4)[0..4];
        assert!(g_px[1] > g_px[0] && g_px[1] > g_px[2]);
    }
}
