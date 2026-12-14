//! Data layer & background worker threads for the Native Rust TESSERA Desktop Launcher.
//!
//! Scans real `worlds/*/manifest.json`, decodes `preview.png` and `.zip` resource-pack `pack.png`
//! images into RGBA8 buffers for `wgpu` upload, and executes non-blocking world synthesis & game launch.

use flate2::read::DeflateDecoder;
use neurocraft_protocol::{RenderMode, WorldManifest};
use std::fs;
use std::io::Read;
use std::net::TcpStream;
use std::path::Path;
use std::process::Command;
use std::sync::mpsc::Sender;
use std::thread;
use std::time::{Instant, SystemTime, UNIX_EPOCH};

use crate::{ensure_ai_server_running, find_engine_binary, has_desktop_display, request_world_manifest};

#[derive(Debug, Clone)]
pub struct DecodedRgba {
    pub width: usize,
    pub height: usize,
    pub pixels: Vec<u8>,
}

impl DecodedRgba {
    pub fn from_bytes(raw: &[u8]) -> Option<Self> {
        let img = image::load_from_memory(raw).ok()?.to_rgba8();
        let width = img.width() as usize;
        let height = img.height() as usize;
        Some(Self {
            width,
            height,
            pixels: img.into_raw(),
        })
    }
}

#[derive(Debug, Clone)]
pub struct WorldEntry {
    pub slug: String,
    pub title: String,
    pub prompt: String,
    pub theme_summary: String,
    pub story_hook: String,
    pub seed: u64,
    pub is_vanilla: bool,
    pub custom_blocks: usize,
    pub custom_textures: usize,
    pub custom_meshes: usize,
    pub gravity: f32,
    pub updated_unix: u64,
    pub preview_rgba: Option<DecodedRgba>,
}

#[derive(Debug, Clone)]
pub struct ResourcePackEntry {
    pub filename: String,
    pub size_bytes: u64,
    pub pack_format: i64,
    pub description: String,
    pub total_entries: usize,
    pub block_png_count: usize,
    pub icon_rgba: Option<DecodedRgba>,
}

#[derive(Debug, Clone)]
pub struct NeuralModelInfo {
    pub name: &'static str,
    pub arch: &'static str,
    pub role: &'static str,
    pub has_weights: bool,
}

pub enum WorkerEvent {
    Log(String),
    WorldCreated {
        slug: String,
        elapsed_ms: u64,
    },
    WorldLaunched {
        message: String,
    },
    Failed(String),
}

pub fn scan_worlds_native() -> Vec<WorldEntry> {
    let _ = fs::copy("vanilla_plus_preview.png", "worlds/vanilla_plus/preview.png");
    let mut out = Vec::new();
    let Ok(entries) = fs::read_dir("worlds") else {
        return out;
    };

    for entry in entries.flatten() {
        let dir = entry.path();
        if !dir.is_dir() {
            continue;
        }
        let manifest_path = dir.join("manifest.json");
        let Ok(raw) = fs::read_to_string(&manifest_path) else {
            continue;
        };
        let Ok(manifest) = serde_json::from_str::<WorldManifest>(&raw) else {
            continue;
        };

        let slug = dir
            .file_name()
            .and_then(|n| n.to_str())
            .unwrap_or(&manifest.world_name)
            .to_string();

        let preview_path = dir.join("preview.png");
        let preview_rgba = fs::read(&preview_path)
            .ok()
            .and_then(|b| DecodedRgba::from_bytes(&b));

        let updated_unix = fs::metadata(&preview_path)
            .or_else(|_| fs::metadata(&manifest_path))
            .and_then(|m| m.modified())
            .unwrap_or(SystemTime::UNIX_EPOCH)
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_secs())
            .unwrap_or(0);

        out.push(WorldEntry {
            title: prettify_slug(&slug),
            slug,
            prompt: manifest.prompt,
            theme_summary: manifest.theme_summary,
            story_hook: manifest.story_hook,
            seed: manifest.seed,
            is_vanilla: manifest.graphics.mode == RenderMode::VanillaPlus,
            custom_blocks: manifest.custom_blocks.len(),
            custom_textures: manifest.custom_textures.len(),
            custom_meshes: manifest.custom_meshes.len(),
            gravity: manifest.environment.gravity,
            updated_unix,
            preview_rgba,
        });
    }

    out.sort_by(|a, b| b.updated_unix.cmp(&a.updated_unix));
    out
}

pub fn scan_resource_packs_native() -> Vec<ResourcePackEntry> {
    let mut out = Vec::new();
    let Ok(entries) = fs::read_dir("resource_packs") else {
        return out;
    };

    for entry in entries.flatten() {
        let p = entry.path();
        if !p
            .extension()
            .and_then(|e| e.to_str())
            .is_some_and(|e| e.eq_ignore_ascii_case("zip"))
        {
            continue;
        }
        let filename = p
            .file_name()
            .and_then(|n| n.to_str())
            .unwrap_or("pack.zip")
            .to_string();
        let size_bytes = fs::metadata(&p).map(|m| m.len()).unwrap_or(0);

        if let Ok(zip) = fs::read(&p) {
            let (total_entries, block_png_count, pack_format, description, icon_rgba) =
                inspect_zip_pack(&zip);
            out.push(ResourcePackEntry {
                filename,
                size_bytes,
                pack_format,
                description,
                total_entries,
                block_png_count,
                icon_rgba,
            });
        }
    }
    out
}

pub fn query_neural_models() -> Vec<NeuralModelInfo> {
    let ckpt = Path::new("ai_core/checkpoints");
    vec![
        NeuralModelInfo {
            name: "VoxelChunkVQVAE + 3D Prior",
            arch: "3D ConvRes + 512-Codebook VQ + Fourier Cross-Transformer",
            role: "Синтез бесконечных кубических чанков 32×32×32 без лимита высоты",
            has_weights: ckpt.join("vqvae3d.pt").exists(),
        },
        NeuralModelInfo {
            name: "WorldDirectorTransformer",
            arch: "Causal RoPE + RMSNorm + SwiGLU Multi-Head Action Decoder",
            role: "Управление миром в реальном времени (20 TPS) от действий игрока",
            has_weights: ckpt.join("director.pt").exists(),
        },
        NeuralModelInfo {
            name: "TileTextureNet + PropMeshDeformer",
            arch: "Circular-Conv2D 64×64 PBR + 3D Vertex/Material MLP",
            role: "Бесшовные PBR-текстуры и произвольные 3D-меши на лету",
            has_weights: ckpt.join("assets.pt").exists(),
        },
    ]
}

pub fn is_ai_core_online(addr: &str) -> bool {
    TcpStream::connect(addr).is_ok()
}

pub fn spawn_create_world_job(
    tx: Sender<WorkerEvent>,
    ai_addr: String,
    ai_port: u16,
    raw_name: String,
    raw_prompt: String,
    seed: u64,
) {
    thread::spawn(move || {
        let t0 = Instant::now();
        let _ = tx.send(WorkerEvent::Log("// СТАРТ КОНВЕЙЕРА КУЗНИЦЫ TESSERA".into()));
        let _ = ensure_ai_server_running(&ai_addr, ai_port);

        let prompt = if raw_prompt.trim().is_empty() {
            "обычный ванильный майнкрафт".to_string()
        } else {
            raw_prompt.trim().to_string()
        };
        let slug = sanitize_slug(if raw_name.trim().is_empty() {
            &prompt
        } else {
            raw_name.trim()
        });

        let _ = tx.send(WorkerEvent::Log(format!(
            "> Запрос манифеста у Python-ядра ({}, seed {})...",
            slug, seed
        )));

        let manifest = match request_world_manifest(&ai_addr, &slug, &prompt, seed) {
            Ok(m) => m,
            Err(e) => {
                let _ = tx.send(WorkerEvent::Failed(format!("Ошибка связи с ИИ: {}", e)));
                return;
            }
        };

        let world_dir = Path::new("worlds").join(&slug);
        if let Err(e) = fs::create_dir_all(&world_dir) {
            let _ = tx.send(WorkerEvent::Failed(e.to_string()));
            return;
        }
        let manifest_path = world_dir.join("manifest.json");
        if let Ok(json) = serde_json::to_string_pretty(&manifest) {
            let _ = fs::write(&manifest_path, json);
        }

        let _ = tx.send(WorkerEvent::Log(
            "> Рендер 3D-обложки мира через wgpu Vulkan 1.3...".into(),
        ));
        let preview_path = world_dir.join("preview.png");
        let engine_bin = find_engine_binary();
        if engine_bin.exists() {
            let _ = Command::new(&engine_bin)
                .arg("--ai")
                .arg(&ai_addr)
                .arg("--manifest")
                .arg(&manifest_path)
                .arg("--world")
                .arg(&slug)
                .arg("--prompt")
                .arg(&prompt)
                .arg("--headless-shot")
                .arg(&preview_path)
                .output();
        }

        let elapsed_ms = t0.elapsed().as_millis() as u64;
        let _ = tx.send(WorkerEvent::Log(format!(
            "> Мир '{}' собран и отрендерен за {} мс.",
            slug, elapsed_ms
        )));
        let _ = tx.send(WorkerEvent::WorldCreated { slug, elapsed_ms });
    });
}

pub fn spawn_launch_world_job(
    tx: Sender<WorkerEvent>,
    ai_addr: String,
    ai_port: u16,
    slug: String,
    active_pack: Option<String>,
) {
    thread::spawn(move || {
        let t0 = Instant::now();
        let _ = ensure_ai_server_running(&ai_addr, ai_port);

        let world_dir = Path::new("worlds").join(&slug);
        let manifest_path = world_dir.join("manifest.json");
        let engine_bin = find_engine_binary();
        if !engine_bin.exists() {
            let _ = tx.send(WorkerEvent::Failed(format!(
                "Бинарник движка не найден: {}",
                engine_bin.display()
            )));
            return;
        }

        let mut cmd = Command::new(&engine_bin);
        cmd.arg("--ai")
            .arg(&ai_addr)
            .arg("--manifest")
            .arg(&manifest_path)
            .arg("--world")
            .arg(&slug);

        if let Some(rp) = active_pack {
            let rp_path = Path::new("resource_packs").join(rp);
            if rp_path.exists() {
                cmd.arg("--resource-pack").arg(rp_path);
            }
        }

        if has_desktop_display() {
            match cmd.spawn() {
                Ok(child) => {
                    let _ = tx.send(WorkerEvent::WorldLaunched {
                        message: format!(
                            "Окно TESSERA Engine запущено (PID {}, мир '{}')",
                            child.id(),
                            slug
                        ),
                    });
                }
                Err(e) => {
                    let _ = tx.send(WorkerEvent::Failed(format!("Сбой запуска: {}", e)));
                }
            }
        } else {
            let preview_path = world_dir.join("preview.png");
            match cmd
                .arg("--headless-shot")
                .arg(&preview_path)
                .arg("--simulate-ticks")
                .arg("4")
                .output()
            {
                Ok(_) => {
                    let _ = tx.send(WorkerEvent::WorldLaunched {
                        message: format!(
                            "Vulkan-синхронизация '{}' завершена за {} мс",
                            slug,
                            t0.elapsed().as_millis()
                        ),
                    });
                }
                Err(e) => {
                    let _ = tx.send(WorkerEvent::Failed(e.to_string()));
                }
            }
        }
    });
}

fn inspect_zip_pack(zip: &[u8]) -> (usize, usize, i64, String, Option<DecodedRgba>) {
    if zip.len() < 22 {
        return (0, 0, 6, String::new(), None);
    }
    let min_eocd = zip.len().saturating_sub(65557);
    let Some(eocd) = (min_eocd..=zip.len() - 22)
        .rev()
        .find(|&i| &zip[i..i + 4] == b"PK\x05\x06")
    else {
        return (0, 0, 6, String::new(), None);
    };

    let total_entries = u16::from_le_bytes([zip[eocd + 10], zip[eocd + 11]]) as usize;
    let cd_offset = u32::from_le_bytes([
        zip[eocd + 16],
        zip[eocd + 17],
        zip[eocd + 18],
        zip[eocd + 19],
    ]) as usize;

    let mut cursor = cd_offset;
    let mut blocks = 0usize;
    let mut pack_format = 6i64;
    let mut description = String::from("Ресурс-пак Minecraft 1.16.5");
    let mut icon_rgba = None;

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
        let name = String::from_utf8_lossy(&zip[cursor + 46..name_end]).replace('\\', "/");
        cursor = name_end + extra_len + comment_len;

        if name.contains("textures/block") && name.ends_with(".png") {
            blocks += 1;
        } else if name == "pack.png" || name.ends_with("/pack.png") {
            if let Some(raw) = decode_zip_entry(zip, local_offset, method, comp_size) {
                icon_rgba = DecodedRgba::from_bytes(&raw);
            }
        } else if name == "pack.mcmeta" || name.ends_with("/pack.mcmeta") {
            if let Some(raw) = decode_zip_entry(zip, local_offset, method, comp_size) {
                if let Ok(val) = serde_json::from_slice::<serde_json::Value>(&raw) {
                    pack_format = val["pack"]["pack_format"].as_i64().unwrap_or(6);
                    if let Some(d) = val["pack"]["description"].as_str() {
                        description = strip_mc_codes(d);
                    }
                }
            }
        }
    }

    (total_entries, blocks, pack_format, description, icon_rgba)
}

fn decode_zip_entry(zip: &[u8], local_offset: usize, method: u16, comp_size: usize) -> Option<Vec<u8>> {
    if local_offset + 30 > zip.len() || &zip[local_offset..local_offset + 4] != b"PK\x03\x04" {
        return None;
    }
    let n_len = u16::from_le_bytes([zip[local_offset + 26], zip[local_offset + 27]]) as usize;
    let e_len = u16::from_le_bytes([zip[local_offset + 28], zip[local_offset + 29]]) as usize;
    let start = local_offset + 30 + n_len + e_len;
    let end = start + comp_size;
    if end > zip.len() {
        return None;
    }
    let slice = &zip[start..end];
    match method {
        0 => Some(slice.to_vec()),
        8 => {
            let mut out = Vec::new();
            DeflateDecoder::new(slice).read_to_end(&mut out).ok()?;
            Some(out)
        }
        _ => None,
    }
}

fn strip_mc_codes(input: &str) -> String {
    let mut out = String::new();
    let mut chars = input.chars();
    while let Some(c) = chars.next() {
        if c == '§' {
            let _ = chars.next();
        } else if c == '\n' || c == '\r' {
            if !out.ends_with(' ') {
                out.push(' ');
            }
        } else {
            out.push(c);
        }
    }
    let t = out.trim();
    if t.is_empty() {
        "Стандартные текстуры Minecraft 1.16.5".into()
    } else {
        t.to_string()
    }
}

pub fn sanitize_slug(raw: &str) -> String {
    let mut out = String::new();
    for ch in raw.chars() {
        if ch.is_ascii_alphanumeric() {
            out.push(ch.to_ascii_lowercase());
        } else if (ch == '_' || ch == '-' || ch == ' ') && !out.ends_with('_') && !out.is_empty() {
            out.push('_');
        }
    }
    let t = out.trim_matches('_');
    if t.is_empty() {
        "custom_world".into()
    } else {
        t.chars().take(28).collect()
    }
}

fn prettify_slug(slug: &str) -> String {
    match slug {
        "vanilla_1_16_5" => "Классика 1.16.5 // Озёрная долина".into(),
        "vanilla_plus" => "Vanilla+ // Дубовая роща".into(),
        "gta6_morphed" => "Vice Metropolis // Океанский драйв".into(),
        "gta6_vice_city" => "Vice City // Вечерний квартал".into(),
        other => other
            .split('_')
            .filter(|s| !s.is_empty())
            .map(|w| {
                let mut c = w.chars();
                match c.next() {
                    Some(first) => first.to_uppercase().collect::<String>() + c.as_str(),
                    None => String::new(),
                }
            })
            .collect::<Vec<_>>()
            .join(" "),
    }
}
