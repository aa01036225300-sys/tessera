//! 100% Native Compiled Rust GPU UI for TESSERA Desktop Launcher (`egui` + `wgpu` custom Painter).
//!
//! Zero HTML/CSS/JS, zero browser/WebView. Every surface, chamfered mechanical trigger,
//! GPU-textured hero vignette mesh, and interactive 3D 2x2x2 split-cube is rendered directly
//! to Vulkan / DX12 / Metal command buffers.

use crate::data::{
    DecodedRgba, NeuralModelInfo, ResourcePackEntry, WorkerEvent, WorldEntry, is_ai_core_online,
    query_neural_models, scan_resource_packs_native, scan_worlds_native, spawn_create_world_job,
    spawn_launch_world_job,
};
use egui::{
    Align, Align2, Color32, ColorImage, Context, CornerRadius, FontData, FontDefinitions,
    FontFamily, FontId, Id, Layout, Margin, Mesh, Painter, Pos2, Rect, RichText, Sense, Shape,
    Stroke, StrokeKind, TextureHandle, TextureOptions, Ui, Vec2, pos2, vec2,
};
use std::collections::HashMap;
use std::sync::Arc;
use std::sync::mpsc::{self, Receiver, Sender};
use std::time::Instant;

// Industrial Material Palette (Zero Purple / Zero Neon Slop)
const BG_OBSIDIAN: Color32 = Color32::from_rgb(11, 12, 14);
const BG_RAIL: Color32 = Color32::from_rgb(17, 19, 23);
const BG_PANEL: Color32 = Color32::from_rgb(22, 25, 30);
const BG_PANEL_HOVER: Color32 = Color32::from_rgb(29, 33, 40);
const BG_RECESSED: Color32 = Color32::from_rgb(8, 9, 11);

const LINE_SUBTLE: Color32 = Color32::from_rgb(34, 38, 46);
const LINE_STRONG: Color32 = Color32::from_rgb(56, 62, 74);

const TEXT_BONE: Color32 = Color32::from_rgb(236, 234, 228);
const TEXT_SECONDARY: Color32 = Color32::from_rgb(154, 152, 144);
const TEXT_MUTED: Color32 = Color32::from_rgb(99, 98, 92);

const ACCENT_FORGE: Color32 = Color32::from_rgb(224, 90, 43);
const ACCENT_FORGE_HI: Color32 = Color32::from_rgb(242, 109, 61);
const ACCENT_BRASS: Color32 = Color32::from_rgb(212, 160, 72);
const ACCENT_TURF: Color32 = Color32::from_rgb(88, 176, 72);

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum NavTab {
    Worlds = 0,
    Forge = 1,
    Packs = 2,
    Core = 3,
}

pub struct TesseraLauncherApp {
    pub active_tab: NavTab,
    pub worlds: Vec<WorldEntry>,
    pub selected_slug: String,
    pub packs: Vec<ResourcePackEntry>,
    pub models: Vec<NeuralModelInfo>,
    pub ai_addr: String,
    pub ai_port: u16,
    pub ai_online: bool,

    // GPU Texture Cache
    logo_tex: Option<TextureHandle>,
    world_textures: HashMap<String, TextureHandle>,
    pack_textures: HashMap<String, TextureHandle>,

    // Forge Form State
    pub forge_name: String,
    pub forge_seed: String,
    pub forge_prompt: String,
    pub console_lines: Vec<String>,
    pub status_footer: String,
    pub busy: bool,

    // Background Worker Channel
    worker_tx: Sender<WorkerEvent>,
    worker_rx: Receiver<WorkerEvent>,

    // 60/144fps Spring & Kinetic Animation State
    last_frame: Instant,
    rail_y_anim: f32,
    progress_anim: f32,
    card_hover: HashMap<String, f32>,
    play_hover_t: f32,
    cube_yaw: f32,
    cube_pitch: f32,
    cube_pulse: f32,
    cube_spin_boost: f32,
    last_ai_ping: Instant,
}

impl TesseraLauncherApp {
    pub fn new(ctx: &Context, ai_port: u16) -> Self {
        install_embedded_fonts_and_theme(ctx);

        let ai_addr = format!("127.0.0.1:{}", ai_port);
        let worlds = scan_worlds_native();
        let packs = scan_resource_packs_native();
        let models = query_neural_models();

        let selected_slug = worlds
            .iter()
            .find(|w| w.slug == "gta6_morphed")
            .or_else(|| worlds.iter().find(|w| w.slug == "vanilla_1_16_5"))
            .or_else(|| worlds.first())
            .map(|w| w.slug.clone())
            .unwrap_or_default();

        let (worker_tx, worker_rx) = mpsc::channel();

        let mut app = Self {
            active_tab: NavTab::Worlds,
            worlds,
            selected_slug,
            packs,
            models,
            ai_online: is_ai_core_online(&ai_addr),
            ai_addr,
            ai_port,
            logo_tex: None,
            world_textures: HashMap::new(),
            pack_textures: HashMap::new(),
            forge_name: String::new(),
            forge_seed: "2026".into(),
            forge_prompt: String::new(),
            console_lines: vec![
                "// TESSERA NATIVE SYNTHESIS PIPELINE".into(),
                "> Готов к генерации манифеста и 3D Vulkan-обложки.".into(),
                "> Чанки: 32×32×32 Paletted | Координаты: 64-bit i64/f64.".into(),
            ],
            status_footer: "ВСЕ СИСТЕМЫ ГОТОВЫ // WGPU VULKAN NATIVE".into(),
            busy: false,
            worker_tx,
            worker_rx,
            last_frame: Instant::now(),
            rail_y_anim: 0.0,
            progress_anim: 0.0,
            card_hover: HashMap::new(),
            play_hover_t: 0.0,
            cube_yaw: 0.68,
            cube_pitch: 0.44,
            cube_pulse: 0.25,
            cube_spin_boost: 0.0,
            last_ai_ping: Instant::now(),
        };
        app.ensure_gpu_textures(ctx);
        app
    }

    pub fn select_world(&mut self, slug: &str) {
        if self.worlds.iter().any(|w| w.slug == slug) {
            self.selected_slug = slug.to_string();
        }
    }

    fn ensure_gpu_textures(&mut self, ctx: &Context) {
        if self.logo_tex.is_none() {
            let raw = include_bytes!("../assets/tessera_icon.jpg");
            if let Some(rgba) = DecodedRgba::from_bytes(raw) {
                let img = ColorImage::from_rgba_unmultiplied([rgba.width, rgba.height], &rgba.pixels);
                self.logo_tex = Some(ctx.load_texture("tessera_logo", img, TextureOptions::LINEAR));
            }
        }

        for w in &self.worlds {
            if !self.world_textures.contains_key(&w.slug) {
                if let Some(rgba) = &w.preview_rgba {
                    let img = ColorImage::from_rgba_unmultiplied(
                        [rgba.width, rgba.height],
                        &rgba.pixels,
                    );
                    let tex = ctx.load_texture(
                        format!("world_prev_{}", w.slug),
                        img,
                        TextureOptions::LINEAR,
                    );
                    self.world_textures.insert(w.slug.clone(), tex);
                }
            }
        }

        for p in &self.packs {
            if !self.pack_textures.contains_key(&p.filename) {
                if let Some(rgba) = &p.icon_rgba {
                    let img = ColorImage::from_rgba_unmultiplied(
                        [rgba.width, rgba.height],
                        &rgba.pixels,
                    );
                    let tex = ctx.load_texture(
                        format!("pack_icon_{}", p.filename),
                        img,
                        TextureOptions::NEAREST,
                    );
                    self.pack_textures.insert(p.filename.clone(), tex);
                }
            }
        }
    }

    fn poll_workers(&mut self, ctx: &Context) {
        while let Ok(ev) = self.worker_rx.try_recv() {
            match ev {
                WorkerEvent::Log(line) => {
                    self.status_footer = line.clone();
                    self.console_lines.push(line);
                    if self.console_lines.len() > 7 {
                        self.console_lines.remove(0);
                    }
                }
                WorkerEvent::WorldCreated { slug, elapsed_ms } => {
                    self.busy = false;
                    self.world_textures.remove(&slug);
                    self.worlds = scan_worlds_native();
                    self.ensure_gpu_textures(ctx);
                    self.selected_slug = slug;
                    self.status_footer =
                        format!("МИР СОЗДАН И ОТРЕНДЕРЕН НА VULKAN ЗА {} МС", elapsed_ms);
                    self.active_tab = NavTab::Worlds;
                }
                WorkerEvent::WorldLaunched { message } => {
                    self.busy = false;
                    self.world_textures.remove(&self.selected_slug);
                    self.worlds = scan_worlds_native();
                    self.ensure_gpu_textures(ctx);
                    self.status_footer = message;
                }
                WorkerEvent::Failed(err) => {
                    self.busy = false;
                    let msg = format!("ОШИБКА: {}", err);
                    self.console_lines.push(msg.clone());
                    self.status_footer = msg;
                }
            }
        }
    }

    pub fn update_ui(&mut self, ctx: &Context) {
        let now = Instant::now();
        let dt = now
            .saturating_duration_since(self.last_frame)
            .as_secs_f32()
            .clamp(0.001, 0.05);
        self.last_frame = now;

        if now.saturating_duration_since(self.last_ai_ping).as_secs() >= 3 {
            self.ai_online = is_ai_core_online(&self.ai_addr);
            self.last_ai_ping = now;
        }

        self.ensure_gpu_textures(ctx);
        self.poll_workers(ctx);

        // Exponential spring smoothing (frame-rate independent!)
        let snap = 1.0 - (-18.0 * dt).exp();
        let target_rail_y = (self.active_tab as usize as f32) * 46.0;
        self.rail_y_anim += (target_rail_y - self.rail_y_anim) * snap;

        let target_prog = if self.busy { 0.72 } else { 0.0 };
        self.progress_anim += (target_prog - self.progress_anim) * (1.0 - (-8.0 * dt).exp());

        self.cube_yaw += dt * (0.55 + self.cube_spin_boost + if self.busy { 1.8 } else { 0.0 });
        self.cube_spin_boost *= (0.04_f32).powf(dt);
        self.cube_pulse *= (0.12_f32).powf(dt);

        if self.busy
            || self.active_tab == NavTab::Forge
            || (self.rail_y_anim - target_rail_y).abs() > 0.25
        {
            ctx.request_repaint();
        }

        // 1. Bottom Precision Hardware Bar
        egui::TopBottomPanel::bottom("tessera_footer")
            .exact_height(34.0)
            .frame(
                egui::Frame::NONE
                    .fill(BG_RECESSED)
                    .stroke(Stroke::new(1.0, LINE_SUBTLE))
                    .inner_margin(Margin::symmetric(18, 0)),
            )
            .show(ctx, |ui| {
                let bar_rect = ui.max_rect();
                if self.progress_anim > 0.01 {
                    let w = bar_rect.width() * self.progress_anim;
                    ui.painter().rect_filled(
                        Rect::from_min_size(
                            pos2(bar_rect.left() - 18.0, bar_rect.bottom() - 2.0),
                            vec2(w + 36.0, 2.0),
                        ),
                        CornerRadius::ZERO,
                        ACCENT_FORGE,
                    );
                }

                ui.horizontal_centered(|ui| {
                    ui.label(
                        RichText::new("TESSERA NATIVE v0.1.0")
                            .font(mono_font(11.0))
                            .color(TEXT_SECONDARY),
                    );
                    ui.add_space(14.0);
                    let pack_label = self
                        .packs
                        .first()
                        .map(|p| format!("RP: {}", p.filename))
                        .unwrap_or_else(|| "RP: Procedural 16×16".into());
                    ui.label(
                        RichText::new(pack_label)
                            .font(mono_font(11.0))
                            .color(TEXT_MUTED),
                    );

                    ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                        ui.label(
                            RichText::new(&self.status_footer)
                                .font(mono_font(11.0))
                                .color(if self.busy { ACCENT_FORGE_HI } else { TEXT_SECONDARY }),
                        );
                    });
                });
            });

        // 2. Left Anodized Hardware Navigation Rail
        egui::SidePanel::left("tessera_rail")
            .exact_width(242.0)
            .resizable(false)
            .frame(
                egui::Frame::NONE
                    .fill(BG_RAIL)
                    .stroke(Stroke::new(1.0, LINE_SUBTLE))
                    .inner_margin(Margin::symmetric(14, 18)),
            )
            .show(ctx, |ui| {
                self.draw_left_rail(ui);
            });

        // 3. Main GPU Viewport Stage
        egui::CentralPanel::default()
            .frame(egui::Frame::NONE.fill(BG_OBSIDIAN))
            .show(ctx, |ui| {
                egui::ScrollArea::vertical()
                    .auto_shrink([false, false])
                    .show(ui, |ui| match self.active_tab {
                        NavTab::Worlds => self.draw_worlds_tab(ui, ctx, dt),
                        NavTab::Forge => self.draw_forge_tab(ui, ctx),
                        NavTab::Packs => self.draw_packs_tab(ui),
                        NavTab::Core => self.draw_core_tab(ui),
                    });
            });
    }

    fn draw_left_rail(&mut self, ui: &mut Ui) {
        // Brand Lockup
        ui.horizontal(|ui| {
            let (logo_rect, _) = ui.allocate_exact_size(vec2(44.0, 44.0), Sense::hover());
            ui.painter()
                .rect_filled(logo_rect, CornerRadius::same(9), BG_RECESSED);
            if let Some(tex) = &self.logo_tex {
                let mut mesh = Mesh::with_texture(tex.id());
                mesh.add_rect_with_uv(
                    logo_rect.shrink(1.0),
                    Rect::from_min_max(pos2(0.0, 0.0), pos2(1.0, 1.0)),
                    Color32::WHITE,
                );
                ui.painter().add(Shape::mesh(mesh));
            }
            ui.painter().rect_stroke(
                logo_rect,
                CornerRadius::same(9),
                Stroke::new(1.0, LINE_STRONG),
                StrokeKind::Inside,
            );

            ui.add_space(6.0);
            ui.vertical(|ui| {
                ui.add_space(3.0);
                ui.label(
                    RichText::new("TESSERA")
                        .font(display_font(15.5))
                        .color(TEXT_BONE),
                );
                ui.label(
                    RichText::new("RUST // WGPU VULKAN")
                        .font(mono_font(9.5))
                        .color(TEXT_MUTED),
                );
            });
        });

        ui.add_space(16.0);
        let sep_y = ui.cursor().top();
        ui.painter().line_segment(
            [
                pos2(ui.max_rect().left(), sep_y),
                pos2(ui.max_rect().right(), sep_y),
            ],
            Stroke::new(1.0, LINE_SUBTLE),
        );
        ui.add_space(16.0);

        let nav_top = ui.cursor().top();
        let items: [(NavTab, &str, Option<usize>); 4] = [
            (NavTab::Worlds, "Миры", Some(self.worlds.len())),
            (NavTab::Forge, "Кузница мира", None),
            (NavTab::Packs, "Ресурс-паки", Some(self.packs.len().max(1))),
            (NavTab::Core, "Движок и Ядро", None),
        ];

        for (tab, label, badge) in items {
            let (rect, resp) =
                ui.allocate_exact_size(vec2(ui.available_width(), 40.0), Sense::click());
            let active = self.active_tab == tab;
            if resp.clicked() {
                self.active_tab = tab;
                if tab == NavTab::Forge {
                    self.cube_pulse = 0.75;
                    self.cube_spin_boost = 1.2;
                }
            }

            if active {
                ui.painter()
                    .rect_filled(rect, CornerRadius::same(7), BG_PANEL);
                ui.painter().rect_stroke(
                    rect,
                    CornerRadius::same(7),
                    Stroke::new(1.0, LINE_SUBTLE),
                    StrokeKind::Inside,
                );
            } else if resp.hovered() {
                ui.painter().rect_filled(
                    rect,
                    CornerRadius::same(7),
                    Color32::from_rgba_premultiplied(255, 255, 255, 8),
                );
            }

            // Custom vector icon per tab
            let icon_center = pos2(rect.left() + 20.0, rect.center().y);
            let icon_col = if active {
                ACCENT_FORGE
            } else if resp.hovered() {
                TEXT_BONE
            } else {
                TEXT_SECONDARY
            };
            draw_nav_vector_icon(ui.painter(), tab, icon_center, icon_col);

            let text_col = if active || resp.hovered() {
                TEXT_BONE
            } else {
                TEXT_SECONDARY
            };
            ui.painter().text(
                pos2(rect.left() + 38.0, rect.center().y),
                Align2::LEFT_CENTER,
                label,
                sans_font(13.5),
                text_col,
            );

            if let Some(cnt) = badge {
                ui.painter().text(
                    pos2(rect.right() - 12.0, rect.center().y),
                    Align2::RIGHT_CENTER,
                    cnt.to_string(),
                    mono_font(11.0),
                    TEXT_MUTED,
                );
            }

            ui.add_space(6.0);
        }

        // Animated Sliding Forge-Orange Indicator Bar
        let ind_rect = Rect::from_min_size(
            pos2(ui.max_rect().left() - 14.0, nav_top + self.rail_y_anim + 6.0),
            vec2(3.5, 28.0),
        );
        ui.painter()
            .rect_filled(ind_rect, CornerRadius::same(2), ACCENT_FORGE);

        // Push Bottom Quick-Forge Button & Core Status LED to bottom of rail
        let rem = (ui.available_height() - 82.0).max(12.0);
        ui.add_space(rem);

        let sep2_y = ui.cursor().top();
        ui.painter().line_segment(
            [
                pos2(ui.max_rect().left(), sep2_y),
                pos2(ui.max_rect().right(), sep2_y),
            ],
            Stroke::new(1.0, LINE_SUBTLE),
        );
        ui.add_space(14.0);

        let (cta_rect, cta_resp) =
            ui.allocate_exact_size(vec2(ui.available_width(), 38.0), Sense::click());
        let cta_bg = if cta_resp.hovered() {
            BG_PANEL_HOVER
        } else {
            BG_PANEL
        };
        let cta_border = if cta_resp.hovered() {
            ACCENT_FORGE
        } else {
            LINE_STRONG
        };
        ui.painter()
            .rect_filled(cta_rect, CornerRadius::same(7), cta_bg);
        ui.painter().rect_stroke(
            cta_rect,
            CornerRadius::same(7),
            Stroke::new(1.0, cta_border),
            StrokeKind::Inside,
        );
        ui.painter().text(
            cta_rect.center(),
            Align2::CENTER_CENTER,
            "+ Новый мир",
            sans_font(13.0),
            TEXT_BONE,
        );
        if cta_resp.clicked() {
            self.active_tab = NavTab::Forge;
            self.cube_pulse = 0.85;
        }

        ui.add_space(12.0);
        ui.horizontal(|ui| {
            let (dot_r, _) = ui.allocate_exact_size(vec2(10.0, 14.0), Sense::hover());
            let led_col = if self.ai_online {
                ACCENT_TURF
            } else {
                Color32::from_rgb(214, 70, 70)
            };
            ui.painter().circle_filled(dot_r.center(), 3.5, led_col);
            ui.label(
                RichText::new(if self.ai_online {
                    "ЯДРО ОНЛАЙН"
                } else {
                    "АВТОСТАРТ ЯДРА"
                })
                .font(mono_font(10.5))
                .color(TEXT_MUTED),
            );
            ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                ui.label(RichText::new("20 TPS").font(mono_font(10.5)).color(TEXT_MUTED));
            });
        });
    }

    fn draw_worlds_tab(&mut self, ui: &mut Ui, ctx: &Context, dt: f32) {
        let active_world = self
            .worlds
            .iter()
            .find(|w| w.slug == self.selected_slug)
            .or_else(|| self.worlds.first())
            .cloned();

        // ---------------- 1. Full-Bleed GPU Vertex-Vignetted Hero Banner ----------------
        let hero_w = ui.available_width();
        let hero_h = 345.0;
        let (hero_rect, _) = ui.allocate_exact_size(vec2(hero_w, hero_h), Sense::hover());

        ui.painter().rect_filled(hero_rect, CornerRadius::ZERO, BG_RECESSED);

        if let Some(w) = &active_world {
            if let Some(tex) = self.world_textures.get(&w.slug) {
                let uv = compute_cover_uv(tex.size_vec2(), hero_rect.size());
                let mut mesh = Mesh::with_texture(tex.id());
                mesh.add_rect_with_uv(hero_rect, uv, Color32::WHITE);
                ui.painter().add(Shape::mesh(mesh));
            }
        }

        // Smooth 3x3 GPU Vertex-Shaded Obsidian Vignette Overlay
        paint_hero_vignette_mesh(ui.painter(), hero_rect);

        // Bottom hairline divider
        ui.painter().line_segment(
            [hero_rect.left_bottom(), hero_rect.right_bottom()],
            Stroke::new(1.0, LINE_SUBTLE),
        );

        if let Some(w) = &active_world {
            let pad_left = hero_rect.left() + 36.0;
            let mut cursor_y = hero_rect.bottom() - 196.0;

            // Mode Tag + Seed Readout
            let tag_text = if w.is_vanilla {
                "VANILLA+ 1.16.5"
            } else {
                "CUSTOM PBR + 3D MESHES"
            };
            let tag_col = if w.is_vanilla { ACCENT_TURF } else { ACCENT_BRASS };
            let tag_w = if w.is_vanilla { 132.0 } else { 196.0 };
            let tag_rect = Rect::from_min_size(pos2(pad_left, cursor_y), vec2(tag_w, 24.0));
            ui.painter().rect_filled(
                tag_rect,
                CornerRadius::same(4),
                Color32::from_rgba_unmultiplied(14, 16, 20, 225),
            );
            ui.painter().rect_stroke(
                tag_rect,
                CornerRadius::same(4),
                Stroke::new(1.0, tag_col),
                StrokeKind::Inside,
            );
            ui.painter().text(
                tag_rect.center(),
                Align2::CENTER_CENTER,
                tag_text,
                mono_font(10.5),
                tag_col,
            );

            ui.painter().text(
                pos2(tag_rect.right() + 14.0, tag_rect.center().y),
                Align2::LEFT_CENTER,
                format!("SEED // {} // {}", w.seed, w.slug.to_uppercase()),
                mono_font(11.0),
                TEXT_SECONDARY,
            );

            cursor_y += 36.0;

            // World Title (Unbounded Display Font)
            ui.painter().text(
                pos2(pad_left, cursor_y),
                Align2::LEFT_TOP,
                &w.title,
                display_font(26.0),
                TEXT_BONE,
            );
            cursor_y += 38.0;

            // Summary line
            let summary = truncate_chars(&w.theme_summary, 98);
            ui.painter().text(
                pos2(pad_left, cursor_y),
                Align2::LEFT_TOP,
                summary,
                sans_font(13.5),
                TEXT_SECONDARY,
            );
            cursor_y += 36.0;

            // Chamfered Mechanical PLAY Button + Hardware Specs Strip
            let play_rect = Rect::from_min_size(pos2(pad_left, cursor_y), vec2(188.0, 50.0));
            let play_resp = ui.interact(play_rect, Id::new("hero_play_trigger"), Sense::click());

            let target_h = if play_resp.hovered() { 1.0 } else { 0.0 };
            self.play_hover_t += (target_h - self.play_hover_t) * (1.0 - (-16.0 * dt).exp());
            if (self.play_hover_t - target_h).abs() > 0.01 {
                ctx.request_repaint();
            }

            draw_chamfered_button(
                ui.painter(),
                play_rect,
                if self.busy {
                    "ЗАПУСК..."
                } else {
                    "▶  ИГРАТЬ"
                },
                self.play_hover_t,
                play_resp.is_pointer_button_down_on(),
                self.busy,
            );

            if play_resp.clicked() && !self.busy {
                self.busy = true;
                self.status_footer = format!("ЗАПУСК МИРА '{}'...", w.slug);
                spawn_launch_world_job(
                    self.worker_tx.clone(),
                    self.ai_addr.clone(),
                    self.ai_port,
                    w.slug.clone(),
                    self.packs.first().map(|p| p.filename.clone()),
                );
            }

            // Glass Specs Strip right next to PLAY button
            let specs_rect =
                Rect::from_min_size(pos2(play_rect.right() + 18.0, cursor_y + 2.0), vec2(436.0, 46.0));
            if specs_rect.right() < hero_rect.right() - 20.0 {
                ui.painter().rect_filled(
                    specs_rect,
                    CornerRadius::same(6),
                    Color32::from_rgba_unmultiplied(15, 17, 21, 218),
                );
                ui.painter().rect_stroke(
                    specs_rect,
                    CornerRadius::same(6),
                    Stroke::new(1.0, LINE_SUBTLE),
                    StrokeKind::Inside,
                );

                let cols: [(&str, String); 3] = [
                    (
                        "ГЕОМЕТРИЯ",
                        if w.is_vanilla {
                            "Кубы 32³".into()
                        } else {
                            format!("Склоны + {} 3D", w.custom_meshes)
                        },
                    ),
                    (
                        "ТЕКСТУРЫ",
                        if w.is_vanilla {
                            "1.16.5 RP".into()
                        } else {
                            format!("{}× 64×64 PBR", w.custom_textures)
                        },
                    ),
                    ("ГРАВИТАЦИЯ", format!("{:.1} м/с²", w.gravity)),
                ];

                let cell_w = specs_rect.width() / 3.0;
                for (i, (k, v)) in cols.iter().enumerate() {
                    let cx = specs_rect.left() + 16.0 + (i as f32) * cell_w;
                    ui.painter().text(
                        pos2(cx, specs_rect.top() + 9.0),
                        Align2::LEFT_TOP,
                        *k,
                        mono_font(9.5),
                        TEXT_MUTED,
                    );
                    ui.painter().text(
                        pos2(cx, specs_rect.top() + 23.0),
                        Align2::LEFT_TOP,
                        v,
                        mono_font(12.0),
                        TEXT_BONE,
                    );
                }
            }
        }

        // ---------------- 2. Animated Saved Worlds Grid ----------------
        egui::Frame::NONE
            .inner_margin(Margin::symmetric(36, 24))
            .show(ui, |ui| {
                ui.horizontal(|ui| {
                    ui.label(
                        RichText::new("СОХРАНЁННЫЕ МИРЫ")
                            .font(display_font(13.5))
                            .color(TEXT_BONE),
                    );
                    ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                        ui.label(
                            RichText::new("Кликните по карточке для выбора профиля")
                                .font(mono_font(11.0))
                                .color(TEXT_MUTED),
                        );
                    });
                });

                ui.add_space(16.0);

                let avail_w = ui.available_width();
                let cols = ((avail_w / 285.0).floor() as usize).clamp(1, 3);
                let gap = 16.0;
                let card_w = (avail_w - gap * ((cols - 1) as f32)) / (cols as f32);
                let card_h = 228.0;

                let worlds_snapshot = self.worlds.clone();
                for row_chunk in worlds_snapshot.chunks(cols) {
                    ui.horizontal(|ui| {
                        ui.spacing_mut().item_spacing.x = gap;
                        for w in row_chunk {
                            self.draw_world_card(ui, ctx, w, vec2(card_w, card_h), dt);
                        }
                    });
                    ui.add_space(gap);
                }
            });
    }

    fn draw_world_card(
        &mut self,
        ui: &mut Ui,
        ctx: &Context,
        w: &WorldEntry,
        size: Vec2,
        dt: f32,
    ) {
        let (base_rect, resp) = ui.allocate_exact_size(size, Sense::click());
        if resp.clicked() {
            self.selected_slug = w.slug.clone();
        }

        let target = if resp.hovered() { 1.0 } else { 0.0 };
        let cur = self.card_hover.entry(w.slug.clone()).or_insert(0.0);
        *cur += (target - *cur) * (1.0 - (-16.0 * dt).exp());
        if (*cur - target).abs() > 0.01 {
            ctx.request_repaint();
        }
        let hover_t = *cur;

        let rect = base_rect.translate(vec2(0.0, -3.0 * hover_t));
        let is_selected = self.selected_slug == w.slug;

        let bg = if hover_t > 0.2 { BG_PANEL_HOVER } else { BG_PANEL };
        ui.painter().rect_filled(rect, CornerRadius::same(9), bg);

        // Top 136px GPU Thumbnail
        let thumb_rect = Rect::from_min_size(rect.min, vec2(rect.width(), 136.0));
        ui.painter()
            .rect_filled(thumb_rect, CornerRadius::same(9), BG_RECESSED);

        if let Some(tex) = self.world_textures.get(&w.slug) {
            let mut uv = compute_cover_uv(tex.size_vec2(), thumb_rect.size());
            // Subtle hover zoom in UV space
            let zoom = 0.025 * hover_t;
            uv = uv.shrink2(vec2(uv.width() * zoom, uv.height() * zoom));

            let clipped = ui.painter().with_clip_rect(thumb_rect);
            let mut mesh = Mesh::with_texture(tex.id());
            mesh.add_rect_with_uv(thumb_rect, uv, Color32::WHITE);
            clipped.add(Shape::mesh(mesh));
        }

        // Badge inside thumbnail
        let badge_txt = if w.is_vanilla {
            "VANILLA+ 1.16.5"
        } else {
            "CUSTOM PBR + 3D"
        };
        let badge_w = if w.is_vanilla { 112.0 } else { 118.0 };
        let badge_r = Rect::from_min_size(thumb_rect.min + vec2(10.0, 10.0), vec2(badge_w, 20.0));
        ui.painter().rect_filled(
            badge_r,
            CornerRadius::same(4),
            Color32::from_rgba_unmultiplied(10, 11, 14, 222),
        );
        ui.painter().text(
            badge_r.center(),
            Align2::CENTER_CENTER,
            badge_txt,
            mono_font(9.5),
            if w.is_vanilla { ACCENT_TURF } else { ACCENT_BRASS },
        );

        // Card Text Body
        let body_x = rect.left() + 14.0;
        ui.painter().text(
            pos2(body_x, thumb_rect.bottom() + 12.0),
            Align2::LEFT_TOP,
            truncate_chars(&w.title, 32),
            sans_font(14.0),
            TEXT_BONE,
        );
        ui.painter().text(
            pos2(body_x, thumb_rect.bottom() + 34.0),
            Align2::LEFT_TOP,
            truncate_chars(&w.prompt, 42),
            sans_font(12.0),
            TEXT_SECONDARY,
        );

        let meta_y = rect.bottom() - 24.0;
        ui.painter().line_segment(
            [
                pos2(rect.left() + 14.0, meta_y - 6.0),
                pos2(rect.right() - 14.0, meta_y - 6.0),
            ],
            Stroke::new(1.0, LINE_SUBTLE),
        );
        ui.painter().text(
            pos2(body_x, meta_y),
            Align2::LEFT_TOP,
            format!("SEED {}", w.seed),
            mono_font(10.5),
            TEXT_MUTED,
        );
        let right_meta = if w.is_vanilla {
            "16×16 КУБЫ".into()
        } else {
            format!("{} TEX / {} 3D", w.custom_textures, w.custom_meshes)
        };
        ui.painter().text(
            pos2(rect.right() - 14.0, meta_y),
            Align2::RIGHT_TOP,
            right_meta,
            mono_font(10.5),
            TEXT_MUTED,
        );

        let border_col = if is_selected {
            ACCENT_FORGE
        } else if hover_t > 0.1 {
            LINE_STRONG
        } else {
            LINE_SUBTLE
        };
        let border_w = if is_selected { 1.6 } else { 1.0 };
        ui.painter().rect_stroke(
            rect,
            CornerRadius::same(9),
            Stroke::new(border_w, border_col),
            StrokeKind::Inside,
        );
    }

    fn draw_forge_tab(&mut self, ui: &mut Ui, ctx: &Context) {
        egui::Frame::NONE
            .inner_margin(Margin::symmetric(36, 28))
            .show(ui, |ui| {
                ui.label(
                    RichText::new("КУЗНИЦА МИРА")
                        .font(display_font(21.0))
                        .color(TEXT_BONE),
                );
                ui.add_space(4.0);
                ui.label(
                    RichText::new("Оставь промпт пустым для классического Minecraft 1.16.5 или опиши любую игру — движок перестроит геометрию, текстуры и физику.")
                        .font(sans_font(13.5))
                        .color(TEXT_SECONDARY),
                );
                ui.add_space(20.0);

                ui.columns(2, |cols| {
                    // Left Column: Synthesis Controls
                    egui::Frame::NONE
                        .fill(BG_PANEL)
                        .stroke(Stroke::new(1.0, LINE_SUBTLE))
                        .corner_radius(CornerRadius::same(10))
                        .inner_margin(Margin::same(22))
                        .show(&mut cols[0], |ui| {
                            ui.label(
                                RichText::new("НАЗВАНИЕ ПРОФИЛЯ И SEED")
                                    .font(mono_font(10.5))
                                    .color(TEXT_SECONDARY),
                            );
                            ui.add_space(6.0);
                            ui.horizontal(|ui| {
                                ui.add_sized(
                                    [ui.available_width() - 146.0, 36.0],
                                    egui::TextEdit::singleline(&mut self.forge_name)
                                        .margin(Margin::symmetric(10, 8))
                                        .hint_text("stalker_zone / vice_coast"),
                                );
                                ui.add_sized(
                                    [94.0, 36.0],
                                    egui::TextEdit::singleline(&mut self.forge_seed)
                                        .margin(Margin::symmetric(10, 8))
                                        .font(mono_font(12.5)),
                                );
                                let (dice_r, dice_resp) =
                                    ui.allocate_exact_size(vec2(36.0, 36.0), Sense::click());
                                ui.painter().rect_filled(
                                    dice_r,
                                    CornerRadius::same(6),
                                    if dice_resp.hovered() {
                                        BG_PANEL_HOVER
                                    } else {
                                        BG_RECESSED
                                    },
                                );
                                ui.painter().rect_stroke(
                                    dice_r,
                                    CornerRadius::same(6),
                                    Stroke::new(
                                        1.0,
                                        if dice_resp.hovered() {
                                            ACCENT_FORGE
                                        } else {
                                            LINE_STRONG
                                        },
                                    ),
                                    StrokeKind::Inside,
                                );
                                // Crisp geometric 5-pip vector die icon
                                let dc = dice_r.center();
                                let pip_col = if dice_resp.hovered() {
                                    ACCENT_FORGE_HI
                                } else {
                                    TEXT_BONE
                                };
                                for (px, py) in
                                    [(0.0, 0.0), (-5.0, -5.0), (5.0, -5.0), (-5.0, 5.0), (5.0, 5.0)]
                                {
                                    ui.painter()
                                        .circle_filled(pos2(dc.x + px, dc.y + py), 1.5, pip_col);
                                }

                                if dice_resp.clicked() {
                                    let rnd = (Instant::now().elapsed().subsec_nanos() % 899_999)
                                        + 100_000;
                                    self.forge_seed = rnd.to_string();
                                    self.cube_pulse = 0.95;
                                    self.cube_spin_boost = 2.4;
                                }
                            });

                            ui.add_space(16.0);
                            let p_low = self.forge_prompt.to_lowercase();
                            let is_van = p_low.trim().is_empty()
                                || ((p_low.contains("ванил") || p_low.contains("майнкрафт"))
                                    && !p_low.contains("гта")
                                    && !p_low.contains("марс"));

                            ui.horizontal(|ui| {
                                ui.label(
                                    RichText::new("ДИРЕКТИВА МИРА (ПРОМПТ)")
                                        .font(mono_font(10.5))
                                        .color(TEXT_SECONDARY),
                                );
                                ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                                    ui.label(
                                        RichText::new(if is_van {
                                            "VANILLA+ 1.16.5"
                                        } else {
                                            "CUSTOM PBR + 3D"
                                        })
                                        .font(mono_font(10.5))
                                        .color(if is_van { ACCENT_TURF } else { ACCENT_BRASS }),
                                    );
                                });
                            });
                            ui.add_space(6.0);

                            let te = ui.add_sized(
                                [ui.available_width(), 112.0],
                                egui::TextEdit::multiline(&mut self.forge_prompt)
                                    .margin(Margin::symmetric(12, 10))
                                    .hint_text(
                                        "Опиши мир, архитектуру, биомы, физику и атмосферу...",
                                    ),
                            );
                            if te.changed() {
                                self.cube_pulse = (self.cube_pulse + 0.22).min(1.0);
                                self.cube_spin_boost = 0.9;
                            }

                            ui.add_space(12.0);
                            ui.spacing_mut().button_padding = vec2(10.0, 6.0);
                            ui.horizontal_wrapped(|ui| {
                                let presets = [
                                    (
                                        "Классика 1.16.5",
                                        "classic_1_16_5",
                                        "обычный ванильный майнкрафт",
                                    ),
                                    (
                                        "Океанский мегаполис",
                                        "vice_ocean",
                                        "ГТА 6: неоновый мегаполис у океана на закате, трасса со спорткарами, гладкий пляж с 3D-пальмами и небоскрёбами",
                                    ),
                                    (
                                        "Колония на Марсе",
                                        "mars_colony",
                                        "Марс: научная колония с куполами, красная пустыня и низкая гравитация",
                                    ),
                                ];
                                for (title, slug, pr) in presets {
                                    if ui
                                        .button(
                                            RichText::new(title)
                                                .font(sans_font(12.0))
                                                .color(TEXT_SECONDARY),
                                        )
                                        .clicked()
                                    {
                                        self.forge_name = slug.into();
                                        self.forge_prompt = pr.into();
                                        self.cube_pulse = 0.9;
                                        self.cube_spin_boost = 1.6;
                                    }
                                }
                            });

                            ui.add_space(18.0);
                            let (btn_rect, btn_resp) = ui.allocate_exact_size(
                                vec2(ui.available_width(), 48.0),
                                Sense::click(),
                            );
                            draw_chamfered_button(
                                ui.painter(),
                                btn_rect,
                                if self.busy {
                                    "СИНТЕЗ И VULKAN-РЕНДЕР..."
                                } else {
                                    "СОЗДАТЬ И ОТРЕНДЕРИТЬ МИР"
                                },
                                if btn_resp.hovered() { 1.0 } else { 0.0 },
                                btn_resp.is_pointer_button_down_on(),
                                self.busy,
                            );

                            if btn_resp.clicked() && !self.busy {
                                self.busy = true;
                                let seed = self.forge_seed.parse::<u64>().unwrap_or(2026);
                                spawn_create_world_job(
                                    self.worker_tx.clone(),
                                    self.ai_addr.clone(),
                                    self.ai_port,
                                    self.forge_name.clone(),
                                    self.forge_prompt.clone(),
                                    seed,
                                );
                                ctx.request_repaint();
                            }
                        });

                    // Right Column: Interactive 3D Split-Cube TESSERA Viewport + Telemetry Console
                    egui::Frame::NONE
                        .fill(BG_PANEL)
                        .stroke(Stroke::new(1.0, LINE_SUBTLE))
                        .corner_radius(CornerRadius::same(10))
                        .inner_margin(Margin::same(22))
                        .show(&mut cols[1], |ui| {
                            ui.horizontal(|ui| {
                                ui.label(
                                    RichText::new("МАТРИЦА ЧАНКА 32×32×32 (ВРАЩАЙ МЫШЬЮ)")
                                        .font(mono_font(10.5))
                                        .color(TEXT_SECONDARY),
                                );
                            });
                            ui.add_space(8.0);

                            let (vp_rect, vp_resp) = ui.allocate_exact_size(
                                vec2(ui.available_width(), 204.0),
                                Sense::click_and_drag(),
                            );
                            if vp_resp.dragged() {
                                let d = vp_resp.drag_delta();
                                self.cube_yaw += d.x * 0.012;
                                self.cube_pitch = (self.cube_pitch + d.y * 0.012).clamp(-1.2, 1.2);
                            }

                            ui.painter()
                                .rect_filled(vp_rect, CornerRadius::same(8), BG_RECESSED);
                            ui.painter().rect_stroke(
                                vp_rect,
                                CornerRadius::same(8),
                                Stroke::new(1.0, LINE_SUBTLE),
                                StrokeKind::Inside,
                            );

                            draw_interactive_3d_tessera(
                                &ui.painter().with_clip_rect(vp_rect),
                                vp_rect,
                                self.cube_yaw,
                                self.cube_pitch,
                                self.cube_pulse + if self.busy { 0.5 } else { 0.0 },
                            );

                            ui.add_space(14.0);
                            egui::Frame::NONE
                                .fill(BG_RECESSED)
                                .stroke(Stroke::new(1.0, LINE_SUBTLE))
                                .corner_radius(CornerRadius::same(8))
                                .inner_margin(Margin::same(12))
                                .show(ui, |ui| {
                                    ui.set_min_width(ui.available_width());
                                    for line in &self.console_lines {
                                        let col = if line.starts_with("//") {
                                            ACCENT_FORGE_HI
                                        } else if line.contains("собран") {
                                            ACCENT_TURF
                                        } else {
                                            TEXT_SECONDARY
                                        };
                                        ui.label(RichText::new(line).font(mono_font(11.0)).color(col));
                                    }
                                });
                        });
                });
            });
    }

    fn draw_packs_tab(&mut self, ui: &mut Ui) {
        egui::Frame::NONE
            .inner_margin(Margin::symmetric(36, 28))
            .show(ui, |ui| {
                ui.label(
                    RichText::new("РЕСУРС-ПАКИ И ТЕКСТУРНЫЙ БАНК")
                        .font(display_font(21.0))
                        .color(TEXT_BONE),
                );
                ui.add_space(4.0);
                ui.label(
                    RichText::new("Прямое чтение .zip архивов без распаковки в Rust + 128-слойный GPU массив текстур для живой догрузки 64×64 PBR материалов.")
                        .font(sans_font(13.5))
                        .color(TEXT_SECONDARY),
                );
                ui.add_space(20.0);

                for p in &self.packs {
                    egui::Frame::NONE
                        .fill(BG_PANEL)
                        .stroke(Stroke::new(1.0, LINE_SUBTLE))
                        .corner_radius(CornerRadius::same(9))
                        .inner_margin(Margin::same(18))
                        .show(ui, |ui| {
                            ui.horizontal(|ui| {
                                let (ic_rect, _) =
                                    ui.allocate_exact_size(vec2(58.0, 58.0), Sense::hover());
                                ui.painter()
                                    .rect_filled(ic_rect, CornerRadius::same(7), BG_RECESSED);
                                if let Some(tex) = self.pack_textures.get(&p.filename) {
                                    let mut mesh = Mesh::with_texture(tex.id());
                                    mesh.add_rect_with_uv(
                                        ic_rect,
                                        Rect::from_min_max(pos2(0.0, 0.0), pos2(1.0, 1.0)),
                                        Color32::WHITE,
                                    );
                                    ui.painter().add(Shape::mesh(mesh));
                                }
                                ui.painter().rect_stroke(
                                    ic_rect,
                                    CornerRadius::same(7),
                                    Stroke::new(1.0, LINE_STRONG),
                                    StrokeKind::Inside,
                                );

                                ui.add_space(10.0);
                                ui.vertical(|ui| {
                                    ui.label(
                                        RichText::new(&p.filename)
                                            .font(sans_font(15.0))
                                            .color(TEXT_BONE),
                                    );
                                    ui.label(
                                        RichText::new(&p.description)
                                            .font(sans_font(12.5))
                                            .color(TEXT_SECONDARY),
                                    );
                                    ui.add_space(4.0);
                                    ui.label(
                                        RichText::new(format!(
                                            "pack_format {} (1.16.5)  ·  {:.2} МБ  ·  {} файлов  ·  {} текстур блоков PNG",
                                            p.pack_format,
                                            p.size_bytes as f64 / (1024.0 * 1024.0),
                                            p.total_entries,
                                            p.block_png_count
                                        ))
                                        .font(mono_font(11.0))
                                        .color(TEXT_MUTED),
                                    );
                                });

                                ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                                    ui.label(
                                        RichText::new("АКТИВЕН (ZIP DIRECT)")
                                            .font(mono_font(11.0))
                                            .color(ACCENT_TURF),
                                    );
                                });
                            });
                        });
                    ui.add_space(12.0);
                }
            });
    }

    fn draw_core_tab(&mut self, ui: &mut Ui) {
        egui::Frame::NONE
            .inner_margin(Margin::symmetric(36, 28))
            .show(ui, |ui| {
                ui.label(
                    RichText::new("ЯДРО ДВИЖКА И СОБСТВЕННЫЕ МОДЕЛИ")
                        .font(display_font(21.0))
                        .color(TEXT_BONE),
                );
                ui.add_space(4.0);
                ui.label(
                    RichText::new("100% нативный стек Rust (winit + wgpu Vulkan/DX12/Metal) + локальный Python/PyTorch сервер реального времени.")
                        .font(sans_font(13.5))
                        .color(TEXT_SECONDARY),
                );
                ui.add_space(20.0);

                for m in &self.models {
                    egui::Frame::NONE
                        .fill(BG_PANEL)
                        .stroke(Stroke::new(1.0, LINE_SUBTLE))
                        .corner_radius(CornerRadius::same(9))
                        .inner_margin(Margin::same(18))
                        .show(ui, |ui| {
                            ui.horizontal(|ui| {
                                ui.vertical(|ui| {
                                    ui.label(
                                        RichText::new(m.name)
                                            .font(sans_font(15.0))
                                            .color(TEXT_BONE),
                                    );
                                    ui.label(
                                        RichText::new(m.arch)
                                            .font(mono_font(11.5))
                                            .color(ACCENT_BRASS),
                                    );
                                    ui.add_space(3.0);
                                    ui.label(
                                        RichText::new(m.role)
                                            .font(sans_font(12.5))
                                            .color(TEXT_SECONDARY),
                                    );
                                });
                                ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                                    let badge = if m.has_weights {
                                        "ЧЕКПОИНТ .PT АКТИВЕН"
                                    } else {
                                        "LIVE SYNTH // ГОТОВ К ОБУЧЕНИЮ"
                                    };
                                    ui.label(
                                        RichText::new(badge)
                                            .font(mono_font(11.0))
                                            .color(ACCENT_TURF),
                                    );
                                });
                            });
                        });
                    ui.add_space(12.0);
                }
            });
    }
}

// ---------------- Custom GPU Vector & Mesh Painting Helpers ----------------

fn install_embedded_fonts_and_theme(ctx: &Context) {
    let mut fonts = FontDefinitions::default();
    fonts.font_data.insert(
        "manrope".into(),
        Arc::new(FontData::from_static(include_bytes!(
            "../assets/fonts/Manrope-Medium.ttf"
        ))),
    );
    fonts.font_data.insert(
        "jetbrains".into(),
        Arc::new(FontData::from_static(include_bytes!(
            "../assets/fonts/JetBrainsMono-Medium.ttf"
        ))),
    );
    fonts.font_data.insert(
        "unbounded".into(),
        Arc::new(FontData::from_static(include_bytes!(
            "../assets/fonts/Unbounded-Bold.ttf"
        ))),
    );

    fonts
        .families
        .entry(FontFamily::Proportional)
        .or_default()
        .insert(0, "manrope".into());
    fonts
        .families
        .entry(FontFamily::Monospace)
        .or_default()
        .insert(0, "jetbrains".into());
    fonts
        .families
        .entry(FontFamily::Name("Display".into()))
        .or_default()
        .push("unbounded".into());

    ctx.set_fonts(fonts);

    let mut style = (*ctx.style()).clone();
    let mut vis = egui::Visuals::dark();
    vis.panel_fill = BG_OBSIDIAN;
    vis.window_fill = BG_PANEL;
    vis.extreme_bg_color = BG_RECESSED;
    vis.widgets.noninteractive.bg_fill = BG_PANEL;
    vis.widgets.noninteractive.fg_stroke = Stroke::new(1.0, TEXT_BONE);
    vis.widgets.inactive.bg_fill = BG_RECESSED;
    vis.widgets.inactive.bg_stroke = Stroke::new(1.0, LINE_STRONG);
    vis.widgets.inactive.fg_stroke = Stroke::new(1.0, TEXT_BONE);
    vis.widgets.hovered.bg_fill = BG_PANEL_HOVER;
    vis.widgets.hovered.bg_stroke = Stroke::new(1.0, ACCENT_FORGE);
    vis.widgets.active.bg_fill = BG_PANEL_HOVER;
    vis.widgets.active.bg_stroke = Stroke::new(1.2, ACCENT_FORGE_HI);
    vis.selection.bg_fill = Color32::from_rgba_unmultiplied(224, 90, 43, 72);
    vis.selection.stroke = Stroke::new(1.0, ACCENT_FORGE);
    style.visuals = vis;
    ctx.set_style(style);
}

#[inline]
fn display_font(size: f32) -> FontId {
    FontId::new(size, FontFamily::Name("Display".into()))
}

#[inline]
fn sans_font(size: f32) -> FontId {
    FontId::new(size, FontFamily::Proportional)
}

#[inline]
fn mono_font(size: f32) -> FontId {
    FontId::new(size, FontFamily::Monospace)
}

fn compute_cover_uv(tex_size: Vec2, target_size: Vec2) -> Rect {
    let tex_aspect = (tex_size.x / tex_size.y.max(1.0)).max(0.1);
    let dst_aspect = (target_size.x / target_size.y.max(1.0)).max(0.1);
    if dst_aspect > tex_aspect {
        let h = tex_aspect / dst_aspect;
        let pad = (1.0 - h) * 0.45;
        Rect::from_min_max(pos2(0.0, pad), pos2(1.0, pad + h))
    } else {
        let w = dst_aspect / tex_aspect;
        let pad = (1.0 - w) * 0.5;
        Rect::from_min_max(pos2(pad, 0.0), pos2(pad + w, 1.0))
    }
}

/// Multi-stop 3x3 GPU vertex-shaded obsidian vignette over the Hero 3D screenshot.
fn paint_hero_vignette_mesh(painter: &Painter, r: Rect) {
    let xs = [r.left(), r.left() + r.width() * 0.55, r.right()];
    let ys = [r.top(), r.top() + r.height() * 0.48, r.bottom()];

    let alphas: [[u8; 3]; 3] = [
        [205, 88, 45],
        [222, 118, 56],
        [250, 238, 215],
    ];

    let mut mesh = Mesh::default();
    for iy in 0..3 {
        for ix in 0..3 {
            let a = alphas[iy][ix];
            mesh.colored_vertex(
                pos2(xs[ix], ys[iy]),
                Color32::from_rgba_unmultiplied(11, 12, 14, a),
            );
        }
    }
    for iy in 0..2u32 {
        for ix in 0..2u32 {
            let i0 = iy * 3 + ix;
            let i1 = i0 + 1;
            let i2 = i0 + 4;
            let i3 = i0 + 3;
            mesh.add_triangle(i0, i1, i2);
            mesh.add_triangle(i0, i2, i3);
        }
    }
    painter.add(Shape::mesh(mesh));
}

/// Custom Chamfered Mechanical Trigger Polygon (diagonal cut bottom-right corner).
fn draw_chamfered_button(
    painter: &Painter,
    rect: Rect,
    label: &str,
    hover_t: f32,
    pressed: bool,
    busy: bool,
) {
    let offset_y = if pressed { 1.5 } else { -1.2 * hover_t };
    let r = rect.translate(vec2(0.0, offset_y));
    let cut = 11.0;

    let pts = vec![
        r.left_top(),
        r.right_top(),
        pos2(r.right(), r.bottom() - cut),
        pos2(r.right() - cut, r.bottom()),
        r.left_bottom(),
    ];

    let fill = if busy {
        Color32::from_rgb(38, 42, 50)
    } else if hover_t > 0.05 {
        ACCENT_FORGE_HI
    } else {
        ACCENT_FORGE
    };

    painter.add(Shape::convex_polygon(
        pts.clone(),
        fill,
        Stroke::new(1.0, Color32::from_rgba_unmultiplied(255, 255, 255, 38)),
    ));

    painter.text(
        r.center(),
        Align2::CENTER_CENTER,
        label,
        display_font(12.5),
        Color32::WHITE,
    );
}

fn draw_nav_vector_icon(painter: &Painter, tab: NavTab, c: Pos2, col: Color32) {
    let s = Stroke::new(1.5, col);
    match tab {
        NavTab::Worlds => {
            // Isometric hexagon cube
            let r = 7.0;
            let pts = [
                pos2(c.x, c.y - r),
                pos2(c.x + r * 0.86, c.y - r * 0.5),
                pos2(c.x + r * 0.86, c.y + r * 0.5),
                pos2(c.x, c.y + r),
                pos2(c.x - r * 0.86, c.y + r * 0.5),
                pos2(c.x - r * 0.86, c.y - r * 0.5),
            ];
            for i in 0..6 {
                painter.line_segment([pts[i], pts[(i + 1) % 6]], s);
            }
            painter.line_segment([c, pts[1]], s);
            painter.line_segment([c, pts[3]], s);
            painter.line_segment([c, pts[5]], s);
        }
        NavTab::Forge => {
            let box_r = Rect::from_center_size(c, vec2(11.0, 11.0));
            painter.rect_stroke(box_r, CornerRadius::same(2), s, StrokeKind::Inside);
            painter.line_segment([pos2(c.x, c.y - 8.0), pos2(c.x, c.y + 8.0)], s);
            painter.line_segment([pos2(c.x - 8.0, c.y), pos2(c.x + 8.0, c.y)], s);
        }
        NavTab::Packs => {
            for dx in [-3.5, 3.5] {
                for dy in [-3.5, 3.5] {
                    painter.rect_stroke(
                        Rect::from_center_size(pos2(c.x + dx, c.y + dy), vec2(5.0, 5.0)),
                        CornerRadius::same(1),
                        s,
                        StrokeKind::Inside,
                    );
                }
            }
        }
        NavTab::Core => {
            painter.rect_stroke(
                Rect::from_center_size(c, vec2(10.0, 10.0)),
                CornerRadius::same(2),
                s,
                StrokeKind::Inside,
            );
            painter.circle_filled(c, 2.0, col);
        }
    }
}

/// Renders the interactive 3D 2x2x2 Split-Cube TESSERA directly via GPU convex polygons.
fn draw_interactive_3d_tessera(
    painter: &Painter,
    rect: Rect,
    yaw: f32,
    pitch: f32,
    pulse: f32,
) {
    let center = rect.center();
    let gap = 0.68 + pulse * 0.34;
    let half = 0.50;
    let scale = 38.0;

    // Soft molten amber core aura behind the split cube
    for i in (1..=6).rev() {
        let t = i as f32 / 6.0;
        let rad = (26.0 + pulse * 20.0) * t * 1.85;
        let alpha = ((1.0 - t) * 58.0 + 8.0) as u8;
        painter.circle_filled(
            center,
            rad,
            Color32::from_rgba_unmultiplied(224, 90, 43, alpha),
        );
    }

    let verts: [[f32; 3]; 8] = [
        [-1.0, -1.0, -1.0],
        [1.0, -1.0, -1.0],
        [1.0, 1.0, -1.0],
        [-1.0, 1.0, -1.0],
        [-1.0, -1.0, 1.0],
        [1.0, -1.0, 1.0],
        [1.0, 1.0, 1.0],
        [-1.0, 1.0, 1.0],
    ];
    // (vertex_indices, local_normal, directional_shade)
    let faces: [([usize; 4], [f32; 3], f32); 6] = [
        ([4, 5, 6, 7], [0.0, 0.0, 1.0], 0.96),
        ([1, 0, 3, 2], [0.0, 0.0, -1.0], 0.72),
        ([5, 1, 2, 6], [1.0, 0.0, 0.0], 0.88),
        ([0, 4, 7, 3], [-1.0, 0.0, 0.0], 0.68),
        ([3, 7, 6, 2], [0.0, 1.0, 0.0], 1.22),
        ([0, 1, 5, 4], [0.0, -1.0, 0.0], 0.54),
    ];

    let (sy, cy) = yaw.sin_cos();
    let (sp, cp) = pitch.sin_cos();
    let rot = |x: f32, y: f32, z: f32| -> [f32; 3] {
        let x1 = x * cy - z * sy;
        let z1 = x * sy + z * cy;
        let y2 = y * cp - z1 * sp;
        let z2 = y * sp + z1 * cp;
        [x1, y2, z2]
    };

    let mut quads: Vec<(f32, [Pos2; 4], Color32, Color32)> = Vec::with_capacity(48);

    for &ox in &[-1.0f32, 1.0] {
        for &oy in &[-1.0f32, 1.0] {
            for &oz in &[-1.0f32, 1.0] {
                let tv: [[f32; 3]; 8] = std::array::from_fn(|i| {
                    rot(
                        ox * gap + verts[i][0] * half,
                        oy * gap + verts[i][1] * half,
                        oz * gap + verts[i][2] * half,
                    )
                });

                for &(idx, norm, shade) in &faces {
                    let p0 = tv[idx[0]];
                    let p1 = tv[idx[1]];
                    let p2 = tv[idx[2]];
                    let p3 = tv[idx[3]];

                    let s0 = pos2(center.x + p0[0] * scale, center.y - p0[1] * scale);
                    let s1 = pos2(center.x + p1[0] * scale, center.y - p1[1] * scale);
                    let s2 = pos2(center.x + p2[0] * scale, center.y - p2[1] * scale);
                    let s3 = pos2(center.x + p3[0] * scale, center.y - p3[1] * scale);

                    let cross = (s1.x - s0.x) * (s2.y - s0.y) - (s1.y - s0.y) * (s2.x - s0.x);
                    if cross >= 0.0 {
                        continue;
                    }

                    // Inner seam faces point toward origin (dot(octant, normal) < 0) -> glowing molten amber!
                    let dot_oct = ox * norm[0] + oy * norm[1] + oz * norm[2];
                    let (fill, stroke) = if dot_oct < -0.5 {
                        (
                            Color32::from_rgb(218, 92, 38),
                            Color32::from_rgb(252, 156, 84),
                        )
                    } else {
                        let base = (48.0 * shade).clamp(24.0, 78.0) as u8;
                        (
                            Color32::from_rgb(base, base + 4, base + 9),
                            Color32::from_rgb(82, 90, 104),
                        )
                    };

                    let z_avg = (p0[2] + p1[2] + p2[2] + p3[2]) * 0.25;
                    quads.push((z_avg, [s0, s1, s2, s3], fill, stroke));
                }
            }
        }
    }

    quads.sort_by(|a, b| a.0.total_cmp(&b.0));

    for (_, pts, fill, stroke) in quads {
        painter.add(Shape::convex_polygon(
            pts.to_vec(),
            fill,
            Stroke::new(1.15, stroke),
        ));
    }
}

fn truncate_chars(s: &str, max_chars: usize) -> String {
    let count = s.chars().count();
    if count <= max_chars {
        s.to_string()
    } else {
        let head: String = s.chars().take(max_chars.saturating_sub(1)).collect();
        format!("{}…", head)
    }
}
