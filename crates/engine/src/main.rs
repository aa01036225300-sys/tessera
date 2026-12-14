//! NeuroCraft Voxel Engine executable.
//!
//! Starts in crisp `VanillaPlus` Minecraft style by default, and live-morphs meshes, textures,
//! terrain smoothness, and PBR shaders whenever the Python Neural Core instructs it!

mod camera;
mod renderer;

use camera::Camera;
use glam::{DVec3, Vec3};
use neurocraft_engine_core::ai_bridge::{AiBridge, apply_manifest_to_world};
use neurocraft_engine_core::block::BlockStateId;
use neurocraft_engine_core::coords::{BlockPos, ChunkPos};
use neurocraft_engine_core::physics::PhysicsBody;
use neurocraft_engine_core::tick::{TICK_DT_SECS, TickLoop};
use neurocraft_engine_core::world::World;
use neurocraft_protocol::{ClientToAiMsg, PlayerEvent, RenderMode, WorldManifest};
use renderer::{VoxelGpuCore, render_headless_png};
use std::collections::HashSet;
use std::fs;
use std::sync::Arc;
use std::time::{Duration, Instant};
use winit::application::ApplicationHandler;
use winit::dpi::PhysicalSize;
use winit::event::{DeviceEvent, DeviceId, ElementState, MouseButton, WindowEvent};
use winit::event_loop::{ActiveEventLoop, ControlFlow, EventLoop};
use winit::keyboard::{KeyCode, PhysicalKey};
use winit::window::{CursorGrabMode, Window, WindowId};

struct CliArgs {
    ai_addr: Option<String>,
    manifest_path: Option<String>,
    resource_pack: Option<String>,
    prompt: String,
    world_name: String,
    headless_shot: Option<String>,
    simulate_ticks: u32,
}

impl CliArgs {
    fn parse() -> Self {
        let mut args = std::env::args().skip(1);
        let mut out = Self {
            ai_addr: None,
            manifest_path: None,
            resource_pack: None,
            prompt: "обычный ванильный майнкрафт".into(),
            world_name: "vanilla_world".into(),
            headless_shot: None,
            simulate_ticks: 3,
        };
        while let Some(arg) = args.next() {
            match arg.as_str() {
                "--ai" | "--connect" => out.ai_addr = args.next(),
                "--manifest" => out.manifest_path = args.next(),
                "--resource-pack" => out.resource_pack = args.next(),
                "--prompt" => {
                    if let Some(p) = args.next() {
                        out.prompt = p;
                    }
                }
                "--world" => {
                    if let Some(w) = args.next() {
                        out.world_name = w;
                    }
                }
                "--headless-shot" => out.headless_shot = args.next(),
                "--simulate-ticks" => {
                    if let Some(n) = args.next().and_then(|v| v.parse().ok()) {
                        out.simulate_ticks = n;
                    }
                }
                _ => {}
            }
        }
        out
    }
}

struct EngineSession {
    world: World,
    player: PhysicsBody,
    camera: Camera,
    tick_loop: TickLoop,
    ai: Option<AiBridge>,
    requested_chunks: HashSet<ChunkPos>,
    pending_events: Vec<PlayerEvent>,
    selected_block: BlockStateId,
    last_player_chunk: ChunkPos,
    start_instant: Instant,
    last_frame_instant: Instant,
}

impl EngineSession {
    fn new(cli: &CliArgs) -> Self {
        let mut world = World::new();
        if let Some(rp_dir) = &cli.resource_pack {
            let loaded = world
                .textures
                .load_minecraft_resource_pack_dir(std::path::Path::new(rp_dir));
            log::info!(
                "Loaded {} block PNG textures from resource pack '{}'",
                loaded,
                rp_dir
            );
        }
        let mut spawn = DVec3::new(-10.0, 19.0, -30.0);

        if let Some(path) = &cli.manifest_path {
            if let Ok(raw) = fs::read_to_string(path) {
                if let Ok(manifest) = serde_json::from_str::<WorldManifest>(&raw) {
                    log::info!(
                        "Loaded WorldManifest '{}' (mode: {:?}, theme: {})",
                        manifest.world_name,
                        manifest.graphics.mode,
                        manifest.theme_summary
                    );
                    spawn = DVec3::from_array(manifest.spawn_pos);
                    apply_manifest_to_world(&mut world, manifest);
                }
            }
        }

        let ai = if let Some(addr) = &cli.ai_addr {
            match AiBridge::connect(addr) {
                Ok(bridge) => {
                    log::info!("Connected to Python Neural Core at {}", addr);
                    if cli.manifest_path.is_none() {
                        bridge.send(ClientToAiMsg::InitWorld {
                            world_name: cli.world_name.clone(),
                            prompt: cli.prompt.clone(),
                            seed: 2026,
                        });
                    }
                    Some(bridge)
                }
                Err(e) => {
                    log::warn!(
                        "Could not connect to AI server at {} ({}); loading Vanilla+ scene",
                        addr,
                        e
                    );
                    None
                }
            }
        } else {
            None
        };

        if ai.is_none() {
            world.populate_vanilla_plus_scene(2);
        }

        let mut player = PhysicsBody::new_player(spawn);
        player.flying = true;

        let mut camera = Camera::default();
        camera.eye = player.interpolated_eye_pos(1.0);
        camera.yaw = 0.85;
        camera.pitch = -0.22;

        let (initial_chunk, _, _, _) = BlockPos::from_dvec3_floor(spawn).to_chunk_and_local();

        let mut session = Self {
            world,
            player,
            camera,
            tick_loop: TickLoop::new(),
            ai,
            requested_chunks: HashSet::new(),
            pending_events: Vec::new(),
            selected_block: BlockStateId(16), // Oak Planks by default
            last_player_chunk: initial_chunk,
            start_instant: Instant::now(),
            last_frame_instant: Instant::now(),
        };
        session.request_nearby_chunks(2, 2);
        session
    }

    fn request_nearby_chunks(&mut self, horiz_radius: i32, vert_max: i32) {
        let Some(ai) = &self.ai else {
            return;
        };
        let (center, _, _, _) =
            BlockPos::from_dvec3_floor(self.player.position).to_chunk_and_local();
        let mut batch = Vec::new();
        for cy in 0..=vert_max {
            for cz in (center.z - horiz_radius)..=(center.z + horiz_radius) {
                for cx in (center.x - horiz_radius)..=(center.x + horiz_radius) {
                    let cpos = ChunkPos::new(cx, cy, cz);
                    if self.requested_chunks.insert(cpos) {
                        batch.push(cpos.to_array());
                    }
                }
            }
        }
        if !batch.is_empty() {
            ai.send(ClientToAiMsg::RequestChunks { chunks: batch });
        }
    }

    fn send_live_prompt(&mut self, prompt_text: &str) {
        log::info!("Sending live morph prompt to AI: '{}'", prompt_text);
        self.pending_events.push(PlayerEvent::ChatPrompt {
            message: prompt_text.to_string(),
        });
    }

    fn break_target_block(&mut self) {
        let dir = self.camera.forward();
        if let Some(hit) = self.world.raycast(self.camera.eye, dir, 9.0) {
            let old = self.world.set_block(hit.block_pos, BlockStateId::AIR);
            if !old.is_air() {
                self.pending_events.push(PlayerEvent::BlockBroken {
                    pos: hit.block_pos.to_array(),
                    old_block_id: old.0,
                });
            }
        }
    }

    fn place_target_block(&mut self) {
        let dir = self.camera.forward();
        if let Some(hit) = self.world.raycast(self.camera.eye, dir, 9.0) {
            let target = hit.adjacent_pos;
            self.world.set_block(target, self.selected_block);
            self.pending_events.push(PlayerEvent::BlockPlaced {
                pos: target.to_array(),
                new_block_id: self.selected_block.0,
            });
        }
    }

    fn step_frame(&mut self, keys: &HashSet<KeyCode>) {
        let now = Instant::now();
        let elapsed = now.saturating_duration_since(self.last_frame_instant);
        self.last_frame_instant = now;

        if let Some(ai) = &self.ai {
            ai.poll_and_apply(&mut self.world, 96);
        }

        let (ticks, partial_tick) = self.tick_loop.advance(elapsed);
        let speed = if keys.contains(&KeyCode::ControlLeft) {
            16.0
        } else if self.player.flying {
            10.5
        } else {
            5.6
        };

        let mut move_dir = Vec3::ZERO;
        if keys.contains(&KeyCode::KeyW) {
            move_dir += self.camera.forward_flat();
        }
        if keys.contains(&KeyCode::KeyS) {
            move_dir -= self.camera.forward_flat();
        }
        if keys.contains(&KeyCode::KeyD) {
            move_dir += self.camera.right_flat();
        }
        if keys.contains(&KeyCode::KeyA) {
            move_dir -= self.camera.right_flat();
        }
        if move_dir.length_squared() > 0.0 {
            move_dir = move_dir.normalize() * speed;
        }
        if self.player.flying {
            if keys.contains(&KeyCode::Space) {
                move_dir.y += speed;
            }
            if keys.contains(&KeyCode::ShiftLeft) {
                move_dir.y -= speed;
            }
        }
        let jump = keys.contains(&KeyCode::Space);

        for _ in 0..ticks {
            self.player.step(&self.world, move_dir, jump, TICK_DT_SECS);

            let (cur_chunk, _, _, _) =
                BlockPos::from_dvec3_floor(self.player.position).to_chunk_and_local();
            if cur_chunk != self.last_player_chunk {
                self.last_player_chunk = cur_chunk;
                self.pending_events.push(PlayerEvent::EnteredChunk {
                    chunk_pos: cur_chunk.to_array(),
                });
                self.request_nearby_chunks(2, 2);
            }

            if let Some(ai) = &self.ai {
                if !self.pending_events.is_empty() || self.tick_loop.tick_count % 5 == 0 {
                    let events = std::mem::take(&mut self.pending_events);
                    let look = self.camera.forward();
                    ai.send(ClientToAiMsg::PlayerTick {
                        tick: self.tick_loop.tick_count,
                        position: self.player.position.to_array(),
                        velocity: self.player.velocity.to_array(),
                        look_dir: look.to_array(),
                        events,
                    });
                }
            } else {
                self.pending_events.clear();
            }
        }

        self.camera.eye = self.player.interpolated_eye_pos(partial_tick);
    }
}

struct WindowApp {
    session: EngineSession,
    window: Option<Arc<Window>>,
    surface: Option<wgpu::Surface<'static>>,
    surface_config: Option<wgpu::SurfaceConfiguration>,
    gpu: Option<VoxelGpuCore>,
    keys: HashSet<KeyCode>,
    cursor_grabbed: bool,
}

impl WindowApp {
    fn new(session: EngineSession) -> Self {
        Self {
            session,
            window: None,
            surface: None,
            surface_config: None,
            gpu: None,
            keys: HashSet::new(),
            cursor_grabbed: false,
        }
    }

    fn set_cursor_grab(&mut self, grab: bool) {
        let Some(win) = &self.window else { return };
        if grab {
            let _ = win
                .set_cursor_grab(CursorGrabMode::Locked)
                .or_else(|_| win.set_cursor_grab(CursorGrabMode::Confined));
            win.set_cursor_visible(false);
            self.cursor_grabbed = true;
        } else {
            let _ = win.set_cursor_grab(CursorGrabMode::None);
            win.set_cursor_visible(true);
            self.cursor_grabbed = false;
        }
    }
}

impl ApplicationHandler for WindowApp {
    fn resumed(&mut self, event_loop: &ActiveEventLoop) {
        if self.window.is_some() {
            return;
        }
        let attrs = Window::default_attributes()
            .with_title("NeuroCraft Engine (Vanilla+ <-> Live AI Custom Game Morphing)")
            .with_inner_size(PhysicalSize::new(1280, 720));

        let window = Arc::new(
            event_loop
                .create_window(attrs)
                .expect("Failed to create game window"),
        );

        let instance = wgpu::Instance::default();
        let surface = instance
            .create_surface(window.clone())
            .expect("Failed to create wgpu surface");

        let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
            power_preference: wgpu::PowerPreference::HighPerformance,
            compatible_surface: Some(&surface),
            force_fallback_adapter: false,
        }))
        .expect("No suitable GPU adapter found");

        let (device, queue) = pollster::block_on(adapter.request_device(
            &wgpu::DeviceDescriptor {
                label: Some("neurocraft_gpu_device"),
                required_features: wgpu::Features::empty(),
                required_limits: wgpu::Limits::default(),
                memory_hints: wgpu::MemoryHints::Performance,
            },
            None,
        ))
        .expect("Failed to create GPU device");

        let size = window.inner_size();
        let caps = surface.get_capabilities(&adapter);
        let format = caps
            .formats
            .iter()
            .copied()
            .find(|f| f.is_srgb())
            .unwrap_or(caps.formats[0]);

        let config = wgpu::SurfaceConfiguration {
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
            format,
            width: size.width.max(1),
            height: size.height.max(1),
            present_mode: wgpu::PresentMode::AutoVsync,
            alpha_mode: caps.alpha_modes[0],
            view_formats: vec![],
            desired_maximum_frame_latency: 2,
        };
        surface.configure(&device, &config);

        let gpu = VoxelGpuCore::new(device, queue, format, config.width, config.height);

        self.window = Some(window);
        self.surface = Some(surface);
        self.surface_config = Some(config);
        self.gpu = Some(gpu);
    }

    fn window_event(
        &mut self,
        event_loop: &ActiveEventLoop,
        _window_id: WindowId,
        event: WindowEvent,
    ) {
        match event {
            WindowEvent::CloseRequested => event_loop.exit(),
            WindowEvent::Resized(new_size) => {
                if let (Some(surface), Some(cfg), Some(gpu)) =
                    (&self.surface, &mut self.surface_config, &mut self.gpu)
                {
                    if new_size.width > 0 && new_size.height > 0 {
                        cfg.width = new_size.width;
                        cfg.height = new_size.height;
                        surface.configure(&gpu.device, cfg);
                        gpu.resize_depth(cfg.width, cfg.height);
                    }
                }
            }
            WindowEvent::KeyboardInput { event, .. } => {
                if let PhysicalKey::Code(code) = event.physical_key {
                    match event.state {
                        ElementState::Pressed => {
                            if code == KeyCode::Escape {
                                if self.cursor_grabbed {
                                    self.set_cursor_grab(false);
                                } else {
                                    event_loop.exit();
                                }
                            } else if code == KeyCode::KeyF && !event.repeat {
                                self.session.player.flying = !self.session.player.flying;
                            } else if code == KeyCode::KeyV && !event.repeat {
                                // Live morph back to Vanilla+ Minecraft!
                                self.session
                                    .send_live_prompt("сделай обычный ванильный майнкрафт");
                            } else if code == KeyCode::KeyG && !event.repeat {
                                // Live morph into GTA 6 Custom PBR + 3D Meshes!
                                self.session.send_live_prompt(
                                    "сделай ГТА 6 неоновый город со спорткарами, 3D пальмами и PBR текстурами",
                                );
                            } else {
                                if let Some(slot) = digit_to_block(code) {
                                    self.session.selected_block = BlockStateId(slot);
                                }
                                self.keys.insert(code);
                            }
                        }
                        ElementState::Released => {
                            self.keys.remove(&code);
                        }
                    }
                }
            }
            WindowEvent::MouseInput { state, button, .. } => {
                if state == ElementState::Pressed {
                    if !self.cursor_grabbed {
                        self.set_cursor_grab(true);
                    } else {
                        match button {
                            MouseButton::Left => self.session.break_target_block(),
                            MouseButton::Right => self.session.place_target_block(),
                            _ => {}
                        }
                    }
                }
            }
            WindowEvent::RedrawRequested => {
                self.session.step_frame(&self.keys);
                let (focus_chunk, _, _, _) =
                    BlockPos::from_dvec3_floor(self.session.player.position).to_chunk_and_local();

                if let (Some(surface), Some(cfg), Some(gpu)) =
                    (&self.surface, &self.surface_config, &mut self.gpu)
                {
                    gpu.sync_world_meshes(&mut self.session.world, focus_chunk, 24);
                    match surface.get_current_texture() {
                        Ok(frame) => {
                            let view = frame
                                .texture
                                .create_view(&wgpu::TextureViewDescriptor::default());
                            let elapsed = self.session.start_instant.elapsed().as_secs_f32();
                            gpu.render_to_view(
                                &view,
                                &self.session.camera,
                                &self.session.world.environment,
                                &self.session.world.graphics,
                                elapsed,
                            );
                            frame.present();
                        }
                        Err(wgpu::SurfaceError::Lost | wgpu::SurfaceError::Outdated) => {
                            surface.configure(&gpu.device, cfg);
                        }
                        Err(e) => log::warn!("Surface acquire error: {:?}", e),
                    }
                }

                if let Some(win) = &self.window {
                    win.request_redraw();
                }
            }
            _ => {}
        }
    }

    fn device_event(
        &mut self,
        _event_loop: &ActiveEventLoop,
        _device_id: DeviceId,
        event: DeviceEvent,
    ) {
        if self.cursor_grabbed {
            if let DeviceEvent::MouseMotion { delta: (dx, dy) } = event {
                self.session
                    .camera
                    .rotate_mouse(dx as f32, dy as f32, 0.0024);
            }
        }
    }
}

fn digit_to_block(code: KeyCode) -> Option<u16> {
    match code {
        KeyCode::Digit1 => Some(3),  // Grass Block
        KeyCode::Digit2 => Some(1),  // Cobblestone
        KeyCode::Digit3 => Some(16), // Oak Planks
        KeyCode::Digit4 => Some(13), // Wood Log
        KeyCode::Digit5 => Some(9),  // Glass
        KeyCode::Digit6 => Some(10), // Magenta Neon / Lantern
        KeyCode::Digit7 => Some(11), // Cyan Neon / Lantern
        KeyCode::Digit8 => Some(12), // Chrome / Iron
        KeyCode::Digit9 => Some(4),  // Sand
        _ => None,
    }
}

fn main() {
    env_logger::Builder::from_env(env_logger::Env::default().default_filter_or("info")).init();
    let cli = CliArgs::parse();
    let mut session = EngineSession::new(&cli);

    if let Some(out_png) = &cli.headless_shot {
        let expected = session.requested_chunks.len();
        if let Some(ai) = &session.ai {
            let deadline = Instant::now() + Duration::from_secs(6);
            while Instant::now() < deadline {
                ai.poll_and_apply(&mut session.world, 256);
                if session.world.chunk_count() >= expected {
                    break;
                }
                std::thread::sleep(Duration::from_millis(20));
            }

            // Simulate live gameplay ticks so the AI Progressive Painter streams extra detail & props on the fly!
            for t in 1..=cli.simulate_ticks {
                ai.send(ClientToAiMsg::PlayerTick {
                    tick: (t * 10) as u64,
                    position: session.player.position.to_array(),
                    velocity: [0.0, 0.0, 0.0],
                    look_dir: session.camera.forward().to_array(),
                    events: vec![],
                });
                std::thread::sleep(Duration::from_millis(60));
                ai.poll_and_apply(&mut session.world, 256);
            }
        }

        if session.world.graphics.mode == RenderMode::VanillaPlus {
            session.camera.eye = DVec3::new(-3.2, 18.8, -28.8);
            session.camera.yaw = 0.90;
            session.camera.pitch = -0.22;
        } else {
            session.camera.eye = DVec3::new(-18.5, 21.5, -28.5);
            session.camera.yaw = 0.72;
            session.camera.pitch = -0.10;
        }

        match render_headless_png(&mut session.world, &session.camera, 1280, 720, out_png) {
            Ok((chunks, tris)) => {
                println!(
                    "Rendered {:?} frame to '{}' ({} non-empty cubic chunks, {} triangles)",
                    session.world.graphics.mode, out_png, chunks, tris
                );
            }
            Err(e) => {
                eprintln!("Headless GPU render failed: {}", e);
                std::process::exit(1);
            }
        }
        return;
    }

    let event_loop = EventLoop::new().expect("Failed to initialize window event loop");
    event_loop.set_control_flow(ControlFlow::Poll);
    let mut app = WindowApp::new(session);
    event_loop.run_app(&mut app).expect("Engine event loop error");
}
