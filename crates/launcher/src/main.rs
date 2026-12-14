//! TESSERA Native Desktop Launcher (`winit` + `wgpu` Vulkan/DX12/Metal + `egui-wgpu`).
//!
//! Compiles into a single standalone native desktop executable with embedded Cyrillic fonts
//! and GPU-rendered UI — zero browser, zero WebView, zero HTML/CSS/JS.

mod data;
mod ui;

use data::DecodedRgba;
use egui_wgpu::ScreenDescriptor;
use neurocraft_protocol::{AiToClientMsg, ClientToAiMsg, WorldManifest, read_frame, write_frame};
use std::fs;
use std::io::{self, BufReader, BufWriter};
use std::net::TcpStream;
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::sync::Arc;
use std::thread;
use std::time::Duration;
use ui::{NavTab, TesseraLauncherApp};
use winit::application::ApplicationHandler;
use winit::dpi::PhysicalSize;
use winit::event::WindowEvent;
use winit::event_loop::{ActiveEventLoop, ControlFlow, EventLoop};
use winit::window::{Icon, Theme, Window, WindowId};

struct CliArgs {
    cli_batch: bool,
    render_ui_shots: Option<String>,
    world_name: String,
    prompt: Option<String>,
    resource_pack: Option<String>,
    seed: u64,
    ai_port: u16,
    manifest_only: bool,
    headless_shot: Option<String>,
}

impl CliArgs {
    fn parse() -> Self {
        let mut iter = std::env::args().skip(1);
        let mut out = Self {
            cli_batch: false,
            render_ui_shots: None,
            world_name: "gta6_vice_world".into(),
            prompt: None,
            resource_pack: None,
            seed: 2026,
            ai_port: 7878,
            manifest_only: false,
            headless_shot: None,
        };

        while let Some(arg) = iter.next() {
            match arg.as_str() {
                "--render-ui-shots" => out.render_ui_shots = iter.next(),
                "--cli" => out.cli_batch = true,
                "--world" => {
                    if let Some(w) = iter.next() {
                        out.world_name = w;
                    }
                }
                "--prompt" => {
                    out.cli_batch = true;
                    out.prompt = iter.next();
                }
                "--resource-pack" => out.resource_pack = iter.next(),
                "--seed" => {
                    if let Some(s) = iter.next().and_then(|v| v.parse().ok()) {
                        out.seed = s;
                    }
                }
                "--port" => {
                    if let Some(p) = iter.next().and_then(|v| v.parse().ok()) {
                        out.ai_port = p;
                    }
                }
                "--manifest-only" => {
                    out.cli_batch = true;
                    out.manifest_only = true;
                }
                "--headless-shot" => {
                    out.cli_batch = true;
                    out.headless_shot = iter.next();
                }
                _ => {}
            }
        }
        out
    }
}

pub(crate) fn has_desktop_display() -> bool {
    cfg!(target_os = "windows")
        || cfg!(target_os = "macos")
        || std::env::var_os("DISPLAY").is_some()
        || std::env::var_os("WAYLAND_DISPLAY").is_some()
}

pub(crate) fn ensure_ai_server_running(addr: &str, port: u16) -> io::Result<Option<Child>> {
    if TcpStream::connect(addr).is_ok() {
        return Ok(None);
    }
    let script = [
        PathBuf::from("ai_core/server.py"),
        PathBuf::from("../../ai_core/server.py"),
    ]
    .into_iter()
    .find(|p| p.exists())
    .ok_or_else(|| io::Error::new(io::ErrorKind::NotFound, "ai_core/server.py not found"))?;

    let py_bin = if cfg!(target_os = "windows") {
        "python"
    } else {
        "python3"
    };
    let mut child = Command::new(py_bin)
        .arg(&script)
        .arg("--port")
        .arg(port.to_string())
        .stdout(Stdio::inherit())
        .stderr(Stdio::inherit())
        .spawn()?;

    for _ in 0..40 {
        if TcpStream::connect(addr).is_ok() {
            return Ok(Some(child));
        }
        if let Ok(Some(st)) = child.try_wait() {
            return Err(io::Error::other(format!("AI server exited: {}", st)));
        }
        thread::sleep(Duration::from_millis(75));
    }
    Err(io::Error::new(
        io::ErrorKind::TimedOut,
        "Timed out waiting for Python Neural Core",
    ))
}

pub(crate) fn request_world_manifest(
    addr: &str,
    world_name: &str,
    prompt: &str,
    seed: u64,
) -> io::Result<WorldManifest> {
    let stream = TcpStream::connect(addr)?;
    let mut reader = BufReader::new(stream.try_clone()?);
    let mut writer = BufWriter::new(stream);

    write_frame(
        &mut writer,
        &ClientToAiMsg::InitWorld {
            world_name: world_name.to_string(),
            prompt: prompt.to_string(),
            seed,
        },
    )?;

    loop {
        let msg: AiToClientMsg = read_frame(&mut reader)?;
        if let AiToClientMsg::WorldInitialized { manifest } = msg {
            return Ok(manifest);
        }
    }
}

pub(crate) fn find_engine_binary() -> PathBuf {
    if let Ok(exe) = std::env::current_exe() {
        if let Some(dir) = exe.parent() {
            for name in ["neurocraft-engine.exe", "neurocraft-engine"] {
                let p = dir.join(name);
                if p.exists() {
                    return p;
                }
            }
        }
    }
    for cand in [
        "target/release/neurocraft-engine.exe",
        "target/release/neurocraft-engine",
        "target/debug/neurocraft-engine.exe",
        "target/debug/neurocraft-engine",
    ] {
        let p = PathBuf::from(cand);
        if p.exists() {
            return p;
        }
    }
    PathBuf::from("target/release/neurocraft-engine")
}

// ---------------- Native `winit` + `wgpu` + `egui-wgpu` Desktop Window Runner ----------------

struct NativeDesktopWindow {
    ai_port: u16,
    window: Option<Arc<Window>>,
    surface: Option<wgpu::Surface<'static>>,
    surface_cfg: Option<wgpu::SurfaceConfiguration>,
    device: Option<wgpu::Device>,
    queue: Option<wgpu::Queue>,
    egui_ctx: egui::Context,
    egui_winit: Option<egui_winit::State>,
    egui_renderer: Option<egui_wgpu::Renderer>,
    app: Option<TesseraLauncherApp>,
}

impl NativeDesktopWindow {
    fn new(ai_port: u16) -> Self {
        Self {
            ai_port,
            window: None,
            surface: None,
            surface_cfg: None,
            device: None,
            queue: None,
            egui_ctx: egui::Context::default(),
            egui_winit: None,
            egui_renderer: None,
            app: None,
        }
    }
}

impl ApplicationHandler for NativeDesktopWindow {
    fn resumed(&mut self, event_loop: &ActiveEventLoop) {
        if self.window.is_some() {
            return;
        }

        let icon = DecodedRgba::from_bytes(include_bytes!("../assets/tessera_icon.jpg")).and_then(
            |rgba| Icon::from_rgba(rgba.pixels, rgba.width as u32, rgba.height as u32).ok(),
        );

        let attrs = Window::default_attributes()
            .with_title("TESSERA — Launcher & Voxel World Engine")
            .with_inner_size(PhysicalSize::new(1320, 820))
            .with_min_inner_size(PhysicalSize::new(940, 620))
            .with_theme(Some(Theme::Dark))
            .with_window_icon(icon);

        let window = Arc::new(
            event_loop
                .create_window(attrs)
                .expect("Failed to create native TESSERA OS window"),
        );

        let instance = wgpu::Instance::default();
        let surface = instance
            .create_surface(window.clone())
            .expect("Failed to create wgpu window surface");

        let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
            power_preference: wgpu::PowerPreference::HighPerformance,
            compatible_surface: Some(&surface),
            force_fallback_adapter: false,
        }))
        .expect("No GPU adapter found for TESSERA Launcher");

        let (device, queue) = pollster::block_on(adapter.request_device(
            &wgpu::DeviceDescriptor {
                label: Some("tessera_launcher_device"),
                required_features: wgpu::Features::empty(),
                required_limits: wgpu::Limits::default(),
                memory_hints: wgpu::MemoryHints::Performance,
            },
            None,
        ))
        .expect("Failed to create wgpu device");

        let caps = surface.get_capabilities(&adapter);
        let format = caps
            .formats
            .iter()
            .copied()
            .find(|f| !f.is_srgb())
            .unwrap_or(caps.formats[0]);

        let size = window.inner_size();
        let cfg = wgpu::SurfaceConfiguration {
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
            format,
            width: size.width.max(1),
            height: size.height.max(1),
            present_mode: wgpu::PresentMode::AutoVsync,
            alpha_mode: caps.alpha_modes[0],
            view_formats: vec![],
            desired_maximum_frame_latency: 2,
        };
        surface.configure(&device, &cfg);

        let egui_state = egui_winit::State::new(
            self.egui_ctx.clone(),
            egui::ViewportId::ROOT,
            &window,
            Some(window.scale_factor() as f32),
            Some(Theme::Dark),
            Some(device.limits().max_texture_dimension_2d as usize),
        );

        let egui_renderer = egui_wgpu::Renderer::new(&device, format, None, 1, false);
        let app = TesseraLauncherApp::new(&self.egui_ctx, self.ai_port);

        self.window = Some(window);
        self.surface = Some(surface);
        self.surface_cfg = Some(cfg);
        self.device = Some(device);
        self.queue = Some(queue);
        self.egui_winit = Some(egui_state);
        self.egui_renderer = Some(egui_renderer);
        self.app = Some(app);
    }

    fn window_event(
        &mut self,
        event_loop: &ActiveEventLoop,
        _window_id: WindowId,
        event: WindowEvent,
    ) {
        if let (Some(win), Some(ew)) = (&self.window, &mut self.egui_winit) {
            let resp = ew.on_window_event(win, &event);
            if resp.repaint {
                win.request_redraw();
            }
        }

        match event {
            WindowEvent::CloseRequested => event_loop.exit(),
            WindowEvent::Resized(new_size) => {
                if let (Some(surface), Some(cfg), Some(device)) =
                    (&self.surface, &mut self.surface_cfg, &self.device)
                {
                    if new_size.width > 0 && new_size.height > 0 {
                        cfg.width = new_size.width;
                        cfg.height = new_size.height;
                        surface.configure(device, cfg);
                    }
                }
            }
            WindowEvent::RedrawRequested => {
                let (
                    Some(win),
                    Some(surface),
                    Some(cfg),
                    Some(device),
                    Some(queue),
                    Some(ew),
                    Some(renderer),
                    Some(app),
                ) = (
                    &self.window,
                    &self.surface,
                    &self.surface_cfg,
                    &self.device,
                    &self.queue,
                    &mut self.egui_winit,
                    &mut self.egui_renderer,
                    &mut self.app,
                )
                else {
                    return;
                };

                let frame = match surface.get_current_texture() {
                    Ok(f) => f,
                    Err(wgpu::SurfaceError::Lost | wgpu::SurfaceError::Outdated) => {
                        surface.configure(device, cfg);
                        return;
                    }
                    Err(_) => return,
                };

                let raw_input = ew.take_egui_input(win);
                let full_out = self.egui_ctx.run(raw_input, |ctx| {
                    app.update_ui(ctx);
                });
                ew.handle_platform_output(win, full_out.platform_output);

                let ppp = full_out.pixels_per_point;
                let tris = self.egui_ctx.tessellate(full_out.shapes, ppp);
                let screen_desc = ScreenDescriptor {
                    size_in_pixels: [cfg.width, cfg.height],
                    pixels_per_point: ppp,
                };

                for (id, delta) in &full_out.textures_delta.set {
                    renderer.update_texture(device, queue, *id, delta);
                }

                let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
                    label: Some("tessera_ui_encoder"),
                });
                renderer.update_buffers(device, queue, &mut encoder, &tris, &screen_desc);

                let view = frame
                    .texture
                    .create_view(&wgpu::TextureViewDescriptor::default());
                {
                    let mut rpass = encoder
                        .begin_render_pass(&wgpu::RenderPassDescriptor {
                            label: Some("tessera_ui_pass"),
                            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                                view: &view,
                                resolve_target: None,
                                ops: wgpu::Operations {
                                    load: wgpu::LoadOp::Clear(wgpu::Color::BLACK),
                                    store: wgpu::StoreOp::Store,
                                },
                            })],
                            depth_stencil_attachment: None,
                            timestamp_writes: None,
                            occlusion_query_set: None,
                        })
                        .forget_lifetime();
                    renderer.render(&mut rpass, &tris, &screen_desc);
                }

                queue.submit(std::iter::once(encoder.finish()));
                frame.present();

                for id in &full_out.textures_delta.free {
                    renderer.free_texture(id);
                }
            }
            _ => {}
        }
    }
}

/// Captures pixel-exact Vulkan GPU framebuffers of the native `egui-wgpu` launcher offscreen!
fn render_native_ui_screenshots(out_dir: &Path, ai_port: u16) -> Result<(), String> {
    fs::create_dir_all(out_dir).map_err(|e| e.to_string())?;
    let width = 1320u32;
    let height = 820u32;

    let instance = wgpu::Instance::default();
    let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
        power_preference: wgpu::PowerPreference::HighPerformance,
        compatible_surface: None,
        force_fallback_adapter: false,
    }))
    .ok_or_else(|| "No Vulkan GPU adapter found".to_string())?;

    let (device, queue) = pollster::block_on(adapter.request_device(
        &wgpu::DeviceDescriptor::default(),
        None,
    ))
    .map_err(|e| e.to_string())?;

    let format = wgpu::TextureFormat::Rgba8Unorm;
    let mut renderer = egui_wgpu::Renderer::new(&device, format, None, 1, false);
    let ctx = egui::Context::default();
    let mut app = TesseraLauncherApp::new(&ctx, ai_port);

    let target_tex = device.create_texture(&wgpu::TextureDescriptor {
        label: Some("native_ui_offscreen"),
        size: wgpu::Extent3d {
            width,
            height,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format,
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
        view_formats: &[],
    });
    let view = target_tex.create_view(&wgpu::TextureViewDescriptor::default());

    let mut capture_state = |app: &mut TesseraLauncherApp, filename: &str| -> Result<(), String> {
        // Run 4 layout/animation frames so rail springs & GPU textures settle completely
        for _ in 0..4 {
            let mut raw = egui::RawInput {
                screen_rect: Some(egui::Rect::from_min_size(
                    egui::Pos2::ZERO,
                    egui::vec2(width as f32, height as f32),
                )),
                ..Default::default()
            };
            raw.time = Some(0.5);
            let full_out = ctx.run(raw, |c| app.update_ui(c));
            for (id, delta) in &full_out.textures_delta.set {
                renderer.update_texture(&device, &queue, *id, delta);
            }
            let tris = ctx.tessellate(full_out.shapes, 1.0);
            let screen_desc = ScreenDescriptor {
                size_in_pixels: [width, height],
                pixels_per_point: 1.0,
            };
            let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("ui_shot_enc"),
            });
            renderer.update_buffers(&device, &queue, &mut encoder, &tris, &screen_desc);
            {
                let mut rpass = encoder
                    .begin_render_pass(&wgpu::RenderPassDescriptor {
                        label: Some("ui_shot_pass"),
                        color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                            view: &view,
                            resolve_target: None,
                            ops: wgpu::Operations {
                                load: wgpu::LoadOp::Clear(wgpu::Color::BLACK),
                                store: wgpu::StoreOp::Store,
                            },
                        })],
                        depth_stencil_attachment: None,
                        timestamp_writes: None,
                        occlusion_query_set: None,
                    })
                    .forget_lifetime();
                renderer.render(&mut rpass, &tris, &screen_desc);
            }
            queue.submit(std::iter::once(encoder.finish()));
            for id in &full_out.textures_delta.free {
                renderer.free_texture(id);
            }
        }

        let align = wgpu::COPY_BYTES_PER_ROW_ALIGNMENT;
        let padded_row = (width * 4).div_ceil(align) * align;
        let readback = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("ui_readback"),
            size: (padded_row * height) as u64,
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });

        let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
        enc.copy_texture_to_buffer(
            wgpu::TexelCopyTextureInfo {
                texture: &target_tex,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            wgpu::TexelCopyBufferInfo {
                buffer: &readback,
                layout: wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(padded_row),
                    rows_per_image: Some(height),
                },
            },
            wgpu::Extent3d {
                width,
                height,
                depth_or_array_layers: 1,
            },
        );
        queue.submit(std::iter::once(enc.finish()));

        let slice = readback.slice(..);
        let (tx, rx) = std::sync::mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |r| {
            let _ = tx.send(r);
        });
        device.poll(wgpu::Maintain::Wait);
        rx.recv().map_err(|e| e.to_string())?.map_err(|e| e.to_string())?;

        let mapped = slice.get_mapped_range();
        let mut pixels = Vec::with_capacity((width * height * 4) as usize);
        for row in 0..height {
            let s = (row * padded_row) as usize;
            pixels.extend_from_slice(&mapped[s..s + (width * 4) as usize]);
        }
        drop(mapped);
        readback.unmap();

        let out_file = out_dir.join(filename);
        image::save_buffer(&out_file, &pixels, width, height, image::ColorType::Rgba8)
            .map_err(|e| e.to_string())?;
        println!("Saved native Vulkan UI frame -> {}", out_file.display());
        Ok(())
    };

    // Shot 1: Main Worlds Tab (Custom PBR Vice Metropolis)
    app.active_tab = NavTab::Worlds;
    app.select_world("gta6_morphed");
    capture_state(&mut app, "tessera_native_worlds.png")?;

    // Shot 2: World Forge Tab with 3D Split-Cube TESSERA
    app.active_tab = NavTab::Forge;
    app.forge_name = "stalker_pripyat".into();
    app.forge_prompt = "Зона отчуждения: заброшенный наукоград в густом тумане, ржавые конструкции, аномалии и динамическая погода".into();
    capture_state(&mut app, "tessera_native_forge.png")?;

    // Shot 3: Resource Packs Tab showing extracted 1.16.5 pack.png
    app.active_tab = NavTab::Packs;
    capture_state(&mut app, "tessera_native_packs.png")?;

    Ok(())
}

fn main() -> io::Result<()> {
    env_logger::Builder::from_env(env_logger::Env::default().default_filter_or("info")).init();
    let args = CliArgs::parse();
    let ai_addr = format!("127.0.0.1:{}", args.ai_port);

    if let Some(shot_dir) = &args.render_ui_shots {
        let mut child = ensure_ai_server_running(&ai_addr, args.ai_port).ok().flatten();
        let res = render_native_ui_screenshots(Path::new(shot_dir), args.ai_port);
        if let Some(mut c) = child.take() {
            let _ = c.kill();
            let _ = c.wait();
        }
        if let Err(e) = res {
            eprintln!("Native UI Vulkan capture failed: {}", e);
            std::process::exit(1);
        }
        return Ok(());
    }

    if args.cli_batch {
        let prompt = args
            .prompt
            .unwrap_or_else(|| "обычный ванильный майнкрафт".to_string());
        let mut spawned_ai = ensure_ai_server_running(&ai_addr, args.ai_port)?;
        let manifest = request_world_manifest(&ai_addr, &args.world_name, &prompt, args.seed)?;

        let world_dir = Path::new("worlds").join(&manifest.world_name);
        fs::create_dir_all(&world_dir)?;
        let manifest_path = world_dir.join("manifest.json");
        fs::write(&manifest_path, serde_json::to_string_pretty(&manifest)?)?;

        if !args.manifest_only {
            let engine_bin = find_engine_binary();
            let mut cmd = Command::new(&engine_bin);
            cmd.arg("--ai")
                .arg(&ai_addr)
                .arg("--manifest")
                .arg(&manifest_path)
                .arg("--world")
                .arg(&manifest.world_name)
                .arg("--prompt")
                .arg(&manifest.prompt);
            if let Some(rp) = &args.resource_pack {
                cmd.arg("--resource-pack").arg(rp);
            }
            if let Some(shot) = &args.headless_shot {
                cmd.arg("--headless-shot").arg(shot);
            }
            let _ = cmd.status()?;
        }
        if let Some(mut c) = spawned_ai.take() {
            let _ = c.kill();
            let _ = c.wait();
        }
        return Ok(());
    }

    // Default: Launch 100% Native OS Desktop Window (`winit` + `wgpu` + `egui-wgpu`)
    let mut spawned_ai = ensure_ai_server_running(&ai_addr, args.ai_port).ok().flatten();
    let event_loop = EventLoop::new().expect("Failed to create OS desktop window event loop");
    event_loop.set_control_flow(ControlFlow::Wait);
    let mut win_app = NativeDesktopWindow::new(args.ai_port);
    let run_res = event_loop.run_app(&mut win_app);

    if let Some(mut c) = spawned_ai.take() {
        let _ = c.kill();
        let _ = c.wait();
    }
    if let Err(e) = run_res {
        eprintln!("TESSERA window error: {}", e);
    }
    Ok(())
}
