//! Custom `wgpu` Renderer with Live Hot-Swappable `Texture2dArray`, Custom 3D Meshes, and Dual Render Profiles.

use crate::camera::Camera;
use bytemuck::{Pod, Zeroable};
use glam::Vec3;
use neurocraft_engine_core::coords::ChunkPos;
use neurocraft_engine_core::mesher::{
    ChunkMeshData, VoxelVertex, build_chunk_greedy_mesh, build_dynamic_entities_mesh,
};
use neurocraft_engine_core::world::World;
use neurocraft_protocol::{
    EnvironmentState, GraphicsProfile, RenderMode, TEX_ARRAY_LAYERS, TEX_LAYER_SIZE,
};
use std::collections::HashMap;
use wgpu::util::DeviceExt;

#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
pub struct SceneUniforms {
    pub view_proj: [[f32; 4]; 4],
    pub camera_pos: [f32; 4],
    pub sun_dir: [f32; 4],
    pub sun_color: [f32; 4],
    pub sky_zenith: [f32; 4],
    pub sky_horizon: [f32; 4],
    pub fog_color: [f32; 4],
    pub style_params: [f32; 4],
}

impl SceneUniforms {
    pub fn from_scene(
        camera: &Camera,
        aspect: f32,
        env: &EnvironmentState,
        gfx: &GraphicsProfile,
        elapsed_secs: f32,
    ) -> Self {
        let vp = camera.view_proj(aspect).to_cols_array_2d();
        let sun = Vec3::from_array(env.sun_dir).normalize_or_zero();
        let is_vanilla = if gfx.mode == RenderMode::VanillaPlus {
            1.0
        } else {
            0.0
        };
        Self {
            view_proj: vp,
            camera_pos: [
                camera.eye.x as f32,
                camera.eye.y as f32,
                camera.eye.z as f32,
                elapsed_secs,
            ],
            sun_dir: [sun.x, sun.y, sun.z, env.fog_density],
            sun_color: [
                env.sun_color[0],
                env.sun_color[1],
                env.sun_color[2],
                env.time_of_day,
            ],
            sky_zenith: [env.sky_zenith[0], env.sky_zenith[1], env.sky_zenith[2], 1.0],
            sky_horizon: [
                env.sky_horizon[0],
                env.sky_horizon[1],
                env.sky_horizon[2],
                1.0,
            ],
            fog_color: [env.fog_color[0], env.fog_color[1], env.fog_color[2], 1.0],
            style_params: [
                if gfx.pixel_snap { 1.0 } else { 0.0 },
                gfx.bump_strength,
                gfx.specular_strength,
                is_vanilla,
            ],
        }
    }
}

struct GpuMesh {
    vertex_buf: wgpu::Buffer,
    index_buf: wgpu::Buffer,
    index_count: u32,
}

pub struct VoxelGpuCore {
    pub device: wgpu::Device,
    pub queue: wgpu::Queue,
    uniform_buf: wgpu::Buffer,
    tex_array: wgpu::Texture,
    uniform_bind_group: wgpu::BindGroup,
    sky_pipeline: wgpu::RenderPipeline,
    voxel_pipeline: wgpu::RenderPipeline,
    depth_view: wgpu::TextureView,
    depth_size: (u32, u32),
    chunk_meshes: HashMap<ChunkPos, GpuMesh>,
    entity_mesh: Option<GpuMesh>,
}

impl VoxelGpuCore {
    pub fn new(
        device: wgpu::Device,
        queue: wgpu::Queue,
        color_format: wgpu::TextureFormat,
        width: u32,
        height: u32,
    ) -> Self {
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("neurocraft_adaptive_shader"),
            source: wgpu::ShaderSource::Wgsl(include_str!("shader.wgsl").into()),
        });

        let initial_uniforms = SceneUniforms::from_scene(
            &Camera::default(),
            width as f32 / height.max(1) as f32,
            &EnvironmentState::default(),
            &GraphicsProfile::default(),
            0.0,
        );

        let uniform_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("scene_uniform_buffer"),
            contents: bytemuck::bytes_of(&initial_uniforms),
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        });

        // 128-layer 64x64 RGBA8 GPU Texture Array for instant runtime texture streaming
        let tex_array = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("live_block_texture_array"),
            size: wgpu::Extent3d {
                width: TEX_LAYER_SIZE as u32,
                height: TEX_LAYER_SIZE as u32,
                depth_or_array_layers: TEX_ARRAY_LAYERS as u32,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba8UnormSrgb,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
            view_formats: &[],
        });

        let tex_array_view = tex_array.create_view(&wgpu::TextureViewDescriptor {
            label: Some("live_block_texture_array_view"),
            dimension: Some(wgpu::TextureViewDimension::D2Array),
            ..Default::default()
        });

        let sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("adaptive_block_sampler"),
            address_mode_u: wgpu::AddressMode::Repeat,
            address_mode_v: wgpu::AddressMode::Repeat,
            address_mode_w: wgpu::AddressMode::Repeat,
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            mipmap_filter: wgpu::FilterMode::Nearest,
            ..Default::default()
        });

        let bind_group_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("scene_bgl"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::VERTEX_FRAGMENT,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        multisampled: false,
                        view_dimension: wgpu::TextureViewDimension::D2Array,
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                    count: None,
                },
            ],
        });

        let uniform_bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("scene_bg"),
            layout: &bind_group_layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: uniform_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::TextureView(&tex_array_view),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: wgpu::BindingResource::Sampler(&sampler),
                },
            ],
        });

        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("scene_pipeline_layout"),
            bind_group_layouts: &[&bind_group_layout],
            push_constant_ranges: &[],
        });

        let sky_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("sky_pipeline"),
            layout: Some(&pipeline_layout),
            vertex: wgpu::VertexState {
                module: &shader,
                entry_point: Some("vs_sky"),
                buffers: &[],
                compilation_options: wgpu::PipelineCompilationOptions::default(),
            },
            fragment: Some(wgpu::FragmentState {
                module: &shader,
                entry_point: Some("fs_sky"),
                targets: &[Some(wgpu::ColorTargetState {
                    format: color_format,
                    blend: None,
                    write_mask: wgpu::ColorWrites::ALL,
                })],
                compilation_options: wgpu::PipelineCompilationOptions::default(),
            }),
            primitive: wgpu::PrimitiveState::default(),
            depth_stencil: Some(wgpu::DepthStencilState {
                format: wgpu::TextureFormat::Depth32Float,
                depth_write_enabled: false,
                depth_compare: wgpu::CompareFunction::Always,
                stencil: wgpu::StencilState::default(),
                bias: wgpu::DepthBiasState::default(),
            }),
            multisample: wgpu::MultisampleState::default(),
            multiview: None,
            cache: None,
        });

        let vertex_layout = wgpu::VertexBufferLayout {
            array_stride: std::mem::size_of::<VoxelVertex>() as wgpu::BufferAddress,
            step_mode: wgpu::VertexStepMode::Vertex,
            attributes: &[
                wgpu::VertexAttribute {
                    offset: 0,
                    shader_location: 0,
                    format: wgpu::VertexFormat::Float32x3,
                },
                wgpu::VertexAttribute {
                    offset: 12,
                    shader_location: 1,
                    format: wgpu::VertexFormat::Float32x3,
                },
                wgpu::VertexAttribute {
                    offset: 24,
                    shader_location: 2,
                    format: wgpu::VertexFormat::Float32x2,
                },
                wgpu::VertexAttribute {
                    offset: 32,
                    shader_location: 3,
                    format: wgpu::VertexFormat::Float32x4,
                },
                wgpu::VertexAttribute {
                    offset: 48,
                    shader_location: 4,
                    format: wgpu::VertexFormat::Float32x4,
                },
                wgpu::VertexAttribute {
                    offset: 64,
                    shader_location: 5,
                    format: wgpu::VertexFormat::Float32x2,
                },
            ],
        };

        let voxel_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("voxel_pbr_pipeline"),
            layout: Some(&pipeline_layout),
            vertex: wgpu::VertexState {
                module: &shader,
                entry_point: Some("vs_voxel"),
                buffers: &[vertex_layout],
                compilation_options: wgpu::PipelineCompilationOptions::default(),
            },
            fragment: Some(wgpu::FragmentState {
                module: &shader,
                entry_point: Some("fs_voxel"),
                targets: &[Some(wgpu::ColorTargetState {
                    format: color_format,
                    blend: Some(wgpu::BlendState::REPLACE),
                    write_mask: wgpu::ColorWrites::ALL,
                })],
                compilation_options: wgpu::PipelineCompilationOptions::default(),
            }),
            primitive: wgpu::PrimitiveState {
                topology: wgpu::PrimitiveTopology::TriangleList,
                strip_index_format: None,
                front_face: wgpu::FrontFace::Ccw,
                cull_mode: Some(wgpu::Face::Back),
                unclipped_depth: false,
                polygon_mode: wgpu::PolygonMode::Fill,
                conservative: false,
            },
            depth_stencil: Some(wgpu::DepthStencilState {
                format: wgpu::TextureFormat::Depth32Float,
                depth_write_enabled: true,
                depth_compare: wgpu::CompareFunction::LessEqual,
                stencil: wgpu::StencilState::default(),
                bias: wgpu::DepthBiasState::default(),
            }),
            multisample: wgpu::MultisampleState::default(),
            multiview: None,
            cache: None,
        });

        let depth_view = create_depth_view(&device, width.max(1), height.max(1));

        Self {
            device,
            queue,
            uniform_buf,
            tex_array,
            uniform_bind_group,
            sky_pipeline,
            voxel_pipeline,
            depth_view,
            depth_size: (width.max(1), height.max(1)),
            chunk_meshes: HashMap::new(),
            entity_mesh: None,
        }
    }

    pub fn resize_depth(&mut self, width: u32, height: u32) {
        let w = width.max(1);
        let h = height.max(1);
        if self.depth_size != (w, h) {
            self.depth_view = create_depth_view(&self.device, w, h);
            self.depth_size = (w, h);
        }
    }

    /// Streams newly painted/modified texture layers to GPU memory AND rebuilds dirty chunk/entity meshes.
    pub fn sync_world_meshes(&mut self, world: &mut World, focus_chunk: ChunkPos, budget: usize) {
        // 1. Live GPU texture array updates (0ms stall via queue.write_texture)
        let dirty_tex = world.textures.take_dirty_layers();
        for layer_id in dirty_tex {
            let pixels = world.textures.layer_bytes(layer_id);
            self.queue.write_texture(
                wgpu::TexelCopyTextureInfo {
                    texture: &self.tex_array,
                    mip_level: 0,
                    origin: wgpu::Origin3d {
                        x: 0,
                        y: 0,
                        z: layer_id as u32,
                    },
                    aspect: wgpu::TextureAspect::All,
                },
                pixels,
                wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some((TEX_LAYER_SIZE * 4) as u32),
                    rows_per_image: Some(TEX_LAYER_SIZE as u32),
                },
                wgpu::Extent3d {
                    width: TEX_LAYER_SIZE as u32,
                    height: TEX_LAYER_SIZE as u32,
                    depth_or_array_layers: 1,
                },
            );
        }

        // 2. Dirty 3D cubic chunks (greedy cubes + smooth terrain + custom 3D prop meshes)
        let dirty = world.take_dirty_chunks(focus_chunk, budget);
        for cpos in dirty {
            let cpu_mesh = build_chunk_greedy_mesh(world, cpos);
            if cpu_mesh.is_empty() {
                self.chunk_meshes.remove(&cpos);
            } else {
                self.chunk_meshes
                    .insert(cpos, upload_gpu_mesh(&self.device, &cpu_mesh));
            }
        }

        // 3. Dynamic entities (sculpted 3D sports cars / NPCs or Vanilla+ boxes)
        if world.entities.is_empty() {
            self.entity_mesh = None;
        } else {
            let ent_cpu = build_dynamic_entities_mesh(world, world.entities.values());
            self.entity_mesh = if ent_cpu.is_empty() {
                None
            } else {
                Some(upload_gpu_mesh(&self.device, &ent_cpu))
            };
        }
    }

    pub fn uploaded_chunk_count(&self) -> usize {
        self.chunk_meshes.len()
    }

    pub fn total_rendered_triangles(&self) -> usize {
        let chunk_idx: usize = self
            .chunk_meshes
            .values()
            .map(|m| m.index_count as usize)
            .sum();
        let ent_idx = self
            .entity_mesh
            .as_ref()
            .map(|m| m.index_count as usize)
            .unwrap_or(0);
        (chunk_idx + ent_idx) / 3
    }

    pub fn render_to_view(
        &self,
        target_view: &wgpu::TextureView,
        camera: &Camera,
        env: &EnvironmentState,
        gfx: &GraphicsProfile,
        elapsed_secs: f32,
    ) {
        let aspect = self.depth_size.0 as f32 / self.depth_size.1.max(1) as f32;
        let uniforms = SceneUniforms::from_scene(camera, aspect, env, gfx, elapsed_secs);
        self.queue
            .write_buffer(&self.uniform_buf, 0, bytemuck::bytes_of(&uniforms));

        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("neurocraft_frame_encoder"),
            });

        {
            let mut rpass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("main_pbr_pass"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: target_view,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color::BLACK),
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                    view: &self.depth_view,
                    depth_ops: Some(wgpu::Operations {
                        load: wgpu::LoadOp::Clear(1.0),
                        store: wgpu::StoreOp::Store,
                    }),
                    stencil_ops: None,
                }),
                timestamp_writes: None,
                occlusion_query_set: None,
            });

            rpass.set_pipeline(&self.sky_pipeline);
            rpass.set_bind_group(0, &self.uniform_bind_group, &[]);
            rpass.draw(0..3, 0..1);

            rpass.set_pipeline(&self.voxel_pipeline);
            rpass.set_bind_group(0, &self.uniform_bind_group, &[]);

            for mesh in self.chunk_meshes.values() {
                rpass.set_vertex_buffer(0, mesh.vertex_buf.slice(..));
                rpass.set_index_buffer(mesh.index_buf.slice(..), wgpu::IndexFormat::Uint32);
                rpass.draw_indexed(0..mesh.index_count, 0, 0..1);
            }

            if let Some(ent) = &self.entity_mesh {
                rpass.set_vertex_buffer(0, ent.vertex_buf.slice(..));
                rpass.set_index_buffer(ent.index_buf.slice(..), wgpu::IndexFormat::Uint32);
                rpass.draw_indexed(0..ent.index_count, 0, 0..1);
            }
        }

        self.queue.submit(std::iter::once(encoder.finish()));
    }
}

fn upload_gpu_mesh(device: &wgpu::Device, data: &ChunkMeshData) -> GpuMesh {
    let vertex_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("chunk_vbuf"),
        contents: bytemuck::cast_slice(&data.vertices),
        usage: wgpu::BufferUsages::VERTEX,
    });
    let index_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("chunk_ibuf"),
        contents: bytemuck::cast_slice(&data.indices),
        usage: wgpu::BufferUsages::INDEX,
    });
    GpuMesh {
        vertex_buf,
        index_buf,
        index_count: data.indices.len() as u32,
    }
}

fn create_depth_view(device: &wgpu::Device, width: u32, height: u32) -> wgpu::TextureView {
    let tex = device.create_texture(&wgpu::TextureDescriptor {
        label: Some("depth_buffer"),
        size: wgpu::Extent3d {
            width,
            height,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: wgpu::TextureFormat::Depth32Float,
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
        view_formats: &[],
    });
    tex.create_view(&wgpu::TextureViewDescriptor::default())
}

pub fn render_headless_png(
    world: &mut World,
    camera: &Camera,
    width: u32,
    height: u32,
    out_path: &str,
) -> Result<(usize, usize), String> {
    let instance = wgpu::Instance::default();
    let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
        power_preference: wgpu::PowerPreference::HighPerformance,
        compatible_surface: None,
        force_fallback_adapter: false,
    }))
    .ok_or_else(|| "No Vulkan/GL/Software GPU adapter available for wgpu".to_string())?;

    let (device, queue) = pollster::block_on(adapter.request_device(
        &wgpu::DeviceDescriptor {
            label: Some("headless_device"),
            required_features: wgpu::Features::empty(),
            required_limits: wgpu::Limits::default(),
            memory_hints: wgpu::MemoryHints::Performance,
        },
        None,
    ))
    .map_err(|e| format!("Failed to request wgpu device: {}", e))?;

    let format = wgpu::TextureFormat::Rgba8UnormSrgb;
    let mut core = VoxelGpuCore::new(device, queue, format, width, height);
    core.sync_world_meshes(world, ChunkPos::new(0, 0, 0), 512);

    let color_tex = core.device.create_texture(&wgpu::TextureDescriptor {
        label: Some("offscreen_color"),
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
    let view = color_tex.create_view(&wgpu::TextureViewDescriptor::default());
    core.render_to_view(&view, camera, &world.environment, &world.graphics, 0.0);

    let align = wgpu::COPY_BYTES_PER_ROW_ALIGNMENT;
    let unpadded_row = width * 4;
    let padded_row = unpadded_row.div_ceil(align) * align;

    let readback = core.device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("offscreen_readback"),
        size: (padded_row * height) as u64,
        usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
        mapped_at_creation: false,
    });

    let mut enc = core
        .device
        .create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("copy_encoder"),
        });
    enc.copy_texture_to_buffer(
        wgpu::TexelCopyTextureInfo {
            texture: &color_tex,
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
    core.queue.submit(std::iter::once(enc.finish()));

    let slice = readback.slice(..);
    let (tx, rx) = std::sync::mpsc::channel();
    slice.map_async(wgpu::MapMode::Read, move |res| {
        let _ = tx.send(res);
    });
    core.device.poll(wgpu::Maintain::Wait);
    rx.recv()
        .map_err(|e| e.to_string())?
        .map_err(|e| format!("Buffer map failed: {}", e))?;

    let mapped = slice.get_mapped_range();
    let mut pixels = Vec::with_capacity((width * height * 4) as usize);
    for row in 0..height {
        let start = (row * padded_row) as usize;
        let end = start + (width * 4) as usize;
        pixels.extend_from_slice(&mapped[start..end]);
    }
    drop(mapped);
    readback.unmap();

    image::save_buffer(out_path, &pixels, width, height, image::ColorType::Rgba8)
        .map_err(|e| format!("Failed to save PNG: {}", e))?;

    Ok((core.uploaded_chunk_count(), core.total_rendered_triangles()))
}
