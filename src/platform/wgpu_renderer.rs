//! Shared `wgpu` sprite renderer + WGSL shader with GPU Chroma Key & Despill.
//!
//! Used directly by the native Wayland `wlr-layer-shell` backend and, via
//! `ChromaSpriteCallback`, inside `egui_wgpu` deferred viewports on fallback
//! platforms (X11, GNOME Wayland, Windows, macOS).

use std::collections::HashMap;
use std::num::NonZeroU64;
use std::sync::Arc;

use bytemuck::{Pod, Zeroable};
use eframe::egui;
use egui_wgpu::{CallbackResources, CallbackTrait, ScreenDescriptor};
use wgpu::util::DeviceExt as _;

use super::{ChromaKeyParams, OverlayAssetFrames, OverlayScene};

const OVERLAY_WGSL: &str = r#"
struct ScreenUniform {
    size: vec2<f32>,
    premultiply: u32,
    _pad: u32,
}

@group(0) @binding(0)
var<uniform> screen: ScreenUniform;

@group(1) @binding(0)
var sprite_tex: texture_2d<f32>;
@group(1) @binding(1)
var sprite_sampler: sampler;

struct InstanceInput {
    @location(0) rect: vec4<f32>,          // x, y, w, h in surface logical coords
    @location(1) uv_rect: vec4<f32>,       // u0, v0, u1, v1
    @location(2) tint: vec4<f32>,          // r, g, b, alpha
    @location(3) chroma_color: vec4<f32>,  // key_r, key_g, key_b, enabled (0 or 1)
    @location(4) chroma_params: vec4<f32>, // similarity, smoothness, despill, solid_rect (0 or 1)
}

struct VsOut {
    @builtin(position) pos: vec4<f32>,
    @location(0) uv: vec2<f32>,
    @location(1) tint: vec4<f32>,
    @location(2) chroma_color: vec4<f32>,
    @location(3) chroma_params: vec4<f32>,
}

@vertex
fn vs_main(
    @builtin(vertex_index) vid: u32,
    inst: InstanceInput,
) -> VsOut {
    var corners = array<vec2<f32>, 6>(
        vec2<f32>(0.0, 0.0),
        vec2<f32>(1.0, 0.0),
        vec2<f32>(1.0, 1.0),
        vec2<f32>(0.0, 0.0),
        vec2<f32>(1.0, 1.0),
        vec2<f32>(0.0, 1.0),
    );
    let c = corners[vid];
    let px = inst.rect.xy + c * inst.rect.zw;
    let ndc = vec2<f32>(
        (px.x / max(screen.size.x, 1.0)) * 2.0 - 1.0,
        1.0 - (px.y / max(screen.size.y, 1.0)) * 2.0,
    );

    var out: VsOut;
    out.pos = vec4<f32>(ndc, 0.0, 1.0);
    out.uv = mix(inst.uv_rect.xy, inst.uv_rect.zw, c);
    out.tint = inst.tint;
    out.chroma_color = inst.chroma_color;
    out.chroma_params = inst.chroma_params;
    return out;
}

@fragment
fn fs_main(in: VsOut) -> @location(0) vec4<f32> {
    var col = in.tint;
    if in.chroma_params.w < 0.5 {
        let texel = textureSample(sprite_tex, sprite_sampler, in.uv);
        var rgb = texel.rgb * in.tint.rgb;
        var a = texel.a * in.tint.a;

        if in.chroma_color.w > 0.5 {
            let key = in.chroma_color.rgb;
            let dist = distance(texel.rgb, key);
            let sim = max(in.chroma_params.x, 0.001);
            let feather = max(in.chroma_params.y, 0.001);
            let mask = smoothstep(sim, sim + feather, dist);
            a = a * mask;

            // Despill: attenuate color excess in the dominant key channel near edges.
            let despill = clamp(in.chroma_params.z, 0.0, 1.0);
            if despill > 0.0 && mask < 0.999 {
                let luma = dot(rgb, vec3<f32>(0.299, 0.587, 0.114));
                rgb = mix(vec3<f32>(luma), rgb, mix(1.0, mask, despill));
            }
        }
        col = vec4<f32>(rgb, a);
    }

    if screen.premultiply == 1u {
        return vec4<f32>(col.rgb * col.a, col.a);
    }
    return col;
}
"#;

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct ScreenUniform {
    size: [f32; 2],
    premultiply: u32,
    _pad: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
pub struct SpriteInstance {
    pub rect: [f32; 4],
    pub uv_rect: [f32; 4],
    pub tint: [f32; 4],
    pub chroma_color: [f32; 4],
    pub chroma_params: [f32; 4],
}

impl SpriteInstance {
    pub fn sprite(
        x: f32,
        y: f32,
        w: f32,
        h: f32,
        opacity: f32,
        chroma: Option<ChromaKeyParams>,
    ) -> Self {
        let (chroma_color, chroma_params) = match chroma {
            Some(ck) if ck.enabled => (
                [ck.color[0], ck.color[1], ck.color[2], 1.0],
                [ck.similarity, ck.smoothness, ck.despill, 0.0],
            ),
            _ => ([0.0; 4], [0.0; 4]),
        };
        Self {
            rect: [x, y, w, h],
            uv_rect: [0.0, 0.0, 1.0, 1.0],
            tint: [1.0, 1.0, 1.0, opacity],
            chroma_color,
            chroma_params,
        }
    }

    pub fn solid_rect(x: f32, y: f32, w: f32, h: f32, color: [f32; 4]) -> Self {
        Self {
            rect: [x, y, w, h],
            uv_rect: [0.0, 0.0, 1.0, 1.0],
            tint: color,
            chroma_color: [0.0; 4],
            chroma_params: [0.0, 0.0, 0.0, 1.0],
        }
    }
}

struct GpuTextureEntry {
    _texture: wgpu::Texture,
    bind_group: wgpu::BindGroup,
}

struct PipelineCore {
    pipeline: wgpu::RenderPipeline,
    screen_uniform_buffer: wgpu::Buffer,
    screen_bind_group: wgpu::BindGroup,
    tex_bind_group_layout: wgpu::BindGroupLayout,
    sampler: wgpu::Sampler,
    white_bind_group: wgpu::BindGroup,
    texture_format: wgpu::TextureFormat,
}

impl PipelineCore {
    fn new(device: &wgpu::Device, queue: &wgpu::Queue, target_format: wgpu::TextureFormat) -> Self {
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("anima_overlay_shader"),
            source: wgpu::ShaderSource::Wgsl(OVERLAY_WGSL.into()),
        });

        let screen_uniform_buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("anima_screen_uniform"),
            contents: bytemuck::bytes_of(&ScreenUniform {
                size: [1.0, 1.0],
                premultiply: 1,
                _pad: 0,
            }),
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        });

        let screen_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("anima_screen_bgl"),
            entries: &[wgpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: wgpu::ShaderStages::VERTEX | wgpu::ShaderStages::FRAGMENT,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Uniform,
                    has_dynamic_offset: false,
                    min_binding_size: NonZeroU64::new(std::mem::size_of::<ScreenUniform>() as u64),
                },
                count: None,
            }],
        });

        let screen_bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("anima_screen_bg"),
            layout: &screen_bgl,
            entries: &[wgpu::BindGroupEntry {
                binding: 0,
                resource: screen_uniform_buffer.as_entire_binding(),
            }],
        });

        let tex_bind_group_layout =
            device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("anima_sprite_tex_bgl"),
                entries: &[
                    wgpu::BindGroupLayoutEntry {
                        binding: 0,
                        visibility: wgpu::ShaderStages::FRAGMENT,
                        ty: wgpu::BindingType::Texture {
                            sample_type: wgpu::TextureSampleType::Float { filterable: true },
                            view_dimension: wgpu::TextureViewDimension::D2,
                            multisampled: false,
                        },
                        count: None,
                    },
                    wgpu::BindGroupLayoutEntry {
                        binding: 1,
                        visibility: wgpu::ShaderStages::FRAGMENT,
                        ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                        count: None,
                    },
                ],
            });

        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("anima_overlay_pipeline_layout"),
            bind_group_layouts: &[Some(&screen_bgl), Some(&tex_bind_group_layout)],
            immediate_size: 0,
        });

        let pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("anima_overlay_pipeline"),
            layout: Some(&pipeline_layout),
            vertex: wgpu::VertexState {
                module: &shader,
                entry_point: Some("vs_main"),
                buffers: &[Some(wgpu::VertexBufferLayout {
                    array_stride: std::mem::size_of::<SpriteInstance>() as wgpu::BufferAddress,
                    step_mode: wgpu::VertexStepMode::Instance,
                    attributes: &wgpu::vertex_attr_array![
                        0 => Float32x4,
                        1 => Float32x4,
                        2 => Float32x4,
                        3 => Float32x4,
                        4 => Float32x4
                    ],
                })],
                compilation_options: wgpu::PipelineCompilationOptions::default(),
            },
            primitive: wgpu::PrimitiveState {
                topology: wgpu::PrimitiveTopology::TriangleList,
                ..Default::default()
            },
            depth_stencil: None,
            multisample: wgpu::MultisampleState::default(),
            fragment: Some(wgpu::FragmentState {
                module: &shader,
                entry_point: Some("fs_main"),
                targets: &[Some(wgpu::ColorTargetState {
                    format: target_format,
                    blend: Some(wgpu::BlendState {
                        color: wgpu::BlendComponent {
                            src_factor: wgpu::BlendFactor::One,
                            dst_factor: wgpu::BlendFactor::OneMinusSrcAlpha,
                            operation: wgpu::BlendOperation::Add,
                        },
                        alpha: wgpu::BlendComponent {
                            src_factor: wgpu::BlendFactor::One,
                            dst_factor: wgpu::BlendFactor::OneMinusSrcAlpha,
                            operation: wgpu::BlendOperation::Add,
                        },
                    }),
                    write_mask: wgpu::ColorWrites::ALL,
                })],
                compilation_options: wgpu::PipelineCompilationOptions::default(),
            }),
            multiview_mask: None,
            cache: None,
        });

        let sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("anima_sprite_sampler"),
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            address_mode_u: wgpu::AddressMode::ClampToEdge,
            address_mode_v: wgpu::AddressMode::ClampToEdge,
            ..Default::default()
        });

        let texture_format = if target_format.is_srgb() {
            wgpu::TextureFormat::Rgba8UnormSrgb
        } else {
            wgpu::TextureFormat::Rgba8Unorm
        };

        let white = upload_rgba_texture(
            device,
            queue,
            &tex_bind_group_layout,
            &sampler,
            texture_format,
            (1, 1),
            &[255, 255, 255, 255],
            "anima_white_1x1",
        );

        Self {
            pipeline,
            screen_uniform_buffer,
            screen_bind_group,
            tex_bind_group_layout,
            sampler,
            white_bind_group: white.bind_group,
            texture_format,
        }
    }

    fn upload(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        w: u32,
        h: u32,
        rgba: &[u8],
    ) -> GpuTextureEntry {
        upload_rgba_texture(
            device,
            queue,
            &self.tex_bind_group_layout,
            &self.sampler,
            self.texture_format,
            (w, h),
            rgba,
            "anima_sprite",
        )
    }
}

#[allow(clippy::too_many_arguments)]
fn upload_rgba_texture(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    layout: &wgpu::BindGroupLayout,
    sampler: &wgpu::Sampler,
    format: wgpu::TextureFormat,
    (w, h): (u32, u32),
    rgba: &[u8],
    label: &str,
) -> GpuTextureEntry {
    let size = wgpu::Extent3d {
        width: w.max(1),
        height: h.max(1),
        depth_or_array_layers: 1,
    };
    let texture = device.create_texture(&wgpu::TextureDescriptor {
        label: Some(label),
        size,
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format,
        usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
        view_formats: &[],
    });
    queue.write_texture(
        wgpu::TexelCopyTextureInfo {
            texture: &texture,
            mip_level: 0,
            origin: wgpu::Origin3d::ZERO,
            aspect: wgpu::TextureAspect::All,
        },
        rgba,
        wgpu::TexelCopyBufferLayout {
            offset: 0,
            bytes_per_row: Some(4 * w.max(1)),
            rows_per_image: Some(h.max(1)),
        },
        size,
    );
    let view = texture.create_view(&wgpu::TextureViewDescriptor::default());
    let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some(label),
        layout,
        entries: &[
            wgpu::BindGroupEntry {
                binding: 0,
                resource: wgpu::BindingResource::TextureView(&view),
            },
            wgpu::BindGroupEntry {
                binding: 1,
                resource: wgpu::BindingResource::Sampler(sampler),
            },
        ],
    });
    GpuTextureEntry {
        _texture: texture,
        bind_group,
    }
}

/// Standalone `wgpu` overlay renderer used by native Wayland `layer-shell` surfaces.
pub struct WgpuOverlayRenderer {
    device: wgpu::Device,
    queue: wgpu::Queue,
    core: PipelineCore,
    assets: Vec<Vec<GpuTextureEntry>>,
    instance_buffer: Option<wgpu::Buffer>,
    instance_capacity: usize,
}

impl WgpuOverlayRenderer {
    pub fn new(
        device: wgpu::Device,
        queue: wgpu::Queue,
        target_format: wgpu::TextureFormat,
    ) -> Self {
        let core = PipelineCore::new(&device, &queue, target_format);
        Self {
            device,
            queue,
            core,
            assets: Vec::new(),
            instance_buffer: None,
            instance_capacity: 0,
        }
    }

    pub fn queue(&self) -> &wgpu::Queue {
        &self.queue
    }

    pub fn device(&self) -> &wgpu::Device {
        &self.device
    }

    pub fn upload_assets(&mut self, assets: &[Option<OverlayAssetFrames>]) {
        self.assets.clear();
        self.assets.reserve(assets.len());
        let mut scratch = Vec::new();
        for asset in assets {
            let mut frames_gpu = Vec::new();
            if let Some(asset) = asset {
                frames_gpu.reserve(asset.frames.len());
                for frame in &asset.frames {
                    let expected = (frame.w as usize)
                        .saturating_mul(frame.h as usize)
                        .saturating_mul(4);
                    if frame.w > 0
                        && frame.h > 0
                        && frame.decompress_into(&mut scratch)
                        && scratch.len() >= expected
                    {
                        frames_gpu.push(self.core.upload(
                            &self.device,
                            &self.queue,
                            frame.w,
                            frame.h,
                            &scratch[..expected],
                        ));
                    }
                }
            }
            self.assets.push(frames_gpu);
        }
    }

    /// Render the visible portion of `scene` into `target_view`.
    pub fn render_surface(
        &mut self,
        target_view: &wgpu::TextureView,
        logical_origin: (f32, f32),
        logical_size: (f32, f32),
        premultiplied_output: bool,
        scene: &OverlayScene,
    ) {
        let mut instances: Vec<SpriteInstance> = Vec::new();
        let mut texture_refs: Vec<Option<(usize, usize)>> = Vec::new();

        if scene.enabled {
            for track in &scene.tracks {
                if !track.visible || track.w < 1.0 || track.h < 1.0 {
                    continue;
                }
                let Some(asset_idx) = track.asset_index else {
                    continue;
                };
                let Some(frames) = self.assets.get(asset_idx) else {
                    continue;
                };
                if frames.is_empty() {
                    continue;
                }
                let fi = track.frame_index.min(frames.len() - 1);
                let x = track.cx - track.w * 0.5 - logical_origin.0;
                let y = track.cy - track.h * 0.5 - logical_origin.1;
                if x + track.w <= 0.0
                    || y + track.h <= 0.0
                    || x >= logical_size.0
                    || y >= logical_size.1
                {
                    continue;
                }
                instances.push(SpriteInstance::sprite(
                    x,
                    y,
                    track.w,
                    track.h,
                    scene.opacity,
                    track.chroma_key,
                ));
                texture_refs.push(Some((asset_idx, fi)));
            }

            if scene.show_regions {
                for r in &scene.regions {
                    let x = r.x - logical_origin.0;
                    let y = r.y - logical_origin.1;
                    if x + r.w <= 0.0
                        || y + r.h <= 0.0
                        || x >= logical_size.0
                        || y >= logical_size.1
                    {
                        continue;
                    }
                    let fill = if !r.enabled {
                        [0.62, 0.62, 0.67, 0.35]
                    } else if r.passed {
                        [0.36, 0.86, 0.55, 0.32]
                    } else {
                        [1.0, 0.43, 0.43, 0.25]
                    };
                    instances.push(SpriteInstance::solid_rect(x, y, r.w, r.h, fill));
                    texture_refs.push(None);
                }
            }
        }

        self.queue.write_buffer(
            &self.core.screen_uniform_buffer,
            0,
            bytemuck::bytes_of(&ScreenUniform {
                size: [logical_size.0.max(1.0), logical_size.1.max(1.0)],
                premultiply: u32::from(premultiplied_output),
                _pad: 0,
            }),
        );

        if !instances.is_empty() {
            if instances.len() > self.instance_capacity {
                let cap = instances.len().next_power_of_two().max(16);
                self.instance_buffer = Some(self.device.create_buffer(&wgpu::BufferDescriptor {
                    label: Some("anima_overlay_instances"),
                    size: (cap * std::mem::size_of::<SpriteInstance>()) as wgpu::BufferAddress,
                    usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST,
                    mapped_at_creation: false,
                }));
                self.instance_capacity = cap;
            }
            if let Some(buf) = &self.instance_buffer {
                self.queue
                    .write_buffer(buf, 0, bytemuck::cast_slice(&instances));
            }
        }

        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("anima_overlay_encoder"),
            });
        {
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("anima_overlay_pass"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: target_view,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT),
                        store: wgpu::StoreOp::Store,
                    },
                    depth_slice: None,
                })],
                depth_stencil_attachment: None,
                timestamp_writes: None,
                occlusion_query_set: None,
                multiview_mask: None,
            });

            if !instances.is_empty() {
                if let Some(buf) = &self.instance_buffer {
                    pass.set_pipeline(&self.core.pipeline);
                    pass.set_bind_group(0, &self.core.screen_bind_group, &[]);
                    pass.set_vertex_buffer(0, buf.slice(..));
                    for (idx, tex_ref) in texture_refs.iter().enumerate() {
                        let bg = match tex_ref {
                            Some((ai, fi)) => &self.assets[*ai][*fi].bind_group,
                            None => &self.core.white_bind_group,
                        };
                        pass.set_bind_group(1, bg, &[]);
                        pass.draw(0..6, idx as u32..(idx as u32 + 1));
                    }
                }
            }
        }

        self.queue.submit(Some(encoder.finish()));
    }
}

/// `egui_wgpu` paint callback for rendering a sprite with GPU Chroma Key & Despill
/// inside deferred `egui` viewports or the in-app preview.
pub struct ChromaSpriteCallback {
    pub viewport_hash: u64,
    pub track_index: usize,
    pub rect: egui::Rect,
    pub frame_key: (u64, usize, usize),
    pub w: u32,
    pub h: u32,
    pub rgba: Arc<[u8]>,
    pub opacity: f32,
    pub chroma: ChromaKeyParams,
    pub target_format: wgpu::TextureFormat,
}

struct FallbackChromaResources {
    core: PipelineCore,
    textures: HashMap<(u64, usize, usize), GpuTextureEntry>,
    instance_buffers: HashMap<(u64, usize), wgpu::Buffer>,
    last_generation: u64,
}

impl CallbackTrait for ChromaSpriteCallback {
    fn prepare(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        screen_descriptor: &ScreenDescriptor,
        _egui_encoder: &mut wgpu::CommandEncoder,
        callback_resources: &mut CallbackResources,
    ) -> Vec<wgpu::CommandBuffer> {
        let res = callback_resources
            .entry::<FallbackChromaResources>()
            .or_insert_with(|| FallbackChromaResources {
                core: PipelineCore::new(device, queue, self.target_format),
                textures: HashMap::new(),
                instance_buffers: HashMap::new(),
                last_generation: self.frame_key.0,
            });

        if res.last_generation != self.frame_key.0 {
            res.textures.clear();
            res.last_generation = self.frame_key.0;
        }

        res.textures.entry(self.frame_key).or_insert_with(|| {
            let expected = (self.w * self.h * 4) as usize;
            let bytes = if self.rgba.len() >= expected {
                &self.rgba[..expected]
            } else {
                &[255, 255, 255, 0]
            };
            res.core
                .upload(device, queue, self.w.max(1), self.h.max(1), bytes)
        });

        let logical_w =
            screen_descriptor.size_in_pixels[0] as f32 / screen_descriptor.pixels_per_point;
        let logical_h =
            screen_descriptor.size_in_pixels[1] as f32 / screen_descriptor.pixels_per_point;
        queue.write_buffer(
            &res.core.screen_uniform_buffer,
            0,
            bytemuck::bytes_of(&ScreenUniform {
                size: [logical_w.max(1.0), logical_h.max(1.0)],
                premultiply: 1,
                _pad: 0,
            }),
        );

        let inst = SpriteInstance::sprite(
            self.rect.min.x,
            self.rect.min.y,
            self.rect.width(),
            self.rect.height(),
            self.opacity,
            Some(self.chroma),
        );
        let buf = res
            .instance_buffers
            .entry((self.viewport_hash, self.track_index))
            .or_insert_with(|| {
                device.create_buffer(&wgpu::BufferDescriptor {
                    label: Some("anima_egui_chroma_inst"),
                    size: std::mem::size_of::<SpriteInstance>() as wgpu::BufferAddress,
                    usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST,
                    mapped_at_creation: false,
                })
            });
        queue.write_buffer(buf, 0, bytemuck::bytes_of(&inst));

        Vec::new()
    }

    fn paint(
        &self,
        info: egui::PaintCallbackInfo,
        render_pass: &mut wgpu::RenderPass<'static>,
        callback_resources: &CallbackResources,
    ) {
        let Some(res) = callback_resources.get::<FallbackChromaResources>() else {
            return;
        };
        let Some(tex) = res.textures.get(&self.frame_key) else {
            return;
        };
        let Some(buf) = res
            .instance_buffers
            .get(&(self.viewport_hash, self.track_index))
        else {
            return;
        };
        // `egui_wgpu` sets a viewport cropped to `callback.rect`, while our vertex
        // shader computes NDC against the full target surface size (`screen.size`).
        // Restore full-surface viewport and keep clipping via scissor rect so sprite
        // aspect ratio, zoom, and pan render accurately without distortion.
        let [sw, sh] = info.screen_size_px;
        render_pass.set_viewport(0.0, 0.0, sw.max(1) as f32, sh.max(1) as f32, 0.0, 1.0);
        let clip = info.clip_rect_in_pixels();
        let clip_x = clip.left_px.max(0) as u32;
        let clip_y = clip.top_px.max(0) as u32;
        let clip_w = (clip.width_px.max(0) as u32).min(sw.saturating_sub(clip_x));
        let clip_h = (clip.height_px.max(0) as u32).min(sh.saturating_sub(clip_y));
        if clip_w == 0 || clip_h == 0 {
            return;
        }
        render_pass.set_scissor_rect(clip_x, clip_y, clip_w, clip_h);
        render_pass.set_pipeline(&res.core.pipeline);
        render_pass.set_bind_group(0, &res.core.screen_bind_group, &[]);
        render_pass.set_bind_group(1, &tex.bind_group, &[]);
        render_pass.set_vertex_buffer(0, buf.slice(..));
        render_pass.draw(0..6, 0..1);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn wgsl_shader_parses_and_validates() {
        let module = wgpu::naga::front::wgsl::parse_str(OVERLAY_WGSL)
            .expect("OVERLAY_WGSL must parse without WGSL errors");
        let mut validator = wgpu::naga::valid::Validator::new(
            wgpu::naga::valid::ValidationFlags::all(),
            wgpu::naga::valid::Capabilities::all(),
        );
        validator
            .validate(&module)
            .expect("OVERLAY_WGSL must pass naga validation");
    }
}
