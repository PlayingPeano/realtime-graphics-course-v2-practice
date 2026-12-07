use std::f32::consts::PI;
use std::fs;
use std::mem;
use std::path::Path;
use std::time::Instant;

use glam::{Mat4, Vec3, Vec4};
use wgpu::util::DeviceExt;
use wgpu_app::{AppConfig, KeyCode, WgpuApp, WgpuState, run};

const PROJECT_ROOT: &str = env!("CARGO_MANIFEST_DIR");
const CLOUD_TEXTURE_SIZE: wgpu::Extent3d = wgpu::Extent3d {
    width: 126,
    height: 86,
    depth_or_array_layers: 154,
};

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct CameraUniforms {
    view_projection: Mat4,
    position: Vec3,
    padding: f32,
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct VolumeUniforms {
    bbox_min: Vec3,
    padding: f32,
    bbox_max: Vec3,
    padding2: f32,
    light_direction: Vec3,
    padding3: f32,
    light_intensity: Vec3,
    padding4: f32,
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct Vertex {
    position: [f32; 3],
}

fn load_shader_module(
    device: &wgpu::Device,
    path: impl AsRef<Path>,
) -> std::io::Result<wgpu::ShaderModule> {
    let source = fs::read_to_string(path)?;
    Ok(device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: None,
        source: wgpu::ShaderSource::Wgsl(source.into()),
    }))
}

fn load_buffer<T: bytemuck::Pod>(
    device: &wgpu::Device,
    data: &[T],
    usage: wgpu::BufferUsages,
) -> wgpu::Buffer {
    device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: None,
        contents: bytemuck::cast_slice(data),
        usage: wgpu::BufferUsages::COPY_DST | usage,
    })
}

struct Practice12 {
    cloud_bbox_min: Vec3,
    cloud_bbox_max: Vec3,
    camera_uniform_buffer: wgpu::Buffer,
    volume_uniform_buffer: wgpu::Buffer,
    bind_group: wgpu::BindGroup,
    pipeline: wgpu::RenderPipeline,
    vertex_buffer: wgpu::Buffer,
    index_buffer: wgpu::Buffer,
    index_count: u32,
    last_frame_start: Instant,
    time: f32,
    view_angle: f32,
    camera_distance: f32,
    camera_rotation: f32,
    paused: bool,
}

impl WgpuApp for Practice12 {
    fn new(app: &WgpuState) -> Self {
        let shader = load_shader_module(&app.device, Path::new(PROJECT_ROOT).join("shader.wgsl"))
            .expect("failed to load shader");

        let bind_group_layout =
            app.device
                .create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                    label: None,
                    entries: &[
                        wgpu::BindGroupLayoutEntry {
                            binding: 0,
                            visibility: wgpu::ShaderStages::VERTEX | wgpu::ShaderStages::FRAGMENT,
                            ty: wgpu::BindingType::Buffer {
                                ty: wgpu::BufferBindingType::Uniform,
                                has_dynamic_offset: false,
                                min_binding_size: None,
                            },
                            count: None,
                        },
                        wgpu::BindGroupLayoutEntry {
                            binding: 1,
                            visibility: wgpu::ShaderStages::VERTEX | wgpu::ShaderStages::FRAGMENT,
                            ty: wgpu::BindingType::Buffer {
                                ty: wgpu::BufferBindingType::Uniform,
                                has_dynamic_offset: false,
                                min_binding_size: None,
                            },
                            count: None,
                        },
                    ],
                });

        let camera_uniform_buffer = app.device.create_buffer(&wgpu::BufferDescriptor {
            label: None,
            size: mem::size_of::<CameraUniforms>() as wgpu::BufferAddress,
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::UNIFORM,
            mapped_at_creation: false,
        });
        let volume_uniform_buffer = app.device.create_buffer(&wgpu::BufferDescriptor {
            label: None,
            size: mem::size_of::<VolumeUniforms>() as wgpu::BufferAddress,
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::UNIFORM,
            mapped_at_creation: false,
        });

        let bind_group = app.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: None,
            layout: &bind_group_layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: camera_uniform_buffer.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: volume_uniform_buffer.as_entire_binding(),
                },
            ],
        });

        let pipeline_layout = app
            .device
            .create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: None,
                bind_group_layouts: &[Some(&bind_group_layout)],
                ..Default::default()
            });
        let pipeline = app
            .device
            .create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: None,
                layout: Some(&pipeline_layout),
                vertex: wgpu::VertexState {
                    module: &shader,
                    entry_point: Some("vertexMain"),
                    buffers: &[Some(wgpu::VertexBufferLayout {
                        array_stride: mem::size_of::<Vertex>() as wgpu::BufferAddress,
                        step_mode: wgpu::VertexStepMode::Vertex,
                        attributes: &[wgpu::VertexAttribute {
                            offset: mem::offset_of!(Vertex, position) as wgpu::BufferAddress,
                            shader_location: 0,
                            format: wgpu::VertexFormat::Float32x3,
                        }],
                    })],
                    compilation_options: Default::default(),
                },
                fragment: Some(wgpu::FragmentState {
                    module: &shader,
                    entry_point: Some("fragmentMain"),
                    targets: &[Some(wgpu::ColorTargetState {
                        format: app.surface_format(),
                        blend: Some(wgpu::BlendState {
                            color: wgpu::BlendComponent {
                                src_factor: wgpu::BlendFactor::SrcAlpha,
                                dst_factor: wgpu::BlendFactor::OneMinusSrcAlpha,
                                operation: wgpu::BlendOperation::Add,
                            },
                            alpha: wgpu::BlendComponent {
                                src_factor: wgpu::BlendFactor::SrcAlpha,
                                dst_factor: wgpu::BlendFactor::OneMinusSrcAlpha,
                                operation: wgpu::BlendOperation::Add,
                            },
                        }),
                        write_mask: wgpu::ColorWrites::ALL,
                    })],
                    compilation_options: Default::default(),
                }),
                primitive: wgpu::PrimitiveState {
                    topology: wgpu::PrimitiveTopology::TriangleList,
                    cull_mode: Some(wgpu::Face::Front),
                    ..Default::default()
                },
                depth_stencil: None,
                multisample: Default::default(),
                multiview_mask: None,
                cache: None,
            });

        let cube_vertices = [
            Vertex {
                position: [0.0, 0.0, 0.0],
            },
            Vertex {
                position: [1.0, 0.0, 0.0],
            },
            Vertex {
                position: [0.0, 1.0, 0.0],
            },
            Vertex {
                position: [1.0, 1.0, 0.0],
            },
            Vertex {
                position: [0.0, 0.0, 1.0],
            },
            Vertex {
                position: [1.0, 0.0, 1.0],
            },
            Vertex {
                position: [0.0, 1.0, 1.0],
            },
            Vertex {
                position: [1.0, 1.0, 1.0],
            },
        ];
        let cube_indices: [u32; 36] = [
            0, 2, 1, 1, 2, 3, // -Z
            4, 5, 6, 6, 5, 7, // +Z
            0, 1, 4, 4, 1, 5, // -Y
            2, 6, 3, 3, 6, 7, // +Y
            0, 4, 2, 2, 4, 6, // -X
            1, 3, 5, 5, 3, 7, // +X
        ];
        let vertex_buffer = load_buffer(&app.device, &cube_vertices, wgpu::BufferUsages::VERTEX);
        let index_buffer = load_buffer(&app.device, &cube_indices, wgpu::BufferUsages::INDEX);

        let cloud_bbox_max = Vec3::new(
            CLOUD_TEXTURE_SIZE.width as f32,
            CLOUD_TEXTURE_SIZE.height as f32,
            CLOUD_TEXTURE_SIZE.depth_or_array_layers as f32,
        ) / 100.0;
        let cloud_bbox_min = -cloud_bbox_max;

        let cloud_data_path = Path::new(PROJECT_ROOT).join("disney_cloud.data");

        Self {
            cloud_bbox_min,
            cloud_bbox_max,
            camera_uniform_buffer,
            volume_uniform_buffer,
            bind_group,
            pipeline,
            vertex_buffer,
            index_buffer,
            index_count: cube_indices.len() as u32,
            last_frame_start: Instant::now(),
            time: 0.0,
            view_angle: PI / 6.0,
            camera_distance: 4.0,
            camera_rotation: PI / 4.0,
            paused: false,
        }
    }

    fn redraw(&mut self, app: &mut WgpuState) {
        let Some(surface_texture) = app.begin_frame() else {
            return;
        };

        let now = Instant::now();
        let dt = (now - self.last_frame_start).as_secs_f32();
        self.last_frame_start = now;
        if !self.paused {
            self.time += dt;
        }

        if app.keydown.contains(&KeyCode::ArrowUp) {
            self.camera_distance -= 3.0 * dt;
        }
        if app.keydown.contains(&KeyCode::ArrowDown) {
            self.camera_distance += 3.0 * dt;
        }
        if app.keydown.contains(&KeyCode::KeyA) {
            self.camera_rotation -= 2.0 * dt;
        }
        if app.keydown.contains(&KeyCode::KeyD) {
            self.camera_rotation += 2.0 * dt;
        }
        if app.keydown.contains(&KeyCode::KeyW) {
            self.view_angle -= 2.0 * dt;
        }
        if app.keydown.contains(&KeyCode::KeyS) {
            self.view_angle += 2.0 * dt;
        }

        let view_matrix = Mat4::from_translation(Vec3::new(0.0, 0.0, -self.camera_distance))
            * Mat4::from_rotation_x(self.view_angle)
            * Mat4::from_rotation_y(-self.camera_rotation);
        let projection_matrix = Mat4::perspective_rh(
            PI / 2.0,
            app.width() as f32 / app.height() as f32,
            0.1,
            100.0,
        );
        let camera_uniforms = CameraUniforms {
            view_projection: projection_matrix * view_matrix,
            position: (view_matrix.inverse() * Vec4::new(0.0, 0.0, 0.0, 1.0)).truncate(),
            padding: 0.0,
        };
        let light_direction = Vec3::new(self.time.cos(), 1.0, self.time.sin()).normalize();
        let volume_uniforms = VolumeUniforms {
            bbox_min: self.cloud_bbox_min,
            padding: 0.0,
            bbox_max: self.cloud_bbox_max,
            padding2: 0.0,
            light_direction,
            padding3: 0.0,
            light_intensity: Vec3::new(16.0, 14.0, 12.0),
            padding4: 0.0,
        };
        app.queue.write_buffer(
            &self.camera_uniform_buffer,
            0,
            bytemuck::bytes_of(&camera_uniforms),
        );
        app.queue.write_buffer(
            &self.volume_uniform_buffer,
            0,
            bytemuck::bytes_of(&volume_uniforms),
        );

        let target_view = surface_texture
            .texture
            .create_view(&wgpu::TextureViewDescriptor::default());
        let mut encoder = app.device.create_command_encoder(&Default::default());
        {
            let mut render_pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &target_view,
                    depth_slice: None,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color {
                            r: 0.6,
                            g: 0.8,
                            b: 1.0,
                            a: 0.0,
                        }),
                        store: wgpu::StoreOp::Store,
                    },
                })],
                ..Default::default()
            });
            render_pass.set_pipeline(&self.pipeline);
            render_pass.set_bind_group(0, &self.bind_group, &[]);
            render_pass.set_vertex_buffer(0, self.vertex_buffer.slice(..));
            render_pass.set_index_buffer(self.index_buffer.slice(..), wgpu::IndexFormat::Uint32);
            render_pass.draw_indexed(0..self.index_count, 0, 0..1);
        }

        app.queue.submit(std::iter::once(encoder.finish()));
        app.queue.present(surface_texture);
    }

    fn on_keydown(&mut self, _app: &mut WgpuState, key: KeyCode) {
        if key == KeyCode::Space {
            self.paused = !self.paused;
        }
    }
}

fn main() {
    run::<Practice12>(AppConfig {
        title: "Practice12",
        width: 1280,
        height: 720,
        srgb: true,
    });
}
