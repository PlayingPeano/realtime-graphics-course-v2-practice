use std::collections::HashMap;
use std::f32::consts::PI;
use std::fs;
use std::mem;
use std::path::Path;
use std::time::Instant;

use glam::{Mat4, Quat, Vec3, Vec4};
use gltf::Semantic;
use gltf::accessor::{DataType, Dimensions};
use gltf::animation::util::ReadOutputs;
use gltf::mesh::util::ReadIndices;
use wgpu::util::DeviceExt;
use wgpu_app::{AppConfig, KeyCode, WgpuApp, WgpuState, run};

const PROJECT_ROOT: &str = env!("CARGO_MANIFEST_DIR");

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct CameraUniforms {
    view_projection: Mat4,
    position: Vec3,
    padding: f32,
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct LightsUniforms {
    light_direction: Vec3,
    padding: f32,
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct Immediates {
    model: Mat4,
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct Vertex {
    position: [f32; 3],
    normal: [f32; 3],
    texcoord: [f32; 2],
    joints: [u8; 4],
    weights: [f32; 4],
}

struct Model {
    vertex_buffer: wgpu::Buffer,
    index_buffer: wgpu::Buffer,
    index_format: wgpu::IndexFormat,
    index_count: u32,
    transparent: bool,
    texture_bind_group: wgpu::BindGroup,
}

struct Bone {
    parent: Option<usize>,
    name: String,
    inverse_bind_matrix: Mat4,
}

#[derive(Clone, Default)]
struct Spline<T> {
    timestamps: Vec<f32>,
    values: Vec<T>,
}

impl<T: Copy> Spline<T> {
    fn sample_with(&self, time: f32, interpolate: impl FnOnce(T, T, f32) -> T) -> T {
        assert_eq!(self.timestamps.len(), self.values.len());
        assert!(!self.values.is_empty());

        let next = self
            .timestamps
            .partition_point(|&timestamp| timestamp < time);
        if next == 0 {
            return self.values[0];
        }
        if next == self.timestamps.len() {
            return self.values[next - 1];
        }

        let start = self.timestamps[next - 1];
        let t = (time - start) / (self.timestamps[next] - start);
        interpolate(self.values[next - 1], self.values[next], t)
    }
}

impl Spline<Vec3> {
    fn sample(&self, time: f32) -> Vec3 {
        self.sample_with(time, Vec3::lerp)
    }
}

impl Spline<Quat> {
    fn sample(&self, time: f32) -> Quat {
        self.sample_with(time, Quat::slerp)
    }
}

#[derive(Clone, Default)]
struct BoneAnimation {
    translation: Spline<Vec3>,
    rotation: Spline<Quat>,
    scale: Spline<Vec3>,
}

struct Animation {
    bones: Vec<BoneAnimation>,
    max_time: f32,
}

fn load_skeleton(
    document: &gltf::Document,
    buffers: &[gltf::buffer::Data],
) -> (Vec<Bone>, HashMap<String, Animation>) {
    let mut skins = document.skins();
    let skin = skins.next().expect("missing glTF skin");
    assert!(skins.next().is_none(), "expected one glTF skin");
    let buffer_data = |buffer: gltf::Buffer| Some(&buffers[buffer.index()][..]);
    let matrices = skin
        .reader(buffer_data)
        .read_inverse_bind_matrices()
        .expect("missing inverse bind matrices");
    assert_eq!(matrices.len(), skin.joints().len());

    let mut bones = Vec::new();
    let mut bone_indices = HashMap::new();
    for (joint, matrix) in skin.joints().zip(matrices) {
        bone_indices.insert(joint.index(), bones.len());
        bones.push(Bone {
            parent: None,
            name: joint.name().unwrap_or_default().to_owned(),
            inverse_bind_matrix: Mat4::from_cols_array_2d(&matrix),
        });
    }
    for (parent, joint) in skin.joints().enumerate() {
        for child in joint.children() {
            if let Some(&index) = bone_indices.get(&child.index()) {
                assert!(parent < index, "expected parent before child in glTF skin");
                bones[index].parent = Some(parent);
            }
        }
    }

    let mut animations = HashMap::new();
    for animation in document.animations() {
        let mut tracks = vec![BoneAnimation::default(); bones.len()];
        let mut max_time = 0.0_f32;
        for channel in animation.channels() {
            let Some(&index) = bone_indices.get(&channel.target().node().index()) else {
                continue;
            };
            let reader = channel.reader(buffer_data);
            let timestamps: Vec<_> = reader
                .read_inputs()
                .expect("missing keyframe times")
                .collect();
            let end_time = *timestamps.last().expect("empty animation channel");
            match reader.read_outputs().expect("missing keyframe values") {
                ReadOutputs::Translations(values) => {
                    tracks[index].translation = Spline {
                        timestamps,
                        values: values.map(Vec3::from_array).collect(),
                    };
                }
                ReadOutputs::Rotations(values) => {
                    tracks[index].rotation = Spline {
                        timestamps,
                        values: values.into_f32().map(Quat::from_array).collect(),
                    };
                }
                ReadOutputs::Scales(values) => {
                    tracks[index].scale = Spline {
                        timestamps,
                        values: values.map(Vec3::from_array).collect(),
                    };
                }
                ReadOutputs::MorphTargetWeights(_) => continue,
            }
            assert_eq!(
                channel.sampler().interpolation(),
                gltf::animation::Interpolation::Linear
            );
            max_time = max_time.max(end_time);
        }
        animations.insert(
            animation.name().unwrap_or_default().to_owned(),
            Animation {
                bones: tracks,
                max_time,
            },
        );
    }
    (bones, animations)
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

fn load_texture(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    path: impl AsRef<Path>,
    format: wgpu::TextureFormat,
) -> wgpu::Texture {
    let image = image::open(path)
        .expect("failed to load texture")
        .into_rgba8();
    let (width, height) = image.dimensions();
    let texture = device.create_texture(&wgpu::TextureDescriptor {
        label: Some("albedo texture"),
        size: wgpu::Extent3d {
            width,
            height,
            depth_or_array_layers: 1,
        },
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
        image.as_raw(),
        wgpu::TexelCopyBufferLayout {
            offset: 0,
            bytes_per_row: Some(4 * width),
            rows_per_image: Some(height),
        },
        wgpu::Extent3d {
            width,
            height,
            depth_or_array_layers: 1,
        },
    );

    texture
}

fn albedo_texture_path(material: gltf::Material<'_>) -> Option<&str> {
    let texture = material
        .pbr_metallic_roughness()
        .base_color_texture()?
        .texture();
    match texture.source().source() {
        gltf::image::Source::Uri { uri, .. } => Some(uri),
        gltf::image::Source::View { .. } => panic!("expected an external albedo texture"),
    }
}

fn read_attribute<'a, T: gltf::accessor::Item>(
    primitive: &gltf::Primitive,
    buffers: &'a [gltf::buffer::Data],
    semantic: Semantic,
    data_type: DataType,
    dimensions: Dimensions,
) -> gltf::accessor::Iter<'a, T> {
    let accessor = primitive.get(&semantic).expect("missing vertex attribute");
    assert_eq!(accessor.data_type(), data_type);
    assert_eq!(accessor.dimensions(), dimensions);
    gltf::accessor::Iter::new(accessor, |buffer| Some(&buffers[buffer.index()]))
        .expect("failed to read vertex attribute")
}

fn create_model(
    device: &wgpu::Device,
    primitive: &gltf::Primitive,
    buffers: &[gltf::buffer::Data],
    texture_bind_group: &wgpu::BindGroup,
) -> Model {
    let positions = read_attribute(
        primitive,
        buffers,
        Semantic::Positions,
        DataType::F32,
        Dimensions::Vec3,
    );
    let mut normals = read_attribute(
        primitive,
        buffers,
        Semantic::Normals,
        DataType::F32,
        Dimensions::Vec3,
    );
    let mut texcoords = read_attribute(
        primitive,
        buffers,
        Semantic::TexCoords(0),
        DataType::F32,
        Dimensions::Vec2,
    );
    let mut joints = read_attribute(
        primitive,
        buffers,
        Semantic::Joints(0),
        DataType::U8,
        Dimensions::Vec4,
    );
    let mut weights = read_attribute(
        primitive,
        buffers,
        Semantic::Weights(0),
        DataType::F32,
        Dimensions::Vec4,
    );
    for count in [normals.len(), texcoords.len(), joints.len(), weights.len()] {
        assert_eq!(count, positions.len());
    }

    let vertices: Vec<_> = positions
        .map(|position| Vertex {
            position,
            normal: normals.next().unwrap(),
            texcoord: texcoords.next().unwrap(),
            joints: joints.next().unwrap(),
            weights: weights.next().unwrap(),
        })
        .collect();
    let vertex_buffer = load_buffer(device, &vertices, wgpu::BufferUsages::VERTEX);

    let reader = primitive.reader(|buffer| Some(&buffers[buffer.index()]));
    let indices = reader.read_indices().expect("missing indices");
    let (index_buffer, index_format, index_count) = match indices {
        ReadIndices::U16(indices) => {
            let indices: Vec<_> = indices.collect();
            (
                load_buffer(device, &indices, wgpu::BufferUsages::INDEX),
                wgpu::IndexFormat::Uint16,
                indices.len() as u32,
            )
        }
        ReadIndices::U32(indices) => {
            let indices: Vec<_> = indices.collect();
            (
                load_buffer(device, &indices, wgpu::BufferUsages::INDEX),
                wgpu::IndexFormat::Uint32,
                indices.len() as u32,
            )
        }
        ReadIndices::U8(_) => panic!("unsupported glTF index format"),
    };

    Model {
        vertex_buffer,
        index_buffer,
        index_format,
        index_count,
        transparent: primitive.material().alpha_mode() == gltf::material::AlphaMode::Blend,
        texture_bind_group: texture_bind_group.clone(),
    }
}

struct Practice13 {
    // Used by the skeletal animation exercise.
    bones: Vec<Bone>,
    animations: HashMap<String, Animation>,
    models: Vec<Model>,
    depth_buffer: Option<wgpu::Texture>,
    depth_buffer_view: Option<wgpu::TextureView>,
    camera_uniform_buffer: wgpu::Buffer,
    lights_uniform_buffer: wgpu::Buffer,
    uniform_bind_group: wgpu::BindGroup,
    opaque_pipeline: wgpu::RenderPipeline,
    transparent_pipeline: wgpu::RenderPipeline,
    last_frame_start: Instant,
    time: f32,
    view_angle: f32,
    camera_distance: f32,
    camera_rotation: f32,
    camera_height: f32,
    paused: bool,
}

impl WgpuApp for Practice13 {
    fn new(app: &WgpuState) -> Self {
        let shader = load_shader_module(&app.device, Path::new(PROJECT_ROOT).join("shader.wgsl"))
            .expect("failed to load shader");

        let uniform_bind_group_layout =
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

        let lights_uniform_buffer = app.device.create_buffer(&wgpu::BufferDescriptor {
            label: None,
            size: mem::size_of::<LightsUniforms>() as wgpu::BufferAddress,
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::UNIFORM,
            mapped_at_creation: false,
        });

        let uniform_bind_group = app.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: None,
            layout: &uniform_bind_group_layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: camera_uniform_buffer.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: lights_uniform_buffer.as_entire_binding(),
                },
            ],
        });

        let texture_bind_group_layout =
            app.device
                .create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                    label: None,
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

        let pipeline_layout = app
            .device
            .create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                bind_group_layouts: &[
                    Some(&uniform_bind_group_layout),
                    Some(&texture_bind_group_layout),
                ],
                immediate_size: mem::size_of::<Immediates>() as u32,
                ..Default::default()
            });

        let opaque_descriptor = wgpu::RenderPipelineDescriptor {
            label: None,
            layout: Some(&pipeline_layout),
            vertex: wgpu::VertexState {
                module: &shader,
                entry_point: Some("vertexMain"),
                buffers: &[Some(wgpu::VertexBufferLayout {
                    array_stride: mem::size_of::<Vertex>() as wgpu::BufferAddress,
                    step_mode: wgpu::VertexStepMode::Vertex,
                    attributes: &[
                        wgpu::VertexAttribute {
                            offset: mem::offset_of!(Vertex, position) as wgpu::BufferAddress,
                            shader_location: 0,
                            format: wgpu::VertexFormat::Float32x3,
                        },
                        wgpu::VertexAttribute {
                            offset: mem::offset_of!(Vertex, normal) as wgpu::BufferAddress,
                            shader_location: 1,
                            format: wgpu::VertexFormat::Float32x3,
                        },
                        wgpu::VertexAttribute {
                            offset: mem::offset_of!(Vertex, texcoord) as wgpu::BufferAddress,
                            shader_location: 2,
                            format: wgpu::VertexFormat::Float32x2,
                        },
                        wgpu::VertexAttribute {
                            offset: mem::offset_of!(Vertex, joints) as wgpu::BufferAddress,
                            shader_location: 3,
                            format: wgpu::VertexFormat::Uint8x4,
                        },
                        wgpu::VertexAttribute {
                            offset: mem::offset_of!(Vertex, weights) as wgpu::BufferAddress,
                            shader_location: 4,
                            format: wgpu::VertexFormat::Float32x4,
                        },
                    ],
                })],
                compilation_options: Default::default(),
            },
            fragment: Some(wgpu::FragmentState {
                module: &shader,
                entry_point: Some("fragmentMain"),
                targets: &[Some(wgpu::ColorTargetState {
                    format: app.surface_format(),
                    blend: None,
                    write_mask: wgpu::ColorWrites::ALL,
                })],
                compilation_options: Default::default(),
            }),
            primitive: wgpu::PrimitiveState {
                topology: wgpu::PrimitiveTopology::TriangleList,
                cull_mode: None,
                ..Default::default()
            },
            depth_stencil: Some(wgpu::DepthStencilState {
                format: wgpu::TextureFormat::Depth24Plus,
                depth_write_enabled: Some(true),
                depth_compare: Some(wgpu::CompareFunction::Less),
                stencil: Default::default(),
                bias: Default::default(),
            }),
            multisample: Default::default(),
            multiview_mask: None,
            cache: None,
        };
        let opaque_pipeline = app.device.create_render_pipeline(&opaque_descriptor);

        let blend_component = wgpu::BlendComponent {
            src_factor: wgpu::BlendFactor::SrcAlpha,
            dst_factor: wgpu::BlendFactor::OneMinusSrcAlpha,
            operation: wgpu::BlendOperation::Add,
        };
        let transparent_pipeline =
            app.device
                .create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                    fragment: Some(wgpu::FragmentState {
                        module: &shader,
                        entry_point: Some("fragmentMain"),
                        targets: &[Some(wgpu::ColorTargetState {
                            format: app.surface_format(),
                            blend: Some(wgpu::BlendState {
                                color: blend_component,
                                alpha: blend_component,
                            }),
                            write_mask: wgpu::ColorWrites::ALL,
                        })],
                        compilation_options: Default::default(),
                    }),
                    depth_stencil: Some(wgpu::DepthStencilState {
                        format: wgpu::TextureFormat::Depth24Plus,
                        depth_write_enabled: Some(false),
                        depth_compare: Some(wgpu::CompareFunction::Less),
                        stencil: Default::default(),
                        bias: Default::default(),
                    }),
                    ..opaque_descriptor
                });

        let linear_sampler = app.device.create_sampler(&wgpu::SamplerDescriptor {
            label: None,
            address_mode_u: wgpu::AddressMode::Repeat,
            address_mode_v: wgpu::AddressMode::Repeat,
            address_mode_w: wgpu::AddressMode::Repeat,
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            ..Default::default()
        });

        let model_path = Path::new(PROJECT_ROOT).join("vampire/vampire.gltf");
        let model_root = model_path.parent().unwrap();
        let gltf::Gltf { document, blob } =
            gltf::Gltf::open(&model_path).expect("failed to load glTF");
        let buffers = gltf::import_buffers(&document, Some(model_root), blob)
            .expect("failed to load glTF buffers");
        let (bones, animations) = load_skeleton(&document, &buffers);

        let mut texture_bind_groups = HashMap::new();
        for mesh in document.meshes() {
            for primitive in mesh.primitives() {
                let Some(path) = albedo_texture_path(primitive.material()) else {
                    continue;
                };
                if texture_bind_groups.contains_key(path) {
                    continue;
                }

                let texture = load_texture(
                    &app.device,
                    &app.queue,
                    model_root.join(path),
                    wgpu::TextureFormat::Rgba8Unorm,
                );
                let texture_view = texture.create_view(&wgpu::TextureViewDescriptor::default());
                let bind_group = app.device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: None,
                    layout: &texture_bind_group_layout,
                    entries: &[
                        wgpu::BindGroupEntry {
                            binding: 0,
                            resource: wgpu::BindingResource::TextureView(&texture_view),
                        },
                        wgpu::BindGroupEntry {
                            binding: 1,
                            resource: wgpu::BindingResource::Sampler(&linear_sampler),
                        },
                    ],
                });
                texture_bind_groups.insert(path, bind_group);
            }
        }

        let mut models = Vec::new();
        for mesh in document.meshes() {
            for primitive in mesh.primitives() {
                let Some(path) = albedo_texture_path(primitive.material()) else {
                    continue;
                };
                models.push(create_model(
                    &app.device,
                    &primitive,
                    &buffers,
                    &texture_bind_groups[path],
                ));
            }
        }

        Self {
            bones,
            animations,
            models,
            depth_buffer: None,
            depth_buffer_view: None,
            camera_uniform_buffer,
            lights_uniform_buffer,
            uniform_bind_group,
            opaque_pipeline,
            transparent_pipeline,
            last_frame_start: Instant::now(),
            time: 0.0,
            view_angle: 0.0,
            camera_distance: 1.5,
            camera_rotation: 0.0,
            camera_height: 1.0,
            paused: false,
        }
    }

    fn redraw(&mut self, app: &mut WgpuState) {
        let Some(surface_texture) = app.begin_frame() else {
            return;
        };

        if self.depth_buffer.as_ref().is_none_or(|depth_buffer| {
            depth_buffer.width() != app.width() || depth_buffer.height() != app.height()
        }) {
            let depth_buffer = app.device.create_texture(&wgpu::TextureDescriptor {
                label: None,
                size: wgpu::Extent3d {
                    width: app.width(),
                    height: app.height(),
                    depth_or_array_layers: 1,
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: wgpu::TextureFormat::Depth24Plus,
                usage: wgpu::TextureUsages::RENDER_ATTACHMENT
                    | wgpu::TextureUsages::TRANSIENT_ATTACHMENT,
                view_formats: &[],
            });
            let depth_buffer_view =
                depth_buffer.create_view(&wgpu::TextureViewDescriptor::default());
            self.depth_buffer = Some(depth_buffer);
            self.depth_buffer_view = Some(depth_buffer_view);
        }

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
            self.view_angle += 2.0 * dt;
        }
        if app.keydown.contains(&KeyCode::KeyS) {
            self.view_angle -= 2.0 * dt;
        }

        let view_matrix = Mat4::from_translation(Vec3::new(0.0, 0.0, -self.camera_distance))
            * Mat4::from_rotation_x(self.view_angle)
            * Mat4::from_rotation_y(-self.camera_rotation)
            * Mat4::from_translation(Vec3::new(0.0, -self.camera_height, 0.0));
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
        app.queue.write_buffer(
            &self.camera_uniform_buffer,
            0,
            bytemuck::bytes_of(&camera_uniforms),
        );

        let lights_uniforms = LightsUniforms {
            light_direction: Vec3::new(1.0, 2.0, 3.0).normalize(),
            padding: 0.0,
        };
        app.queue.write_buffer(
            &self.lights_uniform_buffer,
            0,
            bytemuck::bytes_of(&lights_uniforms),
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
                            r: 0.8,
                            g: 0.8,
                            b: 1.0,
                            a: 0.0,
                        }),
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                    view: self.depth_buffer_view.as_ref().unwrap(),
                    depth_ops: Some(wgpu::Operations {
                        load: wgpu::LoadOp::Clear(1.0),
                        store: wgpu::StoreOp::Discard,
                    }),
                    stencil_ops: None,
                }),
                ..Default::default()
            });
            let immediates = Immediates {
                model: Mat4::IDENTITY,
            };
            render_pass.set_bind_group(0, &self.uniform_bind_group, &[]);
            for (transparent, pipeline) in [
                (false, &self.opaque_pipeline),
                (true, &self.transparent_pipeline),
            ] {
                render_pass.set_pipeline(pipeline);
                render_pass.set_immediates(0, bytemuck::bytes_of(&immediates));
                for model in &self.models {
                    if model.transparent != transparent {
                        continue;
                    }
                    render_pass.set_bind_group(1, &model.texture_bind_group, &[]);
                    render_pass.set_vertex_buffer(0, model.vertex_buffer.slice(..));
                    render_pass.set_index_buffer(model.index_buffer.slice(..), model.index_format);
                    render_pass.draw_indexed(0..model.index_count, 0, 0..1);
                }
            }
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
    run::<Practice13>(AppConfig {
        title: "Practice13",
        width: 1280,
        height: 720,
        srgb: false,
    });
}
