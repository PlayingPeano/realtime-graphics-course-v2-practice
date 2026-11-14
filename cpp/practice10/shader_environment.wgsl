struct VertexOut {
    @builtin(position) clip_position: vec4f,
    @location(0) ndc: vec2f,
}

struct Camera {
    viewProjection: mat4x4f,
    position: vec3f,
    inverseViewProjection: mat4x4f,
}

const VERTICES = array<vec2f, 6>(
    vec2f(-1.0, -1.0),
    vec2f( 1.0, -1.0),
    vec2f(-1.0,  1.0),
    vec2f(-1.0,  1.0),
    vec2f( 1.0, -1.0),
    vec2f( 1.0,  1.0),
);

@group(0) @binding(0) var<uniform> camera: Camera;
@group(0) @binding(1) var linearSampler: sampler;
@group(0) @binding(5) var environmentTexture: texture_2d<f32>;

const PI = 3.1415926535;

fn environmentUv(dir: vec3f) -> vec2f {
    let x = atan2(dir.z, dir.x) / PI * 0.5 + 0.5;
    let y = -atan2(dir.y, length(dir.xz)) / PI + 0.5;
    return vec2f(x, y);
}

@vertex
fn vertexMain(@builtin(vertex_index) vertex_id: u32) -> VertexOut {
    let ndc = VERTICES[vertex_id];
    return VertexOut(vec4f(ndc, 0.0, 1.0), ndc);
}

@fragment
fn fragmentMain(in: VertexOut) -> @location(0) vec4f {
    let clip = vec4f(in.ndc, 1.0, 1.0);
    let world = camera.inverseViewProjection * clip;
    let dir = normalize(world.xyz / world.w - camera.position);
    return vec4f(textureSample(environmentTexture, linearSampler, environmentUv(dir)).rgb, 1.0);
}
