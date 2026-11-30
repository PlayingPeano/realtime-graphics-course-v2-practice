struct VertexIn {
    @builtin(vertex_index) vertexIndex: u32,
    @location(0) position: vec3f,
    @location(1) size: f32,
    @location(2) rotation: f32,
    @location(3) age: f32,
    @location(4) lifetime: f32,
}

struct VertexOut {
    @builtin(position) position: vec4f,
    @location(0) texcoord: vec2f,
    @location(1) fade: f32,
}

struct Camera {
    viewProjection: mat4x4f,
    position: vec3f,
}

@group(0) @binding(0) var<uniform> camera: Camera;
@group(0) @binding(1) var particleTexture: texture_2d<f32>;
@group(0) @binding(2) var particleSampler: sampler;
@group(0) @binding(3) var paletteTexture: texture_1d<f32>;
@group(0) @binding(4) var paletteSampler: sampler;

const EXTENT = 0.05;

const QUAD_VERTICES = array<vec2f, 6>(
    vec2f(-1.0, -1.0),
    vec2f( 1.0, -1.0),
    vec2f(-1.0,  1.0),
    vec2f(-1.0,  1.0),
    vec2f( 1.0, -1.0),
    vec2f( 1.0,  1.0),
);

@vertex
fn vertexMain(in: VertexIn) -> VertexOut {
    let vertex = QUAD_VERTICES[in.vertexIndex];
    let localZ = normalize(camera.position - in.position);

    var referenceAxis = vec3f(0.0, 1.0, 0.0);
    if (abs(dot(localZ, referenceAxis)) > 0.99) {
        referenceAxis = vec3f(1.0, 0.0, 0.0);
    }
    let localX = normalize(cross(referenceAxis, localZ));
    let localY = cross(localZ, localX);

    let cosine = cos(in.rotation);
    let sine = sin(in.rotation);
    let rotated = vec2f(
        cosine * vertex.x - sine * vertex.y,
        sine * vertex.x + cosine * vertex.y,
    ) * (in.size * EXTENT);
    let worldPosition = in.position + localX * rotated.x + localY * rotated.y;

    var out: VertexOut;
    out.position = camera.viewProjection * vec4f(worldPosition, 1.0);
    out.texcoord = vertex * 0.5 + vec2f(0.5);
    out.fade = clamp(1.0 - in.age / in.lifetime, 0.0, 1.0);
    return out;
}

@fragment
fn fragmentMain(in: VertexOut) -> @location(0) vec4f {
    let textureAlpha = textureSample(particleTexture, particleSampler, in.texcoord).r;
    let alpha = textureAlpha * in.fade;
    let paletteColor = textureSampleLevel(paletteTexture, paletteSampler, alpha, 0.0);
    return vec4f(paletteColor.rgb, alpha);
}
