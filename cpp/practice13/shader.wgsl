struct CameraUniforms {
    viewProjection: mat4x4f,
    position: vec3f,
}

struct LightsUniforms {
    lightDirection: vec3f,
}

struct Immediates {
    model: mat4x4f,
}

struct VertexIn {
    @location(0) position: vec3f,
    @location(1) normal: vec3f,
    @location(2) texcoord: vec2f,
    @location(3) joints: vec4u,
    @location(4) weights: vec4f,
}

struct VertexOut {
    @builtin(position) clipPosition: vec4f,
    @location(0) normal: vec3f,
    @location(1) texcoord: vec2f,
}

@group(0) @binding(0) var<uniform> camera: CameraUniforms;
@group(0) @binding(1) var<uniform> lights: LightsUniforms;
@group(1) @binding(0) var albedoTexture: texture_2d<f32>;
@group(1) @binding(1) var linearSampler: sampler;
@group(1) @binding(2) var<uniform> bones: array<mat4x4f, 128>;
var<immediate> immediates: Immediates;

@vertex
fn vertexMain(in: VertexIn) -> VertexOut {
    let average = bones[in.joints.x] * in.weights.x
        + bones[in.joints.y] * in.weights.y
        + bones[in.joints.z] * in.weights.z
        + bones[in.joints.w] * in.weights.w;
    let transform = immediates.model * average;
    return VertexOut(
        camera.viewProjection * transform * vec4f(in.position, 1.0),
        (transform * vec4f(in.normal, 0.0)).xyz,
        in.texcoord
    );
}

@fragment
fn fragmentMain(in: VertexOut) -> @location(0) vec4f {
    let albedoColor = textureSample(albedoTexture, linearSampler, in.texcoord);
    let ambient = 0.4;
    let diffuse = max(0.0, dot(normalize(in.normal), lights.lightDirection));
    return vec4f(albedoColor.rgb * (ambient + diffuse), albedoColor.a);
}
