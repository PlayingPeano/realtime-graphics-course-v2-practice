struct CameraUniforms {
    viewProjection: mat4x4f,
    position: vec3f,
}

struct VolumeUniforms {
    bboxMin: vec3f,
    bboxMax: vec3f,
    lightDirection: vec3f,
    lightIntensity: vec3f,
}

struct VertexIn {
    @location(0) position: vec3f,
}

struct VertexOut {
    @builtin(position) clipPosition: vec4f,
    @location(0) position: vec3f,
}

@group(0) @binding(0) var<uniform> camera: CameraUniforms;
@group(0) @binding(1) var<uniform> volume: VolumeUniforms;

@vertex
fn vertexMain(in: VertexIn) -> VertexOut {
    let position = volume.bboxMin + in.position * (volume.bboxMax - volume.bboxMin);
    return VertexOut(
        camera.viewProjection * vec4f(position, 1.0),
        position
    );
}

fn min3(value: vec3f) -> f32 {
    return min(value.x, min(value.y, value.z));
}

fn max3(value: vec3f) -> f32 {
    return max(value.x, max(value.y, value.z));
}

fn intersectBBox(origin: vec3f, direction: vec3f) -> vec2f {
    let t0 = (volume.bboxMin - origin) / direction;
    let t1 = (volume.bboxMax - origin) / direction;

    let tmin = min(t0, t1);
    let tmax = max(t0, t1);

    return vec2f(max3(tmin), min3(tmax));
}

const PI = 3.141592653589793;

@fragment
fn fragmentMain(in: VertexOut) -> @location(0) vec4f {
    return vec4f(0.25, 0.0, 0.25, 1.0);
}
