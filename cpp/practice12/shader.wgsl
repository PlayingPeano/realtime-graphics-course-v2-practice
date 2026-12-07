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
@group(0) @binding(2) var cloudTexture: texture_3d<f32>;
@group(0) @binding(3) var cloudSampler: sampler;
@group(0) @binding(4) var blueNoiseTexture: texture_2d<f32>;

const PI = 3.141592653589793;
const ABSORPTION = vec3f(0.05);
const SCATTERING = vec3f(10.0, 6.0, 2.0);
const EXTINCTION = ABSORPTION + SCATTERING;
const VIEW_STEPS = 64;
const LIGHT_STEPS = 16;
const PARALLEL_EPSILON = 1e-6;
const INTERVAL_INFINITY = 1e30;

@vertex
fn vertexMain(in: VertexIn) -> VertexOut {
    let position = volume.bboxMin + in.position * (volume.bboxMax - volume.bboxMin);
    return VertexOut(
        camera.viewProjection * vec4f(position, 1.0),
        position
    );
}

fn intersectSlab(origin: f32, direction: f32, slabMin: f32, slabMax: f32, interval: vec2f) -> vec2f {
    if (abs(direction) < PARALLEL_EPSILON) {
        if (origin < slabMin || origin > slabMax) {
            return vec2f(1.0, -1.0);
        }
        return interval;
    }

    let t0 = (slabMin - origin) / direction;
    let t1 = (slabMax - origin) / direction;
    return vec2f(max(interval.x, min(t0, t1)), min(interval.y, max(t0, t1)));
}

fn intersectBBox(origin: vec3f, direction: vec3f) -> vec2f {
    var interval = vec2f(-INTERVAL_INFINITY, INTERVAL_INFINITY);
    interval = intersectSlab(origin.x, direction.x, volume.bboxMin.x, volume.bboxMax.x, interval);
    interval = intersectSlab(origin.y, direction.y, volume.bboxMin.y, volume.bboxMax.y, interval);
    interval = intersectSlab(origin.z, direction.z, volume.bboxMin.z, volume.bboxMax.z, interval);
    return interval;
}

fn density(position: vec3f) -> f32 {
    let uvw = (position - volume.bboxMin) / (volume.bboxMax - volume.bboxMin);
    return textureSampleLevel(cloudTexture, cloudSampler, uvw, 0.0).r;
}

fn lightOpticalDepth(position: vec3f) -> vec3f {
    let interval = intersectBBox(position, volume.lightDirection);
    let tmin = max(interval.x, 0.0);
    let tmax = interval.y;
    if (tmax <= tmin) {
        return vec3f(0.0);
    }

    let ds = (tmax - tmin) / f32(LIGHT_STEPS);
    var opticalDepth = vec3f(0.0);
    for (var j = 0; j < LIGHT_STEPS; j += 1) {
        let t = tmin + (f32(j) + 0.5) * ds;
        let q = position + t * volume.lightDirection;
        opticalDepth += EXTINCTION * density(q) * ds;
    }
    return opticalDepth;
}

@fragment
fn fragmentMain(in: VertexOut) -> @location(0) vec4f {
    let direction = normalize(in.position - camera.position);
    let interval = intersectBBox(camera.position, direction);
    let tmin = max(interval.x, 0.0);
    let tmax = interval.y;
    if (tmax <= tmin) {
        discard;
    }

    let pixelCoord = vec2u(in.clipPosition.xy);
    let noiseSize = textureDimensions(blueNoiseTexture, 0);
    let noiseCoord = vec2i(pixelCoord % noiseSize);
    let jitter = textureLoad(blueNoiseTexture, noiseCoord, 0).r;

    let dt = (tmax - tmin) / f32(VIEW_STEPS);
    var opticalDepth = vec3f(0.0);
    var scatteredLight = vec3f(0.0);
    for (var i = 0; i < VIEW_STEPS; i += 1) {
        let t = tmin + (f32(i) + jitter) * dt;
        let p = camera.position + t * direction;
        let sampleDensity = density(p);
        if (sampleDensity <= 0.001) {
            continue;
        }

        let incomingLight = volume.lightIntensity * exp(-lightOpticalDepth(p));
        let viewTransmittance = exp(-opticalDepth);
        scatteredLight += incomingLight * viewTransmittance * sampleDensity
            * SCATTERING * dt / (4.0 * PI);
        opticalDepth += EXTINCTION * sampleDensity * dt;
    }

    let background = vec3f(0.6, 0.8, 1.0);
    let transmittance = exp(-opticalDepth);
    let color = scatteredLight + transmittance * background;
    return vec4f(color, 1.0);
}
