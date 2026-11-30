struct Particle {
    position: vec3f,
    size: f32,
    rotation: f32,
    age: f32,
    lifetime: f32,
    rngState: u32,
    velocity: vec3f,
    padding2: f32,
}

struct SimulationParameters {
    deltaTime: f32,
    activeCount: u32,
    padding: vec2u,
}

@group(0) @binding(0) var<storage, read_write> particles: array<Particle>;
@group(0) @binding(1) var<uniform> simulation: SimulationParameters;

struct RNG {
    state: u32,
}

fn xorshift32(value: u32) -> u32 {
    var result = value;
    result = result ^ (result << 13u);
    result = result ^ (result >> 17u);
    result = result ^ (result << 5u);
    return result;
}

fn rand(rng: ptr<function, RNG>) -> f32 {
    (*rng).state = xorshift32((*rng).state);
    return f32((*rng).state) / 4294967295.0;
}

fn resetParticle(id: u32, particle: ptr<function, Particle>) {
    var rng = RNG((*particle).rngState);
    if (rng.state == 0u) {
        rng.state = (id + 1u) * 747796405u + 2891336453u;
    }
    (*particle).position = vec3f(
        (rand(&rng) * 2.0 - 1.0) * 0.9,
        -0.8,
        (rand(&rng) * 2.0 - 1.0) * 0.6,
    );
    (*particle).velocity = vec3f(
        0.0,
        0.8 + rand(&rng) * 0.4,
        0.0,
    );
    (*particle).size = 0.5 + rand(&rng) * 1.8;
    (*particle).rotation = rand(&rng) * 6.28318530718;
    (*particle).age = 0.0;
    (*particle).lifetime = 1.9 / (*particle).velocity.y;
    (*particle).rngState = rng.state;
    (*particle).padding2 = 0.0;
}

@compute @workgroup_size(64)
fn computeMain(@builtin(global_invocation_id) id: vec3u) {
    if (id.x >= arrayLength(&particles)) {
        return;
    }

    var particle = particles[id.x];
    if (id.x >= simulation.activeCount) {
        particle.age = -1.0;
        particles[id.x] = particle;
        return;
    }

    if (particle.age < 0.0 || particle.age >= particle.lifetime || particle.position.y > 1.1) {
        resetParticle(id.x, &particle);
    } else {
        let dt = min(simulation.deltaTime, 0.05);
        particle.age += dt;
        particle.position += particle.velocity * dt;
        particle.size = max(0.12, particle.size - 0.36 * dt);
        particle.rotation += (0.5 + f32(id.x % 7u) * 0.13) * dt;
    }
    particles[id.x] = particle;
}
