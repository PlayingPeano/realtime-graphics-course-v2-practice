#include <wgpu_app.hpp>
#include <file_utils.hpp>
#include <image_utils.hpp>
#include <math/math.hpp>

#include <webgpu.h>

#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstdint>
#include <exception>
#include <filesystem>
#include <iostream>
#include <numbers>
#include <unordered_set>

static std::filesystem::path const projectRoot = PROJECT_ROOT;

struct CameraUniforms
{
    math::matrix4f viewProjectionTranspose;
    math::vector3f position;
    float padding = 0.f;
};

struct Particle
{
    math::vector3f position;
    float size;
    float rotation;
    float age;
    float lifetime;
    std::uint32_t rngState;
    math::vector3f velocity;
    float padding2;
};

static_assert(offsetof(Particle, size) == 12);
static_assert(offsetof(Particle, rotation) == 16);
static_assert(offsetof(Particle, age) == 20);
static_assert(offsetof(Particle, rngState) == 28);
static_assert(offsetof(Particle, velocity) == 32);
static_assert(sizeof(Particle) == 48);

struct SimulationParameters
{
    float deltaTime;
    std::uint32_t activeCount;
    std::uint32_t padding[2]{};
};

static_assert(sizeof(SimulationParameters) == 16);

WGPUShaderModule createShaderModule(WGPUDevice device, std::filesystem::path const & path) {
    auto const source = loadFile(path);

    WGPUShaderSourceWGSL shaderSourceWGSL = WGPU_SHADER_SOURCE_WGSL_INIT;
    shaderSourceWGSL.code = {source.data(), source.size()};

    WGPUShaderModuleDescriptor shaderModuleDescriptor = WGPU_SHADER_MODULE_DESCRIPTOR_INIT;
    shaderModuleDescriptor.nextInChain = &shaderSourceWGSL.chain;

    return wgpuDeviceCreateShaderModule(device, &shaderModuleDescriptor);
}

WGPUBuffer createBuffer(WGPUDevice device, std::size_t size, WGPUBufferUsage usage) {
    WGPUBufferDescriptor bufferDescriptor = WGPU_BUFFER_DESCRIPTOR_INIT;
    bufferDescriptor.size = size;
    bufferDescriptor.usage = usage | WGPUBufferUsage_CopyDst;
    return wgpuDeviceCreateBuffer(device, &bufferDescriptor);
}

template <typename T>
WGPUBuffer loadBuffer(WGPUDevice device, WGPUQueue queue, std::vector<T> const & data, WGPUBufferUsage usage) {
    auto buffer = createBuffer(device, data.size() * sizeof(T), usage);
    wgpuQueueWriteBuffer(queue, buffer, 0, data.data(), data.size() * sizeof(T));
    return buffer;
}

WGPURenderPipeline createPipeline(WGPUDevice device, WGPUShaderModule shaderModule, WGPUTextureFormat surfaceFormat, WGPUBindGroupLayout bindGroupLayout) {
    WGPUPipelineLayoutDescriptor pipelineLayoutDescriptor = WGPU_PIPELINE_LAYOUT_DESCRIPTOR_INIT;
    pipelineLayoutDescriptor.bindGroupLayoutCount = 1;
    pipelineLayoutDescriptor.bindGroupLayouts = &bindGroupLayout;

    WGPUPipelineLayout pipelineLayout = wgpuDeviceCreatePipelineLayout(device, &pipelineLayoutDescriptor);

    WGPUColorTargetState colorTargetState = WGPU_COLOR_TARGET_STATE_INIT;
    colorTargetState.format = surfaceFormat;
    colorTargetState.writeMask = WGPUColorWriteMask_All;
    WGPUBlendState blendState = WGPU_BLEND_STATE_INIT;
    blendState.color.srcFactor = WGPUBlendFactor_SrcAlpha;
    blendState.color.dstFactor = WGPUBlendFactor_One;
    blendState.color.operation = WGPUBlendOperation_Add;
    blendState.alpha.srcFactor = WGPUBlendFactor_One;
    blendState.alpha.dstFactor = WGPUBlendFactor_One;
    blendState.alpha.operation = WGPUBlendOperation_Add;
    colorTargetState.blend = &blendState;

    WGPUFragmentState fragmentState = WGPU_FRAGMENT_STATE_INIT;
    fragmentState.module = shaderModule;
    fragmentState.entryPoint = {"fragmentMain", WGPU_STRLEN};
    fragmentState.targetCount = 1;
    fragmentState.targets = &colorTargetState;

    WGPUVertexAttribute attributes[5] = {
        WGPU_VERTEX_ATTRIBUTE_INIT,
        WGPU_VERTEX_ATTRIBUTE_INIT,
        WGPU_VERTEX_ATTRIBUTE_INIT,
        WGPU_VERTEX_ATTRIBUTE_INIT,
        WGPU_VERTEX_ATTRIBUTE_INIT,
    };
    attributes[0].offset = offsetof(Particle, position);
    attributes[0].shaderLocation = 0;
    attributes[0].format = WGPUVertexFormat_Float32x3;
    attributes[1].offset = offsetof(Particle, size);
    attributes[1].shaderLocation = 1;
    attributes[1].format = WGPUVertexFormat_Float32;
    attributes[2].offset = offsetof(Particle, rotation);
    attributes[2].shaderLocation = 2;
    attributes[2].format = WGPUVertexFormat_Float32;
    attributes[3].offset = offsetof(Particle, age);
    attributes[3].shaderLocation = 3;
    attributes[3].format = WGPUVertexFormat_Float32;
    attributes[4].offset = offsetof(Particle, lifetime);
    attributes[4].shaderLocation = 4;
    attributes[4].format = WGPUVertexFormat_Float32;

    WGPUVertexBufferLayout vertexBufferLayout = WGPU_VERTEX_BUFFER_LAYOUT_INIT;
    vertexBufferLayout.arrayStride = sizeof(Particle);
    vertexBufferLayout.attributeCount = std::size(attributes);
    vertexBufferLayout.attributes = attributes;
    vertexBufferLayout.stepMode = WGPUVertexStepMode_Instance;

    WGPURenderPipelineDescriptor renderPipelineDescriptor = WGPU_RENDER_PIPELINE_DESCRIPTOR_INIT;
    renderPipelineDescriptor.layout = pipelineLayout;
    renderPipelineDescriptor.vertex.module = shaderModule;
    renderPipelineDescriptor.vertex.entryPoint = {"vertexMain", WGPU_STRLEN};
    renderPipelineDescriptor.vertex.buffers = &vertexBufferLayout;
    renderPipelineDescriptor.vertex.bufferCount = 1;
    renderPipelineDescriptor.primitive.topology = WGPUPrimitiveTopology_TriangleList;
    renderPipelineDescriptor.primitive.cullMode = WGPUCullMode_None;
    renderPipelineDescriptor.fragment = &fragmentState;

    WGPURenderPipeline renderPipeline = wgpuDeviceCreateRenderPipeline(device, &renderPipelineDescriptor);
    wgpuPipelineLayoutRelease(pipelineLayout);

    return renderPipeline;
}

WGPUComputePipeline createComputePipeline(WGPUDevice device, WGPUShaderModule shaderModule,
                                          WGPUBindGroupLayout bindGroupLayout) {
    WGPUPipelineLayoutDescriptor pipelineLayoutDescriptor = WGPU_PIPELINE_LAYOUT_DESCRIPTOR_INIT;
    pipelineLayoutDescriptor.bindGroupLayoutCount = 1;
    pipelineLayoutDescriptor.bindGroupLayouts = &bindGroupLayout;
    WGPUPipelineLayout pipelineLayout = wgpuDeviceCreatePipelineLayout(device, &pipelineLayoutDescriptor);

    WGPUComputePipelineDescriptor descriptor = WGPU_COMPUTE_PIPELINE_DESCRIPTOR_INIT;
    descriptor.layout = pipelineLayout;
    descriptor.compute.module = shaderModule;
    descriptor.compute.entryPoint = {"computeMain", WGPU_STRLEN};
    WGPUComputePipeline pipeline = wgpuDeviceCreateComputePipeline(device, &descriptor);
    wgpuPipelineLayoutRelease(pipelineLayout);
    return pipeline;
}

WGPUTexture loadTexture(WGPUDevice device, WGPUQueue queue, std::filesystem::path const & path) {
    std::vector<Image> mipmaps;
    mipmaps.push_back(loadImage(path));

    while (mipmaps.back().width > 1 || mipmaps.back().height > 1) {
        mipmaps.push_back(downsample(mipmaps.back()));
    }

    WGPUTextureDescriptor textureDescriptor = WGPU_TEXTURE_DESCRIPTOR_INIT;
    textureDescriptor.usage = WGPUTextureUsage_CopyDst | WGPUTextureUsage_TextureBinding;
    textureDescriptor.dimension = WGPUTextureDimension_2D;
    textureDescriptor.size = {mipmaps.front().width, mipmaps.front().height, 1};
    textureDescriptor.format = WGPUTextureFormat_RGBA8Unorm;
    textureDescriptor.mipLevelCount = mipmaps.size();
    WGPUTexture texture = wgpuDeviceCreateTexture(device, &textureDescriptor);

    for (std::uint32_t level = 0; level < mipmaps.size(); ++level) {
        Image const & image = mipmaps[level];

        WGPUTexelCopyTextureInfo texelCopy {
            .texture = texture,
            .mipLevel = level,
            .origin = {0, 0, 0},
            .aspect = WGPUTextureAspect_All,
        };
        WGPUTexelCopyBufferLayout bufferLayout {
            .offset = 0,
            .bytesPerRow = image.width * 4,
            .rowsPerImage = image.height,
        };
        WGPUExtent3D writeSize{image.width, image.height, 1};
        wgpuQueueWriteTexture(queue, &texelCopy, image.pixels.get(), image.width * image.height * 4, &bufferLayout, &writeSize);
    }

    return texture;
}

WGPUTexture loadPaletteTexture(WGPUDevice device, WGPUQueue queue) {
    std::uint8_t const colors[] = {
        0,   0,   0,   0,
        220, 28,  8,   255,
        255, 145, 10,  255,
        255, 255, 220, 255,
    };
    WGPUTextureDescriptor descriptor = WGPU_TEXTURE_DESCRIPTOR_INIT;
    descriptor.usage = WGPUTextureUsage_CopyDst | WGPUTextureUsage_TextureBinding;
    descriptor.dimension = WGPUTextureDimension_1D;
    descriptor.size = {4, 1, 1};
    descriptor.format = WGPUTextureFormat_RGBA8Unorm;
    descriptor.mipLevelCount = 1;
    WGPUTexture texture = wgpuDeviceCreateTexture(device, &descriptor);

    WGPUTexelCopyTextureInfo destination{
        .texture = texture,
        .mipLevel = 0,
        .origin = {0, 0, 0},
        .aspect = WGPUTextureAspect_All,
    };
    WGPUTexelCopyBufferLayout layout{
        .offset = 0,
        .bytesPerRow = sizeof(colors),
        .rowsPerImage = 1,
    };
    WGPUExtent3D size{4, 1, 1};
    wgpuQueueWriteTexture(queue, &destination, colors, sizeof(colors), &layout, &size);
    return texture;
}

WGPUBindGroupLayout createBindGroupLayout(WGPUDevice device) {
    WGPUBindGroupLayoutEntry entries[5] = {
        WGPU_BIND_GROUP_LAYOUT_ENTRY_INIT,
        WGPU_BIND_GROUP_LAYOUT_ENTRY_INIT,
        WGPU_BIND_GROUP_LAYOUT_ENTRY_INIT,
        WGPU_BIND_GROUP_LAYOUT_ENTRY_INIT,
        WGPU_BIND_GROUP_LAYOUT_ENTRY_INIT,
    };
    entries[0].binding = 0;
    entries[0].visibility = WGPUShaderStage_Vertex;
    entries[0].buffer.type = WGPUBufferBindingType_Uniform;
    entries[1].binding = 1;
    entries[1].visibility = WGPUShaderStage_Fragment;
    entries[1].texture.viewDimension = WGPUTextureViewDimension_2D;
    entries[1].texture.sampleType = WGPUTextureSampleType_Float;
    entries[2].binding = 2;
    entries[2].visibility = WGPUShaderStage_Fragment;
    entries[2].sampler.type = WGPUSamplerBindingType_Filtering;
    entries[3].binding = 3;
    entries[3].visibility = WGPUShaderStage_Fragment;
    entries[3].texture.viewDimension = WGPUTextureViewDimension_1D;
    entries[3].texture.sampleType = WGPUTextureSampleType_Float;
    entries[4].binding = 4;
    entries[4].visibility = WGPUShaderStage_Fragment;
    entries[4].sampler.type = WGPUSamplerBindingType_Filtering;

    WGPUBindGroupLayoutDescriptor descriptor = WGPU_BIND_GROUP_LAYOUT_DESCRIPTOR_INIT;
    descriptor.entries = entries;
    descriptor.entryCount = std::size(entries);

    return wgpuDeviceCreateBindGroupLayout(device, &descriptor);
}

WGPUBindGroupLayout createSimulationBindGroupLayout(WGPUDevice device) {
    WGPUBindGroupLayoutEntry entries[2] = {
        WGPU_BIND_GROUP_LAYOUT_ENTRY_INIT,
        WGPU_BIND_GROUP_LAYOUT_ENTRY_INIT,
    };
    entries[0].binding = 0;
    entries[0].visibility = WGPUShaderStage_Compute;
    entries[0].buffer.type = WGPUBufferBindingType_Storage;
    entries[0].buffer.hasDynamicOffset = WGPU_FALSE;
    entries[0].buffer.minBindingSize = sizeof(Particle);
    entries[1].binding = 1;
    entries[1].visibility = WGPUShaderStage_Compute;
    entries[1].buffer.type = WGPUBufferBindingType_Uniform;
    entries[1].buffer.hasDynamicOffset = WGPU_FALSE;
    entries[1].buffer.minBindingSize = sizeof(SimulationParameters);

    WGPUBindGroupLayoutDescriptor descriptor = WGPU_BIND_GROUP_LAYOUT_DESCRIPTOR_INIT;
    descriptor.entries = entries;
    descriptor.entryCount = std::size(entries);
    return wgpuDeviceCreateBindGroupLayout(device, &descriptor);
}

int main() try {
    WgpuApp app("Practice11", 1280, 720, false);

    WGPUBindGroupLayout bindGroupLayout = createBindGroupLayout(app.device());
    WGPUShaderModule shaderModule = createShaderModule(app.device(), projectRoot / "shader.wgsl");
    WGPURenderPipeline renderPipeline = createPipeline(app.device(), shaderModule, app.surfaceFormat(), bindGroupLayout);
    WGPUBindGroupLayout simulationBindGroupLayout = createSimulationBindGroupLayout(app.device());
    WGPUShaderModule simulationShaderModule = createShaderModule(app.device(), projectRoot / "simulate.wgsl");
    WGPUComputePipeline simulationPipeline = createComputePipeline(
        app.device(), simulationShaderModule, simulationBindGroupLayout);

    WGPUBuffer cameraUniformBuffer = createBuffer(app.device(), sizeof(CameraUniforms), WGPUBufferUsage_Uniform);
    WGPUBuffer simulationUniformBuffer = createBuffer(
        app.device(), sizeof(SimulationParameters), WGPUBufferUsage_Uniform);

    WGPUTexture particleTexture = loadTexture(app.device(), app.queue(), projectRoot / "particle.png");
    WGPUTextureView particleTextureView = wgpuTextureCreateView(particleTexture, nullptr);
    WGPUTexture paletteTexture = loadPaletteTexture(app.device(), app.queue());
    WGPUTextureView paletteTextureView = wgpuTextureCreateView(paletteTexture, nullptr);

    WGPUSamplerDescriptor samplerDescriptor = WGPU_SAMPLER_DESCRIPTOR_INIT;
    samplerDescriptor.addressModeU = WGPUAddressMode_ClampToEdge;
    samplerDescriptor.addressModeV = WGPUAddressMode_ClampToEdge;
    samplerDescriptor.addressModeW = WGPUAddressMode_ClampToEdge;
    samplerDescriptor.magFilter = WGPUFilterMode_Linear;
    samplerDescriptor.minFilter = WGPUFilterMode_Linear;
    samplerDescriptor.mipmapFilter = WGPUMipmapFilterMode_Linear;
    WGPUSampler particleSampler = wgpuDeviceCreateSampler(app.device(), &samplerDescriptor);

    WGPUBindGroupEntry entries[5] = {
        WGPU_BIND_GROUP_ENTRY_INIT,
        WGPU_BIND_GROUP_ENTRY_INIT,
        WGPU_BIND_GROUP_ENTRY_INIT,
        WGPU_BIND_GROUP_ENTRY_INIT,
        WGPU_BIND_GROUP_ENTRY_INIT,
    };
    entries[0].binding = 0;
    entries[0].buffer = cameraUniformBuffer;
    entries[0].size = WGPU_WHOLE_SIZE;
    entries[1].binding = 1;
    entries[1].textureView = particleTextureView;
    entries[2].binding = 2;
    entries[2].sampler = particleSampler;
    entries[3].binding = 3;
    entries[3].textureView = paletteTextureView;
    entries[4].binding = 4;
    entries[4].sampler = particleSampler;

    WGPUBindGroupDescriptor bindGroupDescriptor = WGPU_BIND_GROUP_DESCRIPTOR_INIT;
    bindGroupDescriptor.layout = bindGroupLayout;
    bindGroupDescriptor.entries = entries;
    bindGroupDescriptor.entryCount = std::size(entries);
    WGPUBindGroup bindGroup = wgpuDeviceCreateBindGroup(app.device(), &bindGroupDescriptor);

    constexpr std::uint32_t particleCapacity = 256;
    std::vector<Particle> particles(particleCapacity);
    for (std::uint32_t i = 0; i < particles.size(); ++i) {
        particles[i].age = -1.f;
        particles[i].rngState = (i + 1u) * 747796405u + 2891336453u;
    }
    WGPUBuffer particleBuffer = loadBuffer(
        app.device(), app.queue(), particles, WGPUBufferUsage_Vertex | WGPUBufferUsage_Storage);

    WGPUBindGroupEntry simulationEntries[2] = {
        WGPU_BIND_GROUP_ENTRY_INIT,
        WGPU_BIND_GROUP_ENTRY_INIT,
    };
    simulationEntries[0].binding = 0;
    simulationEntries[0].buffer = particleBuffer;
    simulationEntries[0].size = sizeof(Particle) * particleCapacity;
    simulationEntries[1].binding = 1;
    simulationEntries[1].buffer = simulationUniformBuffer;
    simulationEntries[1].size = sizeof(SimulationParameters);
    WGPUBindGroupDescriptor simulationBindGroupDescriptor = WGPU_BIND_GROUP_DESCRIPTOR_INIT;
    simulationBindGroupDescriptor.layout = simulationBindGroupLayout;
    simulationBindGroupDescriptor.entries = simulationEntries;
    simulationBindGroupDescriptor.entryCount = std::size(simulationEntries);
    WGPUBindGroup simulationBindGroup = wgpuDeviceCreateBindGroup(
        app.device(), &simulationBindGroupDescriptor);

    auto lastFrameStart = std::chrono::high_resolution_clock::now();
    float camera_distance = 4.f;
    float camera_rotation = 0.f;
    float camera_azimuth = std::numbers::pi_v<float> / 12.f;
    std::unordered_set<SDL_Keycode> keydown;
    std::uint32_t activeParticleCount = 0;
    bool paused = false;

    bool running = true;
    while (running) {
        SDL_Event event;
        while (SDL_PollEvent(&event)) {
            switch (event.type) {
            case SDL_EVENT_QUIT:
                running = false;
                break;
            case SDL_EVENT_WINDOW_PIXEL_SIZE_CHANGED:
                app.resize(event.window.data1, event.window.data2);
                break;
            case SDL_EVENT_KEY_DOWN:
                keydown.insert(event.key.key);
                if (event.key.key == SDLK_SPACE && !event.key.repeat) {
                    paused = !paused;
                }
                break;
            case SDL_EVENT_KEY_UP:
                keydown.erase(event.key.key);
                break;
            }
        }

        std::optional<WGPUSurfaceTexture> surfaceTexture = app.beginFrame();
        if (!surfaceTexture) {
            continue;
        }

        auto const now = std::chrono::high_resolution_clock::now();
        float const dt = std::chrono::duration<float>(now - lastFrameStart).count();
        lastFrameStart = now;

        if (!paused && activeParticleCount < particleCapacity) {
            ++activeParticleCount;
        }

        if (keydown.contains(SDLK_LEFT)) camera_rotation += 3.f * dt;
        if (keydown.contains(SDLK_RIGHT)) camera_rotation -= 3.f * dt;
        if (keydown.contains(SDLK_UP)) camera_distance += 3.f * dt;
        if (keydown.contains(SDLK_DOWN)) camera_distance -= 3.f * dt;

        math::matrix4f const view = math::translation(math::vector{0.f, 0.f, - camera_distance})
            * math::rotation_yz(camera_azimuth)
            * math::rotation_xz(camera_rotation);
        math::matrix4f const projection = math::perspective(std::numbers::pi_v<float> / 3.f, app.width() * 1.f / app.height(), 0.01f, 100.f);
        math::matrix4f const inverseView = math::inverse(view).value();
        CameraUniforms const cameraUniforms {
            .viewProjectionTranspose = math::transpose(projection * view),
            .position = math::head<3>(inverseView * math::vector{0.f, 0.f, 0.f, 1.f}),
        };
        wgpuQueueWriteBuffer(app.queue(), cameraUniformBuffer, 0, &cameraUniforms, sizeof(cameraUniforms));

        WGPUTextureView targetView = wgpuTextureCreateView(surfaceTexture->texture, nullptr);
        WGPUCommandEncoder encoder = wgpuDeviceCreateCommandEncoder(app.device(), nullptr);

        if (!paused && activeParticleCount > 0) {
            SimulationParameters const parameters{
                .deltaTime = dt,
                .activeCount = activeParticleCount,
            };
            wgpuQueueWriteBuffer(
                app.queue(), simulationUniformBuffer, 0, &parameters, sizeof(parameters));
            WGPUComputePassEncoder simulationPass = wgpuCommandEncoderBeginComputePass(encoder, nullptr);
            wgpuComputePassEncoderSetPipeline(simulationPass, simulationPipeline);
            wgpuComputePassEncoderSetBindGroup(simulationPass, 0, simulationBindGroup, 0, nullptr);
            wgpuComputePassEncoderDispatchWorkgroups(
                simulationPass, (particleCapacity + 63) / 64, 1, 1);
            wgpuComputePassEncoderEnd(simulationPass);
            wgpuComputePassEncoderRelease(simulationPass);
        }

        WGPURenderPassColorAttachment colorAttachment = WGPU_RENDER_PASS_COLOR_ATTACHMENT_INIT;
        colorAttachment.view = targetView;
        colorAttachment.loadOp = WGPULoadOp_Clear;
        colorAttachment.storeOp = WGPUStoreOp_Store;
        colorAttachment.clearValue = {0.0, 0.0, 0.0, 1.0};

        WGPURenderPassDescriptor renderPassDescriptor = WGPU_RENDER_PASS_DESCRIPTOR_INIT;
        renderPassDescriptor.colorAttachmentCount = 1;
        renderPassDescriptor.colorAttachments = &colorAttachment;
        WGPURenderPassEncoder renderPass = wgpuCommandEncoderBeginRenderPass(encoder, &renderPassDescriptor);

        wgpuRenderPassEncoderSetPipeline(renderPass, renderPipeline);
        wgpuRenderPassEncoderSetBindGroup(renderPass, 0, bindGroup, 0, nullptr);
        wgpuRenderPassEncoderSetVertexBuffer(renderPass, 0, particleBuffer, 0, WGPU_WHOLE_SIZE);
        wgpuRenderPassEncoderDraw(renderPass, 6, activeParticleCount, 0, 0);

        wgpuRenderPassEncoderEnd(renderPass);
        wgpuRenderPassEncoderRelease(renderPass);

        WGPUCommandBuffer commandBuffer = wgpuCommandEncoderFinish(encoder, nullptr);
        wgpuCommandEncoderRelease(encoder);

        wgpuQueueSubmit(app.queue(), 1, &commandBuffer);
        wgpuCommandBufferRelease(commandBuffer);

        wgpuSurfacePresent(app.surface());

        wgpuTextureViewRelease(targetView);
        wgpuTextureRelease(surfaceTexture->texture);
    }

    wgpuBufferRelease(particleBuffer);
    wgpuBufferRelease(simulationUniformBuffer);
    wgpuBindGroupRelease(simulationBindGroup);
    wgpuComputePipelineRelease(simulationPipeline);
    wgpuShaderModuleRelease(simulationShaderModule);
    wgpuBindGroupLayoutRelease(simulationBindGroupLayout);
    wgpuBufferRelease(cameraUniformBuffer);
    wgpuBindGroupRelease(bindGroup);
    wgpuSamplerRelease(particleSampler);
    wgpuTextureViewRelease(particleTextureView);
    wgpuTextureRelease(particleTexture);
    wgpuTextureViewRelease(paletteTextureView);
    wgpuTextureRelease(paletteTexture);
    wgpuRenderPipelineRelease(renderPipeline);
    wgpuShaderModuleRelease(shaderModule);
    wgpuBindGroupLayoutRelease(bindGroupLayout);
} catch (const std::exception &e) {
    std::cerr << "error: " << e.what() << std::endl;
    return EXIT_FAILURE;
}
