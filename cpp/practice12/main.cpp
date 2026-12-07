#include <wgpu_app.hpp>
#include <file_utils.hpp>
#include <image_utils.hpp>
#include <math/math.hpp>

#include <webgpu.h>

#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <filesystem>
#include <iostream>
#include <iterator>
#include <numbers>
#include <optional>
#include <stdexcept>
#include <string>
#include <unordered_set>
#include <vector>

static std::filesystem::path const projectRoot = PROJECT_ROOT;
constexpr WGPUExtent3D CLOUD_TEXTURE_SIZE{126, 86, 154};
constexpr std::uint32_t BLUE_NOISE_SIZE = 256;

struct CameraUniforms
{
    math::matrix4f viewProjectionTranspose;
    math::vector3f position;
    float padding = 0.f;
};

struct VolumeUniforms
{
    math::vector3f bboxMin;
    float padding = 0.f;
    math::vector3f bboxMax;
    float padding2 = 0.f;
    math::vector3f lightDirection;
    float padding3 = 0.f;
    math::vector3f lightIntensity;
    float padding4 = 0.f;
};

struct Vertex
{
    math::vector3f position;
};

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
    WGPUBuffer buffer = createBuffer(device, data.size() * sizeof(T), usage);
    wgpuQueueWriteBuffer(queue, buffer, 0, data.data(), data.size() * sizeof(T));
    return buffer;
}

WGPUTexture loadCloudTexture(WGPUDevice device, WGPUQueue queue, std::filesystem::path const & path) {
    std::string const data = loadFile(path);
    std::size_t const expectedSize = static_cast<std::size_t>(CLOUD_TEXTURE_SIZE.width)
        * CLOUD_TEXTURE_SIZE.height * CLOUD_TEXTURE_SIZE.depthOrArrayLayers;
    if (data.size() != expectedSize) {
        throw std::runtime_error("Unexpected cloud data size in " + path.string() + ": expected "
            + std::to_string(expectedSize) + " bytes, got " + std::to_string(data.size()));
    }

    WGPUTextureDescriptor descriptor = WGPU_TEXTURE_DESCRIPTOR_INIT;
    descriptor.usage = WGPUTextureUsage_CopyDst | WGPUTextureUsage_TextureBinding;
    descriptor.dimension = WGPUTextureDimension_3D;
    descriptor.size = CLOUD_TEXTURE_SIZE;
    descriptor.format = WGPUTextureFormat_R8Unorm;
    descriptor.mipLevelCount = 1;
    WGPUTexture texture = wgpuDeviceCreateTexture(device, &descriptor);
    if (!texture)
        throw std::runtime_error("Failed to create cloud volume texture");

    WGPUTexelCopyTextureInfo destination{
        .texture = texture,
        .mipLevel = 0,
        .origin = {0, 0, 0},
        .aspect = WGPUTextureAspect_All,
    };
    WGPUTexelCopyBufferLayout layout{
        .offset = 0,
        .bytesPerRow = CLOUD_TEXTURE_SIZE.width,
        .rowsPerImage = CLOUD_TEXTURE_SIZE.height,
    };
    wgpuQueueWriteTexture(queue, &destination, data.data(), data.size(), &layout, &CLOUD_TEXTURE_SIZE);
    return texture;
}

WGPUTexture loadBlueNoiseTexture(WGPUDevice device, WGPUQueue queue, std::filesystem::path const & path) {
    Image image = loadImage(path);
    if (!image.pixels || image.width != BLUE_NOISE_SIZE || image.height != BLUE_NOISE_SIZE) {
        throw std::runtime_error("Failed to load 256x256 RGBA blue noise image from " + path.string());
    }
    static_assert(sizeof(Image::Pixel) == 4);

    WGPUTextureDescriptor descriptor = WGPU_TEXTURE_DESCRIPTOR_INIT;
    descriptor.usage = WGPUTextureUsage_CopyDst | WGPUTextureUsage_TextureBinding;
    descriptor.dimension = WGPUTextureDimension_2D;
    descriptor.size = {image.width, image.height, 1};
    descriptor.format = WGPUTextureFormat_RGBA8Unorm;
    descriptor.mipLevelCount = 1;
    WGPUTexture texture = wgpuDeviceCreateTexture(device, &descriptor);
    if (!texture)
        throw std::runtime_error("Failed to create blue noise texture");

    WGPUTexelCopyTextureInfo destination{
        .texture = texture,
        .mipLevel = 0,
        .origin = {0, 0, 0},
        .aspect = WGPUTextureAspect_All,
    };
    WGPUTexelCopyBufferLayout layout{
        .offset = 0,
        .bytesPerRow = image.width * 4u,
        .rowsPerImage = image.height,
    };
    WGPUExtent3D size{image.width, image.height, 1};
    std::size_t const dataSize = static_cast<std::size_t>(image.width) * image.height * sizeof(Image::Pixel);
    wgpuQueueWriteTexture(queue, &destination, image.pixels.get(), dataSize, &layout, &size);
    return texture;
}

WGPUSampler createCloudSampler(WGPUDevice device) {
    WGPUSamplerDescriptor descriptor = WGPU_SAMPLER_DESCRIPTOR_INIT;
    descriptor.addressModeU = WGPUAddressMode_ClampToEdge;
    descriptor.addressModeV = WGPUAddressMode_ClampToEdge;
    descriptor.addressModeW = WGPUAddressMode_ClampToEdge;
    descriptor.magFilter = WGPUFilterMode_Linear;
    descriptor.minFilter = WGPUFilterMode_Linear;
    descriptor.mipmapFilter = WGPUMipmapFilterMode_Nearest;
    return wgpuDeviceCreateSampler(device, &descriptor);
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
    entries[0].visibility = WGPUShaderStage_Vertex | WGPUShaderStage_Fragment;
    entries[0].buffer.type = WGPUBufferBindingType_Uniform;
    entries[1].binding = 1;
    entries[1].visibility = WGPUShaderStage_Vertex | WGPUShaderStage_Fragment;
    entries[1].buffer.type = WGPUBufferBindingType_Uniform;
    entries[2].binding = 2;
    entries[2].visibility = WGPUShaderStage_Fragment;
    entries[2].texture.sampleType = WGPUTextureSampleType_Float;
    entries[2].texture.viewDimension = WGPUTextureViewDimension_3D;
    entries[3].binding = 3;
    entries[3].visibility = WGPUShaderStage_Fragment;
    entries[3].sampler.type = WGPUSamplerBindingType_Filtering;
    entries[4].binding = 4;
    entries[4].visibility = WGPUShaderStage_Fragment;
    entries[4].texture.sampleType = WGPUTextureSampleType_Float;
    entries[4].texture.viewDimension = WGPUTextureViewDimension_2D;

    WGPUBindGroupLayoutDescriptor bindGroupLayoutDescriptor = WGPU_BIND_GROUP_LAYOUT_DESCRIPTOR_INIT;
    bindGroupLayoutDescriptor.entries = entries;
    bindGroupLayoutDescriptor.entryCount = std::size(entries);

    return wgpuDeviceCreateBindGroupLayout(device, &bindGroupLayoutDescriptor);
}

WGPUBindGroup createBindGroup(WGPUDevice device, WGPUBindGroupLayout bindGroupLayout,
        WGPUBuffer cameraUniformBuffer, WGPUBuffer volumeUniformBuffer,
        WGPUTextureView cloudTextureView, WGPUSampler cloudSampler, WGPUTextureView blueNoiseTextureView) {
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
    entries[1].buffer = volumeUniformBuffer;
    entries[1].size = WGPU_WHOLE_SIZE;
    entries[2].binding = 2;
    entries[2].textureView = cloudTextureView;
    entries[3].binding = 3;
    entries[3].sampler = cloudSampler;
    entries[4].binding = 4;
    entries[4].textureView = blueNoiseTextureView;

    WGPUBindGroupDescriptor descriptor = WGPU_BIND_GROUP_DESCRIPTOR_INIT;
    descriptor.layout = bindGroupLayout;
    descriptor.entries = entries;
    descriptor.entryCount = std::size(entries);

    return wgpuDeviceCreateBindGroup(device, &descriptor);
}

WGPURenderPipeline createPipeline(WGPUDevice device, WGPUShaderModule shaderModule, WGPUTextureFormat surfaceFormat, WGPUBindGroupLayout bindGroupLayout) {
    WGPUPipelineLayoutDescriptor pipelineLayoutDescriptor = WGPU_PIPELINE_LAYOUT_DESCRIPTOR_INIT;
    pipelineLayoutDescriptor.bindGroupLayoutCount = 1;
    pipelineLayoutDescriptor.bindGroupLayouts = &bindGroupLayout;
    WGPUPipelineLayout pipelineLayout = wgpuDeviceCreatePipelineLayout(device, &pipelineLayoutDescriptor);

    WGPUColorTargetState colorTargetState = WGPU_COLOR_TARGET_STATE_INIT;
    colorTargetState.format = surfaceFormat;
    colorTargetState.writeMask = WGPUColorWriteMask_All;

    WGPUFragmentState fragmentState = WGPU_FRAGMENT_STATE_INIT;
    fragmentState.module = shaderModule;
    fragmentState.entryPoint = {"fragmentMain", WGPU_STRLEN};
    fragmentState.targetCount = 1;
    fragmentState.targets = &colorTargetState;

    WGPUVertexAttribute attribute = WGPU_VERTEX_ATTRIBUTE_INIT;
    attribute.offset = offsetof(Vertex, position);
    attribute.shaderLocation = 0;
    attribute.format = WGPUVertexFormat_Float32x3;

    WGPUVertexBufferLayout vertexBufferLayout = WGPU_VERTEX_BUFFER_LAYOUT_INIT;
    vertexBufferLayout.arrayStride = sizeof(Vertex);
    vertexBufferLayout.attributeCount = 1;
    vertexBufferLayout.attributes = &attribute;

    WGPURenderPipelineDescriptor renderPipelineDescriptor = WGPU_RENDER_PIPELINE_DESCRIPTOR_INIT;
    renderPipelineDescriptor.layout = pipelineLayout;
    renderPipelineDescriptor.vertex.module = shaderModule;
    renderPipelineDescriptor.vertex.entryPoint = {"vertexMain", WGPU_STRLEN};
    renderPipelineDescriptor.vertex.buffers = &vertexBufferLayout;
    renderPipelineDescriptor.vertex.bufferCount = 1;
    renderPipelineDescriptor.primitive.topology = WGPUPrimitiveTopology_TriangleList;
    renderPipelineDescriptor.primitive.cullMode = WGPUCullMode_Front;
    renderPipelineDescriptor.fragment = &fragmentState;
    WGPURenderPipeline renderPipeline = wgpuDeviceCreateRenderPipeline(device, &renderPipelineDescriptor);
    wgpuPipelineLayoutRelease(pipelineLayout);
    return renderPipeline;
}

int main() try {
    WgpuApp app("Practice12", 1280, 720, true);
    WGPUBindGroupLayout bindGroupLayout = createBindGroupLayout(app.device());
    WGPUShaderModule shaderModule = createShaderModule(app.device(), projectRoot / "shader.wgsl");
    WGPURenderPipeline renderPipeline = createPipeline(app.device(), shaderModule, app.surfaceFormat(), bindGroupLayout);

    WGPUBuffer cameraUniformBuffer = createBuffer(app.device(), sizeof(CameraUniforms), WGPUBufferUsage_Uniform);
    WGPUBuffer volumeUniformBuffer = createBuffer(app.device(), sizeof(VolumeUniforms), WGPUBufferUsage_Uniform);
    WGPUTexture cloudTexture = loadCloudTexture(app.device(), app.queue(), projectRoot / "disney_cloud.data");
    WGPUTextureView cloudTextureView = wgpuTextureCreateView(cloudTexture, nullptr);
    WGPUTexture blueNoiseTexture = loadBlueNoiseTexture(app.device(), app.queue(), projectRoot / "blue_noise.png");
    WGPUTextureView blueNoiseTextureView = wgpuTextureCreateView(blueNoiseTexture, nullptr);
    WGPUSampler cloudSampler = createCloudSampler(app.device());
    if (!cloudTextureView || !blueNoiseTextureView || !cloudSampler)
        throw std::runtime_error("Failed to create volume texture views or sampler");
    WGPUBindGroup bindGroup = createBindGroup(app.device(), bindGroupLayout, cameraUniformBuffer,
        volumeUniformBuffer, cloudTextureView, cloudSampler, blueNoiseTextureView);

    std::vector<Vertex> cubeVertices = {
        {{0.f, 0.f, 0.f}},
        {{1.f, 0.f, 0.f}},
        {{0.f, 1.f, 0.f}},
        {{1.f, 1.f, 0.f}},
        {{0.f, 0.f, 1.f}},
        {{1.f, 0.f, 1.f}},
        {{0.f, 1.f, 1.f}},
        {{1.f, 1.f, 1.f}},
    };
    std::vector<std::uint32_t> cubeIndices = {
        0, 2, 1, 1, 2, 3,
        4, 5, 6, 6, 5, 7,
        0, 1, 4, 4, 1, 5,
        2, 6, 3, 3, 6, 7,
        0, 4, 2, 2, 4, 6,
        1, 3, 5, 5, 3, 7,
    };
    std::uint32_t const cubeIndexCount = static_cast<std::uint32_t>(cubeIndices.size());

    WGPUBuffer vertexBuffer = loadBuffer(app.device(), app.queue(), cubeVertices, WGPUBufferUsage_Vertex);
    WGPUBuffer indexBuffer = loadBuffer(app.device(), app.queue(), cubeIndices, WGPUBufferUsage_Index);

    math::vector3f const cloudBboxMax{
        CLOUD_TEXTURE_SIZE.width / 100.f,
        CLOUD_TEXTURE_SIZE.height / 100.f,
        CLOUD_TEXTURE_SIZE.depthOrArrayLayers / 100.f,
    };
    math::vector3f const cloudBboxMin = -cloudBboxMax;
    auto lastFrameStart = std::chrono::high_resolution_clock::now();
    float time = 0.f;
    float viewAngle = std::numbers::pi_v<float> / 6.f;
    float cameraDistance = 3.f;
    float cameraRotation = std::numbers::pi_v<float> / 4.f;
    bool paused = false;
    std::unordered_set<SDL_Keycode> keydown;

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
                if (keydown.insert(event.key.key).second && event.key.key == SDLK_SPACE) {
                    paused = !paused;
                }
                break;
            case SDL_EVENT_KEY_UP:
                keydown.erase(event.key.key);
                break;
            }
        }

        if (!running)
            break;

        std::optional<WGPUSurfaceTexture> surfaceTexture = app.beginFrame();
        if (!surfaceTexture)
            continue;

        auto const now = std::chrono::high_resolution_clock::now();
        float const dt = std::chrono::duration<float>(now - lastFrameStart).count();
        lastFrameStart = now;
        if (!paused)
            time += dt;

        if (keydown.contains(SDLK_UP)) cameraDistance -= 3.f * dt;
        if (keydown.contains(SDLK_DOWN)) cameraDistance += 3.f * dt;
        if (keydown.contains(SDLK_A)) cameraRotation -= 2.f * dt;
        if (keydown.contains(SDLK_D)) cameraRotation += 2.f * dt;
        if (keydown.contains(SDLK_W)) viewAngle -= 2.f * dt;
        if (keydown.contains(SDLK_S)) viewAngle += 2.f * dt;

        math::matrix4f const view = math::translation(math::vector{0.f, 0.f, - cameraDistance})
            * math::rotation_yz(viewAngle)
            * math::rotation_xz(cameraRotation);
        math::matrix4f const projection = math::perspective(std::numbers::pi_v<float> / 3.f,
            app.width() * 1.f / app.height(), 0.1f, 100.f);
        math::matrix4f const inverseView = math::inverse(view).value();
        CameraUniforms const cameraUniforms {
            .viewProjectionTranspose = math::transpose(projection * view),
            .position = math::head<3>(inverseView * math::vector{0.f, 0.f, 0.f, 1.f}),
        };
        math::vector3f const lightDirection = math::normalized(math::vector3f{std::cos(time), 1.f, std::sin(time)});
        VolumeUniforms const volumeUniforms {
            .bboxMin = cloudBboxMin,
            .bboxMax = cloudBboxMax,
            .lightDirection = lightDirection,
            .lightIntensity = {16.f, 14.f, 12.f},
        };
        wgpuQueueWriteBuffer(app.queue(), cameraUniformBuffer, 0, &cameraUniforms, sizeof(cameraUniforms));
        wgpuQueueWriteBuffer(app.queue(), volumeUniformBuffer, 0, &volumeUniforms, sizeof(volumeUniforms));

        WGPUTextureView targetView = wgpuTextureCreateView(surfaceTexture->texture, nullptr);
        WGPUCommandEncoder encoder = wgpuDeviceCreateCommandEncoder(app.device(), nullptr);

        WGPURenderPassColorAttachment colorAttachment = WGPU_RENDER_PASS_COLOR_ATTACHMENT_INIT;
        colorAttachment.view = targetView;
        colorAttachment.loadOp = WGPULoadOp_Clear;
        colorAttachment.storeOp = WGPUStoreOp_Store;
        colorAttachment.clearValue = {0.6, 0.8, 1.0, 1.0};

        WGPURenderPassDescriptor renderPassDescriptor = WGPU_RENDER_PASS_DESCRIPTOR_INIT;
        renderPassDescriptor.colorAttachmentCount = 1;
        renderPassDescriptor.colorAttachments = &colorAttachment;
        WGPURenderPassEncoder renderPass = wgpuCommandEncoderBeginRenderPass(encoder, &renderPassDescriptor);

        wgpuRenderPassEncoderSetPipeline(renderPass, renderPipeline);
        wgpuRenderPassEncoderSetBindGroup(renderPass, 0, bindGroup, 0, nullptr);
        wgpuRenderPassEncoderSetVertexBuffer(renderPass, 0, vertexBuffer, 0, WGPU_WHOLE_SIZE);
        wgpuRenderPassEncoderSetIndexBuffer(renderPass, indexBuffer, WGPUIndexFormat_Uint32, 0, WGPU_WHOLE_SIZE);
        wgpuRenderPassEncoderDrawIndexed(renderPass, cubeIndexCount, 1, 0, 0, 0);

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

    wgpuBufferRelease(indexBuffer);
    wgpuBufferRelease(vertexBuffer);
    wgpuBindGroupRelease(bindGroup);
    wgpuSamplerRelease(cloudSampler);
    wgpuTextureViewRelease(blueNoiseTextureView);
    wgpuTextureRelease(blueNoiseTexture);
    wgpuTextureViewRelease(cloudTextureView);
    wgpuTextureRelease(cloudTexture);
    wgpuBufferRelease(volumeUniformBuffer);
    wgpuBufferRelease(cameraUniformBuffer);
    wgpuRenderPipelineRelease(renderPipeline);
    wgpuShaderModuleRelease(shaderModule);
    wgpuBindGroupLayoutRelease(bindGroupLayout);
} catch (const std::exception & e) {
    std::cerr << "error: " << e.what() << std::endl;
    return EXIT_FAILURE;
}
