#include <vulkan/vulkan.hpp>
#include <vulkan/vulkan_raii.hpp>
VULKAN_HPP_DEFAULT_DISPATCH_LOADER_DYNAMIC_STORAGE

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <iostream>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

#if __has_include(<filesystem>)
  #include <filesystem>
  namespace fs = std::filesystem;
#endif

// ------------------------------- utils: read spv -------------------------------
static std::vector<char> readFileBytes(const std::string& path) {
    std::ifstream f(path, std::ios::binary | std::ios::ate);
    if (!f) throw std::runtime_error("Failed to open file: " + path);
    size_t size = (size_t)f.tellg();
    std::vector<char> data(size);
    f.seekg(0);
    f.read(data.data(), size);
    return data;
}

static std::vector<char> readSpvWithFallback(int argc, char** argv, const char* spvName) {
    (void)argc;
    try { return readFileBytes(spvName); } catch (...) {}

#if __has_include(<filesystem>)
    try {
        fs::path exePath = fs::path(argv[0]).lexically_normal();
        fs::path exeDir = exePath.has_parent_path() ? exePath.parent_path() : fs::current_path();
        return readFileBytes((exeDir / spvName).string());
    } catch (...) {}
#endif

    throw std::runtime_error(std::string("Cannot find ") + spvName + ". Ensure CMake copied it next to the executable.");
}

// ------------------------------- validation helpers -------------------------------
static bool hasLayer(const char* name) {
    auto layers = vk::enumerateInstanceLayerProperties();
    for (auto& l : layers) if (std::string(l.layerName) == name) return true;
    return false;
}
static bool hasInstanceExt(const char* name) {
    auto exts = vk::enumerateInstanceExtensionProperties(nullptr);
    for (auto& e : exts) if (std::string(e.extensionName) == name) return true;
    return false;
}
static VKAPI_ATTR VkBool32 VKAPI_CALL debugCallback(
    VkDebugUtilsMessageSeverityFlagBitsEXT severity,
    VkDebugUtilsMessageTypeFlagsEXT,
    const VkDebugUtilsMessengerCallbackDataEXT* cb,
    void*) {
    const char* sev =
        (severity & VK_DEBUG_UTILS_MESSAGE_SEVERITY_ERROR_BIT_EXT) ? "ERROR" :
        (severity & VK_DEBUG_UTILS_MESSAGE_SEVERITY_WARNING_BIT_EXT) ? "WARN" :
        (severity & VK_DEBUG_UTILS_MESSAGE_SEVERITY_INFO_BIT_EXT) ? "INFO" : "VERBOSE";
    std::cerr << "[VVL " << sev << "] " << cb->pMessage << "\n";
    return VK_FALSE;
}

// ------------------------------- memory helpers -------------------------------
static uint32_t findMemoryTypeIndex(vk::PhysicalDevice phys, uint32_t typeBits, vk::MemoryPropertyFlags props) {
    auto mp = phys.getMemoryProperties();
    for (uint32_t i = 0; i < mp.memoryTypeCount; ++i) {
        bool typeOk  = (typeBits & (1u << i)) != 0;
        bool propOk  = (mp.memoryTypes[i].propertyFlags & props) == props;
        if (typeOk && propOk) return i;
    }
    throw std::runtime_error("No suitable memory type found.");
}

/*
  一个“最小够用”的 buffer RAII：
  - demo 用 HOST_VISIBLE|HOST_COHERENT：CPU 可直接写入/读回
  - 真实工程通常 W/b/activation 放 DEVICE_LOCAL，用 staging 做上传/下载
*/
struct MappedBuffer {
    vk::DeviceSize size = 0;
    void* mapped = nullptr;

    vk::raii::DeviceMemory memory{nullptr};
    vk::raii::Buffer buffer{nullptr};

    MappedBuffer() = default;

    MappedBuffer(vk::raii::Device const& device,
                 vk::PhysicalDevice phys,
                 vk::DeviceSize sz,
                 vk::BufferUsageFlags usage,
                 vk::MemoryPropertyFlags memProps)
        : size(sz)
    {
        buffer = vk::raii::Buffer(device, vk::BufferCreateInfo({}, sz, usage, vk::SharingMode::eExclusive));
        vk::MemoryRequirements req = buffer.getMemoryRequirements();

        uint32_t memType = findMemoryTypeIndex(phys, req.memoryTypeBits, memProps);
        memory = vk::raii::DeviceMemory(device, vk::MemoryAllocateInfo(req.size, memType));

        buffer.bindMemory(*memory, 0);

        if (memProps & vk::MemoryPropertyFlagBits::eHostVisible) {
            mapped = memory.mapMemory(0, sz);
        }
    }

    ~MappedBuffer() {
        if (mapped) {
            try { memory.unmapMemory(); } catch (...) {}
            mapped = nullptr;
        }
    }

    MappedBuffer(MappedBuffer&& o) noexcept
        : size(o.size), mapped(o.mapped), memory(std::move(o.memory)), buffer(std::move(o.buffer)) {
        o.size = 0; o.mapped = nullptr;
    }
    MappedBuffer& operator=(MappedBuffer&& o) noexcept {
        if (this != &o) {
            this->~MappedBuffer();
            size = o.size;
            mapped = o.mapped;
            memory = std::move(o.memory);
            buffer = std::move(o.buffer);
            o.size = 0; o.mapped = nullptr;
        }
        return *this;
    }

    MappedBuffer(const MappedBuffer&) = delete;
    MappedBuffer& operator=(const MappedBuffer&) = delete;
};

// ------------------------------- MLP CPU reference -------------------------------
static inline float relu(float x) { return x > 0.f ? x : 0.f; }

/*
  我们把网络定义为 dims: [d0, d1, ..., dL]
  其中 L = hiddenLayers + 1（最后一层输出层）
  第 l 层参数：
    W[l] : [dims[l], dims[l+1]] row-major
    B[l] : [dims[l+1]]
*/
static void cpuMlpForward(
    const float* X0, float* Y,
    uint32_t Batch,
    const std::vector<uint32_t>& dims,
    const std::vector<std::vector<float>>& Ws,
    const std::vector<std::vector<float>>& Bs)
{
    const uint32_t L = (uint32_t)Ws.size();
    // 中间激活：我们用两个临时 buffer ping-pong（CPU 侧）
    std::vector<float> tmpA(Batch * dims[1]);
    std::vector<float> tmpB; // 可能需要更大，按需 resize

    const float* curIn = X0;
    std::vector<float>* curOutBuf = &tmpA;

    for (uint32_t l = 0; l < L; ++l) {
        uint32_t inD  = dims[l];
        uint32_t outD = dims[l + 1];

        if (l == L - 1) {
            // 最后一层输出直接写到 Y
            for (uint32_t b = 0; b < Batch; ++b) {
                for (uint32_t o = 0; o < outD; ++o) {
                    float acc = Bs[l][o];
                    for (uint32_t i = 0; i < inD; ++i) {
                        acc += curIn[b * inD + i] * Ws[l][i * outD + o];
                    }
                    Y[b * outD + o] = acc; // output layer: linear
                }
            }
        } else {
            // hidden layer: relu
            curOutBuf->assign(Batch * outD, 0.f);
            for (uint32_t b = 0; b < Batch; ++b) {
                for (uint32_t o = 0; o < outD; ++o) {
                    float acc = Bs[l][o];
                    for (uint32_t i = 0; i < inD; ++i) {
                        acc += curIn[b * inD + i] * Ws[l][i * outD + o];
                    }
                    (*curOutBuf)[b * outD + o] = relu(acc);
                }
            }

            // 下一层输入 = 当前输出
            curIn = curOutBuf->data();

            // 交换输出临时 buffer（为下一层准备）
            if (tmpB.size() != Batch * dims[l + 2]) tmpB.resize(Batch * dims[l + 2]);
            curOutBuf = (curOutBuf == &tmpA) ? &tmpB : &tmpA;
        }
    }
}

// ------------------------------- push constants -------------------------------
struct PushConsts {
    uint32_t Batch;
    uint32_t InDim;
    uint32_t OutDim;
    uint32_t UseRelu; // 1 hidden relu, 0 output linear
};

// ------------------------------- tiny CLI parse -------------------------------
static uint32_t parseArgU32(int argc, char** argv, const std::string& key, uint32_t def) {
    // 支持：--batch=1024 这种格式
    std::string prefix = "--" + key + "=";
    for (int i = 1; i < argc; ++i) {
        std::string s(argv[i]);
        if (s.rfind(prefix, 0) == 0) {
            return (uint32_t)std::stoul(s.substr(prefix.size()));
        }
    }
    return def;
}

int main(int argc, char** argv) {
    try {
        // 0) init dynamic dispatcher（不用 vk::DynamicLoader，避免 headers 版本变更坑）
        VULKAN_HPP_DEFAULT_DISPATCHER.init(::vkGetInstanceProcAddr);

        // ------------------- 你可以用命令行改网络配置 -------------------
        // hiddenLayers: 1~5
        uint32_t Batch        = parseArgU32(argc, argv, "batch", 4096);
        uint32_t DimIn        = parseArgU32(argc, argv, "in",    128);
        uint32_t DimOut       = parseArgU32(argc, argv, "out",   16);
        uint32_t HiddenLayers = parseArgU32(argc, argv, "hidden", 3);
        uint32_t HiddenDim    = parseArgU32(argc, argv, "h",     64);

        if (HiddenLayers < 1 || HiddenLayers > 5) {
            throw std::runtime_error("hiddenLayers must be in [1,5]. Use --hidden=1..5");
        }

        // dims = [Din, HiddenDim, ..., HiddenDim, Dout]
        std::vector<uint32_t> dims;
        dims.push_back(DimIn);
        for (uint32_t i = 0; i < HiddenLayers; ++i) dims.push_back(HiddenDim);
        dims.push_back(DimOut);

        const uint32_t L = HiddenLayers + 1; // 总层数（含输出层）
        std::cout << "MLP config: Batch=" << Batch
                  << " Din=" << DimIn
                  << " HiddenLayers=" << HiddenLayers
                  << " HiddenDim=" << HiddenDim
                  << " Dout=" << DimOut
                  << " (TotalLayers=" << L << ")\n";

        // ------------------- validation 开关 -------------------
        bool requestValidation = false;
#ifdef ENABLE_VULKAN_VALIDATION
        requestValidation = true;
#endif
        const char* kLayer = "VK_LAYER_KHRONOS_validation";
        bool enableValidation = requestValidation && hasLayer(kLayer);
        bool enableDebugUtils = enableValidation && hasInstanceExt(VK_EXT_DEBUG_UTILS_EXTENSION_NAME);

        std::vector<char const*> layers, exts;
        if (enableValidation) {
            layers.push_back(kLayer);
            if (enableDebugUtils) exts.push_back(VK_EXT_DEBUG_UTILS_EXTENSION_NAME);
        }

        // 1) instance + debug messenger
        vk::ApplicationInfo appInfo("vk_hpp_mlp_demo", 1, "NoEngine", 1, VK_API_VERSION_1_1);

        vk::DebugUtilsMessengerCreateInfoEXT dbgCI{};
        VkDebugUtilsMessengerCreateInfoEXT dbgCI_C{};
        if (enableDebugUtils) {
            dbgCI = vk::DebugUtilsMessengerCreateInfoEXT(
                {},
                vk::DebugUtilsMessageSeverityFlagBitsEXT::eWarning |
                vk::DebugUtilsMessageSeverityFlagBitsEXT::eError,
                vk::DebugUtilsMessageTypeFlagBitsEXT::eGeneral |
                vk::DebugUtilsMessageTypeFlagBitsEXT::eValidation |
                vk::DebugUtilsMessageTypeFlagBitsEXT::ePerformance,
                vk::PFN_DebugUtilsMessengerCallbackEXT(debugCallback),
                nullptr
            );
            dbgCI_C = (VkDebugUtilsMessengerCreateInfoEXT)dbgCI;
        }

        vk::InstanceCreateInfo ici({}, &appInfo,
                                   (uint32_t)layers.size(), layers.data(),
                                   (uint32_t)exts.size(), exts.data());
        if (enableDebugUtils) ici.pNext = &dbgCI_C;

        vk::raii::Context context;
        vk::raii::Instance instance(context, ici);
        VULKAN_HPP_DEFAULT_DISPATCHER.init(*instance);

        vk::raii::DebugUtilsMessengerEXT messenger{nullptr};
        if (enableDebugUtils) messenger = vk::raii::DebugUtilsMessengerEXT(instance, dbgCI);

        // 2) pick physical device + compute queue family
        vk::raii::PhysicalDevices physicalDevices(instance);
        if (physicalDevices.empty()) throw std::runtime_error("No Vulkan physical device found.");

        int bestScore = -1;
        size_t bestDevIdx = 0;
        uint32_t computeQF = UINT32_MAX;
        vk::QueueFamilyProperties chosenQFP{};

        for (size_t di = 0; di < physicalDevices.size(); ++di) {
            auto const& pd = physicalDevices[di];
            auto qfps = pd.getQueueFamilyProperties();

            int localBest = -1;
            uint32_t localQ = UINT32_MAX;
            vk::QueueFamilyProperties localQFP{};

            for (uint32_t qi = 0; qi < (uint32_t)qfps.size(); ++qi) {
                if (!(qfps[qi].queueFlags & vk::QueueFlagBits::eCompute)) continue;
                bool computeOnly = !(qfps[qi].queueFlags & vk::QueueFlagBits::eGraphics);
                int s = computeOnly ? 2 : 1;
                if (s > localBest) { localBest = s; localQ = qi; localQFP = qfps[qi]; }
            }
            if (localQ == UINT32_MAX) continue;
            if (localBest > bestScore) { bestScore = localBest; bestDevIdx = di; computeQF = localQ; chosenQFP = localQFP; }
        }
        if (bestScore < 0) throw std::runtime_error("No compute-capable queue family found.");

        vk::raii::PhysicalDevice const& physR = physicalDevices[bestDevIdx];
        vk::PhysicalDevice phys = *physR;

        auto props = phys.getProperties();
        std::cout << "Using GPU: " << props.deviceName << "\n";

        bool supportsTimestamps = (chosenQFP.timestampValidBits != 0);
        std::cout << "timestampPeriod: " << props.limits.timestampPeriod << " ns/tick\n";
        std::cout << "queue timestampValidBits: " << chosenQFP.timestampValidBits << "\n";

        // 3) device + queue
        float prio = 1.0f;
        vk::DeviceQueueCreateInfo dqci({}, computeQF, 1, &prio);
        vk::DeviceCreateInfo dci({}, 1, &dqci);

        vk::raii::Device device(physR, dci);
        VULKAN_HPP_DEFAULT_DISPATCHER.init(*device);

        vk::Queue queue = device.getQueue(computeQF, 0);

        // 4) command pool + cmd buffer
        vk::raii::CommandPool cmdPool(device, vk::CommandPoolCreateInfo(
            vk::CommandPoolCreateFlagBits::eResetCommandBuffer, computeQF));
        vk::raii::CommandBuffers cmdBuffers(device, vk::CommandBufferAllocateInfo(
            *cmdPool, vk::CommandBufferLevel::ePrimary, 1));
        vk::CommandBuffer cmd = *cmdBuffers.front();

        // 5) allocate buffers:
        //    X[0] 是输入，X[l] 是第 l 层输出（l=1..L）
        //    W[l], B[l] 是第 l 层参数（l=0..L-1）
        vk::MemoryPropertyFlags hostMem =
            vk::MemoryPropertyFlagBits::eHostVisible | vk::MemoryPropertyFlagBits::eHostCoherent;

        std::vector<MappedBuffer> X; X.reserve(L + 1);
        std::vector<MappedBuffer> W; W.reserve(L);
        std::vector<MappedBuffer> B; B.reserve(L);

        auto bufBytes = [](uint64_t nElem) { return vk::DeviceSize(nElem * sizeof(float)); };

        // X buffers
        X.emplace_back(device, phys, bufBytes(uint64_t(Batch) * dims[0]), vk::BufferUsageFlagBits::eStorageBuffer, hostMem);
        for (uint32_t l = 0; l < L; ++l) {
            X.emplace_back(device, phys, bufBytes(uint64_t(Batch) * dims[l + 1]), vk::BufferUsageFlagBits::eStorageBuffer, hostMem);
        }

        // W/B per layer
        for (uint32_t l = 0; l < L; ++l) {
            uint64_t wElems = uint64_t(dims[l]) * uint64_t(dims[l + 1]);
            uint64_t bElems = uint64_t(dims[l + 1]);
            W.emplace_back(device, phys, bufBytes(wElems), vk::BufferUsageFlagBits::eStorageBuffer, hostMem);
            B.emplace_back(device, phys, bufBytes(bElems), vk::BufferUsageFlagBits::eStorageBuffer, hostMem);
        }

        // 6) init data (random)
        std::mt19937 rng(114514);
        std::uniform_real_distribution<float> dist(-1.0f, 1.0f);

        // input X0
        {
            float* x0 = reinterpret_cast<float*>(X[0].mapped);
            for (uint64_t i = 0; i < uint64_t(Batch) * dims[0]; ++i) x0[i] = dist(rng);
        }

        // weights/bias
        for (uint32_t l = 0; l < L; ++l) {
            float* w = reinterpret_cast<float*>(W[l].mapped);
            float* b = reinterpret_cast<float*>(B[l].mapped);

            uint64_t wElems = uint64_t(dims[l]) * uint64_t(dims[l + 1]);
            uint64_t bElems = uint64_t(dims[l + 1]);

            // 小权重更稳定（避免爆）
            for (uint64_t i = 0; i < wElems; ++i) w[i] = dist(rng) * 0.05f;
            for (uint64_t i = 0; i < bElems; ++i) b[i] = dist(rng) * 0.01f;
        }

        // 清空输出 buffers
        for (uint32_t l = 1; l <= L; ++l) {
            std::memset(X[l].mapped, 0, size_t(X[l].size));
        }

        // 7) descriptor layout: X, W, B, Y
        std::array<vk::DescriptorSetLayoutBinding, 4> bindings = {
            vk::DescriptorSetLayoutBinding(0, vk::DescriptorType::eStorageBuffer, 1, vk::ShaderStageFlagBits::eCompute),
            vk::DescriptorSetLayoutBinding(1, vk::DescriptorType::eStorageBuffer, 1, vk::ShaderStageFlagBits::eCompute),
            vk::DescriptorSetLayoutBinding(2, vk::DescriptorType::eStorageBuffer, 1, vk::ShaderStageFlagBits::eCompute),
            vk::DescriptorSetLayoutBinding(3, vk::DescriptorType::eStorageBuffer, 1, vk::ShaderStageFlagBits::eCompute),
        };
        vk::raii::DescriptorSetLayout dsl(device, vk::DescriptorSetLayoutCreateInfo({}, (uint32_t)bindings.size(), bindings.data()));

        /*
          DescriptorPool 的关键点（你已经踩到并修了）：
          - vkFreeDescriptorSets 只有在 pool 创建时带 eFreeDescriptorSet 才合法
          - vk::raii::DescriptorSets 析构通常会调用 free（更 RAII）
          所以这里必须加 eFreeDescriptorSet，避免 validation 报错。
        */
        vk::DescriptorPoolSize poolSize(vk::DescriptorType::eStorageBuffer, 4 * L);
        vk::raii::DescriptorPool descPool(device,
            vk::DescriptorPoolCreateInfo(
                vk::DescriptorPoolCreateFlagBits::eFreeDescriptorSet, // <-- 你修复的关键
                L,                                                     // maxSets
                1,                                                     // poolSizeCount
                &poolSize));

        // 8) pipeline layout + pipeline
        vk::PushConstantRange pcr(vk::ShaderStageFlagBits::eCompute, 0, sizeof(PushConsts));
        vk::raii::PipelineLayout pipelineLayout(device, vk::PipelineLayoutCreateInfo({}, 1, &(*dsl), 1, &pcr));

        auto spv = readSpvWithFallback(argc, argv, "mlp_layer.comp.spv");
        vk::raii::ShaderModule shaderModule(device, vk::ShaderModuleCreateInfo(
            {}, spv.size(), reinterpret_cast<const uint32_t*>(spv.data())));
        vk::PipelineShaderStageCreateInfo stage({}, vk::ShaderStageFlagBits::eCompute, *shaderModule, "main");
        vk::ComputePipelineCreateInfo cpci({}, stage, *pipelineLayout);
        vk::raii::Pipeline pipeline = device.createComputePipeline(nullptr, cpci);

        // 9) 为每一层预先创建 descriptor set（避免 cmd buffer 里更新 descriptor）
        //    set[l] 绑定：X[l] (input), W[l], B[l], X[l+1] (output)
        std::vector<vk::raii::DescriptorSet> layerSets;
        layerSets.reserve(L);

        for (uint32_t l = 0; l < L; ++l) {
            vk::raii::DescriptorSets sets(device, vk::DescriptorSetAllocateInfo(*descPool, 1, &(*dsl)));
            vk::raii::DescriptorSet set = std::move(sets.front()); // 取出唯一的那个 set

            vk::DescriptorBufferInfo infoX(*X[l].buffer,   0, X[l].size);
            vk::DescriptorBufferInfo infoW(*W[l].buffer,   0, W[l].size);
            vk::DescriptorBufferInfo infoB(*B[l].buffer,   0, B[l].size);
            vk::DescriptorBufferInfo infoY(*X[l+1].buffer, 0, X[l+1].size);

            std::array<vk::WriteDescriptorSet, 4> writes = {
                vk::WriteDescriptorSet(*set, 0, 0, 1, vk::DescriptorType::eStorageBuffer, nullptr, &infoX),
                vk::WriteDescriptorSet(*set, 1, 0, 1, vk::DescriptorType::eStorageBuffer, nullptr, &infoW),
                vk::WriteDescriptorSet(*set, 2, 0, 1, vk::DescriptorType::eStorageBuffer, nullptr, &infoB),
                vk::WriteDescriptorSet(*set, 3, 0, 1, vk::DescriptorType::eStorageBuffer, nullptr, &infoY),
            };
            device.updateDescriptorSets(writes, {});

            layerSets.emplace_back(std::move(set));
        }

        // 10) timestamp query (optional)
        vk::raii::QueryPool queryPool{nullptr};
        if (supportsTimestamps) {
            queryPool = vk::raii::QueryPool(device, vk::QueryPoolCreateInfo({}, vk::QueryType::eTimestamp, 2, {}));
        }

        // 11) record cmd buffer: 多层 dispatch + 层间 compute barrier
        cmd.begin(vk::CommandBufferBeginInfo{});

        if (supportsTimestamps) {
            cmd.resetQueryPool(*queryPool, 0, 2);
            cmd.writeTimestamp(vk::PipelineStageFlagBits::eComputeShader, *queryPool, 0);
        }

        cmd.bindPipeline(vk::PipelineBindPoint::eCompute, *pipeline);

        auto ceilDiv = [](uint32_t a, uint32_t b) { return (a + b - 1) / b; };

        for (uint32_t l = 0; l < L; ++l) {
            uint32_t inD  = dims[l];
            uint32_t outD = dims[l + 1];
            uint32_t useRelu = (l == L - 1) ? 0u : 1u;

            // 绑定该层的 descriptor set（input/weight/bias/output 都固定）
            cmd.bindDescriptorSets(vk::PipelineBindPoint::eCompute, *pipelineLayout, 0, {*layerSets[l]}, {});

            PushConsts pc{Batch, inD, outD, useRelu};
            cmd.pushConstants(*pipelineLayout, vk::ShaderStageFlagBits::eCompute, 0, sizeof(PushConsts), &pc);

            // dispatch 维度：
            // - x 方向覆盖 outDim（每个线程负责一个 out neuron）
            // - y 方向覆盖 Batch（每个线程负责一个 batch 样本）
            uint32_t gx = ceilDiv(outD, 32);  // local_size_x=32
            uint32_t gy = Batch;
            cmd.dispatch(gx, gy, 1);

            // 层间依赖：下一层要读 X[l+1]，这一层刚写完 X[l+1]
            // 这属于 compute->compute 的“同队列同 stage”依赖，也要显式 barrier 保证可见性/顺序。
            if (l + 1 < L) {
                vk::BufferMemoryBarrier bmb(
                    vk::AccessFlagBits::eShaderWrite,
                    vk::AccessFlagBits::eShaderRead,
                    VK_QUEUE_FAMILY_IGNORED, VK_QUEUE_FAMILY_IGNORED,
                    *X[l+1].buffer, 0, X[l+1].size
                );
                cmd.pipelineBarrier(
                    vk::PipelineStageFlagBits::eComputeShader,
                    vk::PipelineStageFlagBits::eComputeShader,
                    {}, nullptr, bmb, nullptr
                );
            }
        }

        if (supportsTimestamps) {
            cmd.writeTimestamp(vk::PipelineStageFlagBits::eComputeShader, *queryPool, 1);
        }

        // 最终输出 X[L]：compute 写 -> host 读
        {
            vk::BufferMemoryBarrier bmb(
                vk::AccessFlagBits::eShaderWrite,
                vk::AccessFlagBits::eHostRead,
                VK_QUEUE_FAMILY_IGNORED, VK_QUEUE_FAMILY_IGNORED,
                *X[L].buffer, 0, X[L].size
            );
            cmd.pipelineBarrier(
                vk::PipelineStageFlagBits::eComputeShader,
                vk::PipelineStageFlagBits::eHost,
                {}, nullptr, bmb, nullptr
            );
        }

        cmd.end();

        // 12) submit + fence timing (wall time)
        vk::raii::Fence fence(device, vk::FenceCreateInfo{});
        vk::SubmitInfo si({}, {}, {}, 1, &cmd);

        auto t0 = std::chrono::high_resolution_clock::now();
        queue.submit(si, *fence);
        vk::Result wr = device.waitForFences(*fence, VK_TRUE, UINT64_MAX);
        if (wr != vk::Result::eSuccess) throw std::runtime_error("waitForFences failed");
        auto t1 = std::chrono::high_resolution_clock::now();
        double gpuWallMs = std::chrono::duration<double, std::milli>(t1 - t0).count();

        // 13) GPU timestamp timing (optional)
        double gpuTimestampMs = -1.0;
        if (supportsTimestamps) {
            std::array<uint64_t, 2> ts{};
            vk::Device rawDevice = *device;
            vk::Result r = rawDevice.getQueryPoolResults(
                *queryPool, 0, 2,
                sizeof(ts), ts.data(),
                sizeof(uint64_t),
                vk::QueryResultFlagBits::e64 | vk::QueryResultFlagBits::eWait
            );
            if (r == vk::Result::eSuccess) {
                double elapsedNs = double(ts[1] - ts[0]) * double(props.limits.timestampPeriod);
                gpuTimestampMs = elapsedNs / 1e6;
            }
        }

        // 14) CPU reference forward + compare
        // 把 GPU 侧用到的参数复制成 CPU 侧 vector，保证完全一致
        std::vector<std::vector<float>> Ws(L), Bs(L);
        for (uint32_t l = 0; l < L; ++l) {
            uint64_t wElems = uint64_t(dims[l]) * uint64_t(dims[l + 1]);
            uint64_t bElems = uint64_t(dims[l + 1]);
            Ws[l].assign((float*)W[l].mapped, (float*)W[l].mapped + wElems);
            Bs[l].assign((float*)B[l].mapped, (float*)B[l].mapped + bElems);
        }

        std::vector<float> cpuY(uint64_t(Batch) * DimOut);
        auto c0 = std::chrono::high_resolution_clock::now();
        cpuMlpForward(reinterpret_cast<float*>(X[0].mapped), cpuY.data(), Batch, dims, Ws, Bs);
        auto c1 = std::chrono::high_resolution_clock::now();
        double cpuMs = std::chrono::duration<double, std::milli>(c1 - c0).count();

        float* gpuY = reinterpret_cast<float*>(X[L].mapped);

        float maxAbsErr = 0.f, maxRelErr = 0.f;
        for (uint64_t i = 0; i < uint64_t(Batch) * DimOut; ++i) {
            float g = gpuY[i];
            float ref = cpuY[i];
            float absErr = std::fabs(g - ref);
            float relErr = absErr / (std::fabs(ref) + 1e-6f);
            maxAbsErr = std::max(maxAbsErr, absErr);
            maxRelErr = std::max(maxRelErr, relErr);
        }

        std::cout << "\nMLP forward done.\n";
        std::cout << "Max abs error: " << maxAbsErr << "\n";
        std::cout << "Max rel error: " << maxRelErr << "\n";
        std::cout << "Sample Y[0]: gpu=" << gpuY[0] << " cpu=" << cpuY[0] << "\n";
        std::cout << "CPU time: " << cpuMs << " ms\n";
        std::cout << "GPU time (submit->fence wall): " << gpuWallMs << " ms\n";
        if (supportsTimestamps && gpuTimestampMs >= 0.0) {
            std::cout << "GPU time (timestamps): " << gpuTimestampMs << " ms\n";
        } else {
            std::cout << "GPU timestamps unsupported/unavailable -> skipped.\n";
        }

        return 0;
    } catch (const std::exception& e) {
        std::cerr << "Fatal: " << e.what() << "\n";
        return 1;
    }
}
