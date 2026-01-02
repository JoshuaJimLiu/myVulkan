// main.cpp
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
#include <tuple>
#include <vector>

#if __has_include(<filesystem>)
  #include <filesystem>
  namespace fs = std::filesystem;
#endif


/*
================================================================================
【Vulkan Compute 今日学习笔记（可直接贴在 main.cpp 顶部）】

这份注释不是“代码说明书”，而是把今天我们在 Vulkan Compute / Vulkan-Hpp(vk::raii) 里真正学到的关键规则，
用工程化视角整理成一份“不会踩坑的心智模型”。

-------------------------------------------------------------------------------
0) 先理解一个最重要的词：CommandBuffer 的“录制(Recording)”是什么？
-------------------------------------------------------------------------------
你在 C++ 里调用 vkCmdXXX(...) 并不是“立刻让 GPU 执行”，而是在 CPU 侧往 VkCommandBuffer 里写一份
“GPU 任务脚本 / 命令列表”。

典型链路（从“我想跑 shader”到“CPU 能读回结果”）：
  [Init阶段] 资源与可执行对象准备：
    - 创建 Buffer / 分配并 Bind Memory（Vulkan 显式内存管理）
    - 创建 DescriptorSetLayout / PipelineLayout（固定 shader 资源接口）
    - 创建 ComputePipeline（SPIR-V shader + pipeline layout）
    - 从 DescriptorPool 分配 DescriptorSet，并 vkUpdateDescriptorSets 写入具体 buffer 绑定

  [每次执行/每step] 录制命令脚本：
    vkBeginCommandBuffer(cmd)             // 进入 recording 状态，开始写脚本
      vkCmdBindPipeline(cmd, ...)         // 选择要执行的 pipeline(shader)
      vkCmdBindDescriptorSets(cmd, ...)   // 绑定 shader 要用的资源(A/B/C buffer 等)
      vkCmdPushConstants(cmd, ...)        // 传小参数(维度/步长/layer idx 等)
      vkCmdDispatch(cmd, ...)             // 安排一次 compute 工作（workgroup 数量）
      vkCmdPipelineBarrier(cmd, ...)      // 声明顺序与可见性（非常关键）
    vkEndCommandBuffer(cmd)               // 脚本写完，进入 executable 状态

  [提交] GPU 才真正开始跑：
    vkQueueSubmit(queue, cmd, fence/sem...)   // 把脚本交给队列（异步）
    vkWaitForFences(device, fence, ...)       // CPU 等 GPU 完成（时间点同步）

  [读回] 读回需要“完成 + 可见”两件事：
    - Fence/Wait：保证 GPU 已经跑完（完成时刻）
    - Barrier/Flush/Invalidate：保证写入对下一阶段可见（内存可见性）
      * 如果是 HOST_COHERENT 内存，通常不需要 flush/invalidate，但仍需要 fence/barrier。

PyTorch / CUDA Runtime 里这些步骤大多被框架隐藏（自动调度、自动同步、自动管理内存），
Vulkan 则要求你显式表达：资源、绑定、同步、生命周期。

-------------------------------------------------------------------------------
1) Vulkan 相对 OpenCL/CUDA “更细粒度、更工程化、更高要求”的点（今天的核心体感）
-------------------------------------------------------------------------------
(1) 显式资源/内存管理
  - VkBuffer/VkImage 只是“资源描述句柄”，真正存储是 VkDeviceMemory。
  - 你必须自己选 memoryTypeIndex、allocate、bind。
  - 工程上常用 VMA 之类 allocator 来降低样板代码。

(2) 显式绑定模型（Descriptor）
  - DescriptorSetLayout：声明 shader 需要什么资源（binding/type/count/stage）
  - DescriptorSet：本次执行用哪一个具体 buffer/image
  - PipelineLayout：把 “descriptor接口 + push constants” 固化成 pipeline 的 ABI

(3) 显式同步与可见性
  - Fence：CPU 等 GPU 完成（时间点）
  - Semaphore：GPU-GPU 阶段/队列衔接
  - Barrier：声明“谁写 -> 谁读”的顺序与可见性（stage mask + access mask）
  - 很多 bug 的根源不是算错，而是“写了但不可见 / 顺序不对”。

-------------------------------------------------------------------------------
2) 今日最关键的坑：DescriptorSet 生命周期 & CommandBuffer invalid（你遇到的 VVL 大爆炸）
-------------------------------------------------------------------------------
【硬规则】
  如果某个 VkCommandBuffer 在录制时引用/绑定过某个 VkDescriptorSet，
  那么在该 command buffer 仍可能被执行或仍被认为有效期间：
    - 你不能 destroy/free/reset pool 导致这个 descriptor set 失效
    - 你不能 update 这个 descriptor set（除非启用了 UPDATE_AFTER_BIND 全套特性）
否则验证层会把该 command buffer 标记为 INVALID（“已损坏”），随后你会看到连锁报错：
  vkCmdBindDescriptorSets / vkCmdPushConstants / vkCmdDispatch / vkCmdPipelineBarrier / vkEndCommandBuffer
  都会被提示 “command buffer not in recording” 或 “invalid state”
表面像“主循环坏了”，本质是“引用对象（descriptor set）被你弄失效了”。

【工程化推荐修法（我们今天确认过最标准的方式）】
  - 预分配固定的 descriptor sets（例如 ping-pong 需要 2~3 套）
  - 循环/训练 step 内只做 bind，不做 update/free/reset pool
  - 如果需要 ping-pong，把“不同输入/输出组合”做成不同 descriptor set，初始化阶段写死。

【不推荐但存在的替代方案】
  - 启用 UPDATE_AFTER_BIND（descriptor indexing）全套 feature + layout binding flags + pool flags
    复杂且容易引入更隐蔽的同步/一致性问题，不适合作为学习阶段默认路径。

-------------------------------------------------------------------------------
3) Vulkan-Hpp / vk::raii 的“RAII 坑”（今天也踩到了）
-------------------------------------------------------------------------------
vk::raii 能把 “谁创建谁销毁” 变成析构自动释放，但也带来一个非常常见的坑：

【坑：从临时 vk::raii::DescriptorSets 容器里取出 set】
  例如：
    auto ds = vk::raii::DescriptorSets(device, allocInfo)[0];
  如果这个 DescriptorSets 容器是临时对象，它会在语句结束就析构，
  析构时会自动 free 里面的 descriptor sets，导致 ds 变成悬空引用/已被释放，
  后续被 command buffer 绑定后就会触发 invalid/一串 VVL。

【经验法则】
  - descriptor sets / pool / pipeline layout 等必须是“长寿命对象”
  - 不要把它们放在 step 循环的局部临时变量里
  - 尤其避免“从临时容器 move/拷贝出 descriptor set”导致的隐式 free

-------------------------------------------------------------------------------
4) 关于“Compute 比 Graphics 简单吗？”与学习路径
-------------------------------------------------------------------------------
Compute pipeline 相对 graphics pipeline 通常状态更少（没有 render pass / framebuffer / vertex input 等），
更容易把注意力集中在 Vulkan 的“核心共性”：资源、绑定、同步、队列、命令录制与生命周期。
因此从 compute 入手学习 Vulkan 是合理路径：先吃透显式 API 的骨架与坑，再扩展到 graphics。

-------------------------------------------------------------------------------
5) 关于 Hpp 的代价与动态 dispatch 的性能
-------------------------------------------------------------------------------
- Vulkan-Hpp/vk::raii 的主要代价通常是：编译时间更长、模板实例更多。
- 运行时性能通常变化很小；动态加载/函数指针 dispatch 的额外开销相对 GPU kernel/dispatch 来说一般可忽略。
- 真正的性能瓶颈更多来自：内存路径、barrier 过多、workgroup 配置、访存模式、pipeline/descriptor 管理策略等。

================================================================================
*/


// =====================================================================================
// 0) 工具：读 spv（优先 cwd，其次 exe 目录）
// =====================================================================================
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

// =====================================================================================
// 1) Validation / Debug Utils
// =====================================================================================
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

// =====================================================================================
// 2) 显式内存：找 memoryTypeIndex
// =====================================================================================
static uint32_t findMemoryTypeIndex(vk::PhysicalDevice phys, uint32_t typeBits, vk::MemoryPropertyFlags props) {
    auto mp = phys.getMemoryProperties();
    for (uint32_t i = 0; i < mp.memoryTypeCount; ++i) {
        bool typeOk = (typeBits & (1u << i)) != 0;
        bool propOk = (mp.memoryTypes[i].propertyFlags & props) == props;
        if (typeOk && propOk) return i;
    }
    throw std::runtime_error("No suitable memory type found.");
}

// =====================================================================================
// 3) 最小 RAII Buffer：HOST_VISIBLE|HOST_COHERENT，便于教学与查错
// =====================================================================================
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

// =====================================================================================
// 4) CPU 参考：forward + MSE + backward（用于对比 GPU 正确性）
// =====================================================================================
static inline float relu_cpu(float x) { return x > 0.f ? x : 0.f; }

struct CpuMlpCache {
    std::vector<std::vector<float>> A; // A[0..L]
};

static void cpu_forward_mlp(
    const float* X0, uint32_t B,
    const std::vector<uint32_t>& dims,
    const std::vector<std::vector<float>>& Ws,
    const std::vector<std::vector<float>>& Bs,
    CpuMlpCache& cache)
{
    const uint32_t L = (uint32_t)Ws.size();
    cache.A.assign(L + 1, {});
    cache.A[0].assign(X0, X0 + (uint64_t)B * dims[0]);

    for (uint32_t l = 0; l < L; ++l) {
        uint32_t inD = dims[l], outD = dims[l + 1];
        cache.A[l + 1].assign((uint64_t)B * outD, 0.f);

        const float* Ain = cache.A[l].data();
        const float* W = Ws[l].data();
        const float* b = Bs[l].data();
        float* Aout = cache.A[l + 1].data();

        for (uint32_t bb = 0; bb < B; ++bb) {
            uint32_t aBase = bb * inD;
            uint32_t yBase = bb * outD;
            for (uint32_t o = 0; o < outD; ++o) {
                float acc = b[o];
                for (uint32_t i = 0; i < inD; ++i) acc += Ain[aBase + i] * W[i * outD + o];
                Aout[yBase + o] = (l == L - 1) ? acc : relu_cpu(acc);
            }
        }
    }
}

static float cpu_mse_loss_and_dAout(
    const float* Y, const float* T,
    uint32_t B, uint32_t dL,
    std::vector<float>& dY)
{
    uint64_t N = (uint64_t)B * dL;
    double sum = 0.0;
    dY.assign(N, 0.f);

    for (uint64_t i = 0; i < N; ++i) {
        float diff = Y[i] - T[i];
        sum += double(diff) * double(diff);
    }
    float loss = (float)(sum / double(N));
    float scale = 2.0f / float(N);
    for (uint64_t i = 0; i < N; ++i) dY[i] = scale * (Y[i] - T[i]);
    return loss;
}

static void cpu_backward_mlp_mse(
    uint32_t B,
    const std::vector<uint32_t>& dims,
    const std::vector<std::vector<float>>& Ws,
    const CpuMlpCache& cache,
    const std::vector<float>& dA_L, // dY from MSE
    std::vector<std::vector<float>>& dW,
    std::vector<std::vector<float>>& dB,
    std::vector<float>& dA0)
{
    const uint32_t L = (uint32_t)Ws.size();
    dW.assign(L, {});
    dB.assign(L, {});
    std::vector<std::vector<float>> dA(L + 1);
    std::vector<std::vector<float>> dZ(L);

    dA[L] = dA_L;

    for (int l = (int)L - 1; l >= 0; --l) {
        uint32_t inD = dims[l], outD = dims[l + 1];

        // dZ
        dZ[l].assign((uint64_t)B * outD, 0.f);
        for (uint32_t bb = 0; bb < B; ++bb) {
            uint64_t base = (uint64_t)bb * outD;
            for (uint32_t o = 0; o < outD; ++o) {
                float g = dA[l + 1][base + o];
                if (l != (int)L - 1) g *= (cache.A[l + 1][base + o] > 0.f) ? 1.f : 0.f;
                dZ[l][base + o] = g;
            }
        }

        // db
        dB[l].assign(outD, 0.f);
        for (uint32_t o = 0; o < outD; ++o) {
            double s = 0.0;
            for (uint32_t bb = 0; bb < B; ++bb) s += dZ[l][(uint64_t)bb * outD + o];
            dB[l][o] = (float)s;
        }

        // dW = A^T dZ
        dW[l].assign((uint64_t)inD * outD, 0.f);
        for (uint32_t i = 0; i < inD; ++i) {
            for (uint32_t o = 0; o < outD; ++o) {
                double s = 0.0;
                for (uint32_t bb = 0; bb < B; ++bb) {
                    float a = cache.A[l][(uint64_t)bb * inD + i];
                    float dz = dZ[l][(uint64_t)bb * outD + o];
                    s += double(a) * double(dz);
                }
                dW[l][(uint64_t)i * outD + o] = (float)s;
            }
        }

        // dA = dZ * W^T
        dA[l].assign((uint64_t)B * inD, 0.f);
        const float* W = Ws[l].data();
        for (uint32_t bb = 0; bb < B; ++bb) {
            uint64_t aBase = (uint64_t)bb * inD;
            uint64_t zBase = (uint64_t)bb * outD;
            for (uint32_t i = 0; i < inD; ++i) {
                float acc = 0.f;
                for (uint32_t o = 0; o < outD; ++o) acc += dZ[l][zBase + o] * W[i * outD + o];
                dA[l][aBase + i] = acc;
            }
        }
    }

    dA0 = std::move(dA[0]);
}

// =====================================================================================
// 5) CLI parse
// =====================================================================================
static uint32_t argU32(int argc, char** argv, const std::string& key, uint32_t def) {
    std::string p = "--" + key + "=";
    for (int i = 1; i < argc; ++i) {
        std::string s(argv[i]);
        if (s.rfind(p, 0) == 0) return (uint32_t)std::stoul(s.substr(p.size()));
    }
    return def;
}
static float argF32(int argc, char** argv, const std::string& key, float def) {
    std::string p = "--" + key + "=";
    for (int i = 1; i < argc; ++i) {
        std::string s(argv[i]);
        if (s.rfind(p, 0) == 0) return std::stof(s.substr(p.size()));
    }
    return def;
}

// =====================================================================================
// 6) Push constants structs（按 shaders 各自需要定义）
// =====================================================================================
struct PCForward { uint32_t Batch, InDim, OutDim, UseRelu; };
struct PCMSE     { uint32_t N; float scale; uint32_t _p0, _p1; };
struct PCReduce  { uint32_t N, _p1, _p2, _p3; };
struct PCGradIn  { uint32_t Batch, InDim, OutDim, UseReluMask; };
struct PCGradDB  { uint32_t Batch, OutDim, UseReluMask, _pad; };
struct PCGradDW  { uint32_t Batch, InDim, OutDim, UseReluMask; };
struct PCSGD     { uint32_t N; float lr; uint32_t _p2, _p3; };

int main(int argc, char** argv) {
    try {
        // ---------------------------------------------------------------------------------
        // Vulkan-Hpp dynamic dispatcher 初始化（不使用 vk::DynamicLoader，避免 headers 版本命名坑）
        // ---------------------------------------------------------------------------------
        VULKAN_HPP_DEFAULT_DISPATCHER.init(::vkGetInstanceProcAddr);

        // -------------------- 网络配置（支持 1~5 hidden） --------------------
        uint32_t Batch        = argU32(argc, argv, "batch", 1024);
        uint32_t DimIn        = argU32(argc, argv, "in", 128);
        uint32_t DimOut       = argU32(argc, argv, "out", 16);
        uint32_t HiddenLayers = argU32(argc, argv, "hidden", 3);
        uint32_t HiddenDim    = argU32(argc, argv, "h", 64);
        uint32_t Steps        = argU32(argc, argv, "steps", 1);
        float lr              = argF32(argc, argv, "lr", 1e-2f);

        if (HiddenLayers < 1 || HiddenLayers > 5) throw std::runtime_error("hidden must be 1..5");

        std::vector<uint32_t> dims;
        dims.push_back(DimIn);
        for (uint32_t i = 0; i < HiddenLayers; ++i) dims.push_back(HiddenDim);
        dims.push_back(DimOut);
        const uint32_t L = HiddenLayers + 1;

        std::cout << "Config: B=" << Batch
                  << " Din=" << DimIn
                  << " hidden=" << HiddenLayers
                  << " H=" << HiddenDim
                  << " Dout=" << DimOut
                  << " L=" << L
                  << " steps=" << Steps
                  << " lr=" << lr << "\n";

        // -------------------- validation 开关 --------------------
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

        // -------------------- instance + debug messenger --------------------
        vk::ApplicationInfo appInfo("vk_mlp_train_demo", 1, "NoEngine", 1, VK_API_VERSION_1_1);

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

        // -------------------- pick physical device + compute queue family --------------------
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
        std::cout << "supportsTimestamps: " << (supportsTimestamps ? "YES" : "NO")
                  << " timestampPeriod=" << props.limits.timestampPeriod << " ns/tick\n";

        // -------------------- device + queue --------------------
        float prio = 1.0f;
        vk::DeviceQueueCreateInfo dqci({}, computeQF, 1, &prio);
        vk::DeviceCreateInfo dci({}, 1, &dqci);

        vk::raii::Device device(physR, dci);
        VULKAN_HPP_DEFAULT_DISPATCHER.init(*device);
        vk::Queue queue = device.getQueue(computeQF, 0);

        // -------------------- command pool + cmd buffer --------------------
        vk::raii::CommandPool cmdPool(device, vk::CommandPoolCreateInfo(
            vk::CommandPoolCreateFlagBits::eResetCommandBuffer, computeQF));
        vk::raii::CommandBuffers cmdBuffers(device, vk::CommandBufferAllocateInfo(
            *cmdPool, vk::CommandBufferLevel::ePrimary, 1));
        vk::CommandBuffer cmd = *cmdBuffers.front();

        // -------------------- memory policy（教学/查错：全 HOST_VISIBLE） --------------------
        vk::MemoryPropertyFlags hostMem =
            vk::MemoryPropertyFlagBits::eHostVisible | vk::MemoryPropertyFlagBits::eHostCoherent;

        auto bytes = [](uint64_t n) { return vk::DeviceSize(n * sizeof(float)); };
        auto ceilDiv = [](uint32_t a, uint32_t b) { return (a + b - 1) / b; };

        // =====================================================================================
        // 资源规划：
        //   Activations: A[0..L]  (A[0]=input, A[L]=output)
        //   Weights/Bias: W[0..L-1], B[0..L-1]
        //   Gradients:
        //     dA[0..L]（dA[L] = dY from MSE）
        //     dW[0..L-1], dB[0..L-1]
        //   Targets: T (same shape as A[L])
        //   Loss terms: lossTerm (N elems), and reduce buffers (multi-pass)
        // =====================================================================================
        std::vector<MappedBuffer> A;  A.reserve(L + 1);
        std::vector<MappedBuffer> dA; dA.reserve(L + 1);
        std::vector<MappedBuffer> W;  W.reserve(L);
        std::vector<MappedBuffer> b;  b.reserve(L);
        std::vector<MappedBuffer> dW; dW.reserve(L);
        std::vector<MappedBuffer> db; db.reserve(L);

        // A[0]
        A.emplace_back(device, phys, bytes((uint64_t)Batch * dims[0]), vk::BufferUsageFlagBits::eStorageBuffer, hostMem);
        dA.emplace_back(device, phys, bytes((uint64_t)Batch * dims[0]), vk::BufferUsageFlagBits::eStorageBuffer, hostMem);

        // A[1..L]
        for (uint32_t l = 0; l < L; ++l) {
            A.emplace_back(device, phys, bytes((uint64_t)Batch * dims[l + 1]), vk::BufferUsageFlagBits::eStorageBuffer, hostMem);
            dA.emplace_back(device, phys, bytes((uint64_t)Batch * dims[l + 1]), vk::BufferUsageFlagBits::eStorageBuffer, hostMem);
        }

        // W/b and grads
        for (uint32_t l = 0; l < L; ++l) {
            uint64_t wElems = (uint64_t)dims[l] * dims[l + 1];
            uint64_t bElems = (uint64_t)dims[l + 1];
            W.emplace_back(device, phys, bytes(wElems), vk::BufferUsageFlagBits::eStorageBuffer, hostMem);
            b.emplace_back(device, phys, bytes(bElems), vk::BufferUsageFlagBits::eStorageBuffer, hostMem);
            dW.emplace_back(device, phys, bytes(wElems), vk::BufferUsageFlagBits::eStorageBuffer, hostMem);
            db.emplace_back(device, phys, bytes(bElems), vk::BufferUsageFlagBits::eStorageBuffer, hostMem);
        }

        // Target T (B * DimOut)
        MappedBuffer Tbuf(device, phys, bytes((uint64_t)Batch * DimOut), vk::BufferUsageFlagBits::eStorageBuffer, hostMem);

        // loss term buffer (N = B * DimOut)
        uint32_t Nloss = Batch * DimOut;
        MappedBuffer lossTerm(device, phys, bytes((uint64_t)Nloss), vk::BufferUsageFlagBits::eStorageBuffer, hostMem);

        // reduction ping-pong buffers（最大不会超过 Nloss，逐轮变小）
        // 注意：reduce 输出长度约等于 ceil(N / (2*256))
        // 我们准备两块足够大（Nloss）当 ping-pong，简单粗暴但最稳。
        MappedBuffer reduceA(device, phys, bytes((uint64_t)Nloss), vk::BufferUsageFlagBits::eStorageBuffer, hostMem);
        MappedBuffer reduceB(device, phys, bytes((uint64_t)Nloss), vk::BufferUsageFlagBits::eStorageBuffer, hostMem);

        // =====================================================================================
        // 初始化随机数据（输入/参数/目标），并清零 grad
        // =====================================================================================
        std::mt19937 rng(114514);
        std::uniform_real_distribution<float> dist(-1.0f, 1.0f);

        // input A[0]
        {
            float* p = (float*)A[0].mapped;
            for (uint64_t i = 0; i < (uint64_t)Batch * dims[0]; ++i) p[i] = dist(rng);
        }
        // target
        {
            float* p = (float*)Tbuf.mapped;
            for (uint64_t i = 0; i < (uint64_t)Batch * DimOut; ++i) p[i] = dist(rng);
        }
        // params
        for (uint32_t l = 0; l < L; ++l) {
            float* pw = (float*)W[l].mapped;
            float* pb = (float*)b[l].mapped;
            uint64_t wElems = (uint64_t)dims[l] * dims[l + 1];
            uint64_t bElems = (uint64_t)dims[l + 1];
            for (uint64_t i = 0; i < wElems; ++i) pw[i] = dist(rng) * 0.05f;
            for (uint64_t i = 0; i < bElems; ++i) pb[i] = dist(rng) * 0.01f;
        }
        // clear grads & activations
        for (uint32_t l = 1; l <= L; ++l) std::memset(A[l].mapped, 0, (size_t)A[l].size);
        for (uint32_t l = 0; l <= L; ++l) std::memset(dA[l].mapped, 0, (size_t)dA[l].size);
        for (uint32_t l = 0; l < L; ++l) {
            std::memset(dW[l].mapped, 0, (size_t)dW[l].size);
            std::memset(db[l].mapped, 0, (size_t)db[l].size);
        }
        std::memset(lossTerm.mapped, 0, (size_t)lossTerm.size);
        std::memset(reduceA.mapped, 0, (size_t)reduceA.size);
        std::memset(reduceB.mapped, 0, (size_t)reduceB.size);

        // =====================================================================================
        // DescriptorSetLayout 的意义（非常重要）：
        // - layout = “shaders 的参数签名”
        // - descriptor set = “一次 dispatch 使用的具体参数实例”
        //
        // 我们会为不同 shaders 准备不同 layout（因为 binding 个数不一样）。
        // =====================================================================================
        auto makeDSL = [&](std::vector<vk::DescriptorSetLayoutBinding> bs) {
            return vk::raii::DescriptorSetLayout(device, vk::DescriptorSetLayoutCreateInfo({}, (uint32_t)bs.size(), bs.data()));
        };

        // forward: X,W,B,Y (4)
        auto dslForward = makeDSL({
            {0, vk::DescriptorType::eStorageBuffer, 1, vk::ShaderStageFlagBits::eCompute},
            {1, vk::DescriptorType::eStorageBuffer, 1, vk::ShaderStageFlagBits::eCompute},
            {2, vk::DescriptorType::eStorageBuffer, 1, vk::ShaderStageFlagBits::eCompute},
            {3, vk::DescriptorType::eStorageBuffer, 1, vk::ShaderStageFlagBits::eCompute},
        });

        // mse_prepare: Y,T,dY,lossTerm (4)
        auto dslMSE = makeDSL({
            {0, vk::DescriptorType::eStorageBuffer, 1, vk::ShaderStageFlagBits::eCompute},
            {1, vk::DescriptorType::eStorageBuffer, 1, vk::ShaderStageFlagBits::eCompute},
            {2, vk::DescriptorType::eStorageBuffer, 1, vk::ShaderStageFlagBits::eCompute},
            {3, vk::DescriptorType::eStorageBuffer, 1, vk::ShaderStageFlagBits::eCompute},
        });

        // reduce_sum: In,Out (2)
        auto dslReduce = makeDSL({
            {0, vk::DescriptorType::eStorageBuffer, 1, vk::ShaderStageFlagBits::eCompute},
            {1, vk::DescriptorType::eStorageBuffer, 1, vk::ShaderStageFlagBits::eCompute},
        });

        // grad_db: dOut,AOut,db (3)
        auto dslGradDB = makeDSL({
            {0, vk::DescriptorType::eStorageBuffer, 1, vk::ShaderStageFlagBits::eCompute},
            {1, vk::DescriptorType::eStorageBuffer, 1, vk::ShaderStageFlagBits::eCompute},
            {2, vk::DescriptorType::eStorageBuffer, 1, vk::ShaderStageFlagBits::eCompute},
        });

        // grad_dw: AIn,dOut,AOut,dW (4)
        auto dslGradDW = makeDSL({
            {0, vk::DescriptorType::eStorageBuffer, 1, vk::ShaderStageFlagBits::eCompute},
            {1, vk::DescriptorType::eStorageBuffer, 1, vk::ShaderStageFlagBits::eCompute},
            {2, vk::DescriptorType::eStorageBuffer, 1, vk::ShaderStageFlagBits::eCompute},
            {3, vk::DescriptorType::eStorageBuffer, 1, vk::ShaderStageFlagBits::eCompute},
        });

        // grad_input: dOut,W,AOut,dIn (4)
        auto dslGradIn = makeDSL({
            {0, vk::DescriptorType::eStorageBuffer, 1, vk::ShaderStageFlagBits::eCompute},
            {1, vk::DescriptorType::eStorageBuffer, 1, vk::ShaderStageFlagBits::eCompute},
            {2, vk::DescriptorType::eStorageBuffer, 1, vk::ShaderStageFlagBits::eCompute},
            {3, vk::DescriptorType::eStorageBuffer, 1, vk::ShaderStageFlagBits::eCompute},
        });

        // sgd_update_w: W,dW (2)
        auto dslSGDW = makeDSL({
            {0, vk::DescriptorType::eStorageBuffer, 1, vk::ShaderStageFlagBits::eCompute},
            {1, vk::DescriptorType::eStorageBuffer, 1, vk::ShaderStageFlagBits::eCompute},
        });

        // sgd_update_b: b,db (2)
        auto dslSGDB = makeDSL({
            {0, vk::DescriptorType::eStorageBuffer, 1, vk::ShaderStageFlagBits::eCompute},
            {1, vk::DescriptorType::eStorageBuffer, 1, vk::ShaderStageFlagBits::eCompute},
        });

        // =====================================================================================
        // DescriptorPool（你之前踩过的关键点）：
        // - vk::raii::DescriptorSet 在析构时通常会调用 vkFreeDescriptorSets
        // - 只有 pool 创建时带 eFreeDescriptorSet，才允许 free 单个 set
        // - 否则只能整体 destroy pool
        //
        // 所以：我们统一加 eFreeDescriptorSet，最省心。
        // =====================================================================================
        uint32_t maxSets = L + 1 + 16 + 3 * L + 2 * L;
        uint32_t maxDesc = 4 * maxSets;

        vk::DescriptorPoolSize ps(vk::DescriptorType::eStorageBuffer, maxDesc);
        vk::raii::DescriptorPool descPool(device,
            vk::DescriptorPoolCreateInfo(vk::DescriptorPoolCreateFlagBits::eFreeDescriptorSet, maxSets, 1, &ps));

        // =====================================================================================
        // PipelineLayout + Pipeline（每个 shaders 一个 pipeline）
        // =====================================================================================
        auto makePipeline = [&](const char* spvName, vk::raii::DescriptorSetLayout const& dsl, uint32_t pushSize) {
            vk::PushConstantRange pcr(vk::ShaderStageFlagBits::eCompute, 0, pushSize);
            vk::raii::PipelineLayout pl(device, vk::PipelineLayoutCreateInfo({}, 1, &(*dsl), pushSize ? 1u : 0u, pushSize ? &pcr : nullptr));
            auto spv = readSpvWithFallback(argc, argv, spvName);
            vk::raii::ShaderModule sm(device, vk::ShaderModuleCreateInfo({}, spv.size(), (const uint32_t*)spv.data()));
            vk::PipelineShaderStageCreateInfo stage({}, vk::ShaderStageFlagBits::eCompute, *sm, "main");
            vk::ComputePipelineCreateInfo cpci({}, stage, *pl);
            vk::raii::Pipeline pipe = device.createComputePipeline(nullptr, cpci);
            struct Pack { vk::raii::PipelineLayout pl; vk::raii::ShaderModule sm; vk::raii::Pipeline pipe; };
            return Pack{ std::move(pl), std::move(sm), std::move(pipe) };
        };

        auto P_forward = makePipeline("mlp_forward.comp.spv", dslForward, sizeof(PCForward));
        auto P_mse     = makePipeline("mse_prepare.comp.spv", dslMSE, sizeof(PCMSE));
        auto P_reduce  = makePipeline("reduce_sum.comp.spv", dslReduce, sizeof(PCReduce));
        auto P_gdin    = makePipeline("mlp_grad_input.comp.spv", dslGradIn, sizeof(PCGradIn));
        auto P_gdb     = makePipeline("mlp_grad_db.comp.spv", dslGradDB, sizeof(PCGradDB));
        auto P_gdw     = makePipeline("mlp_grad_dw.comp.spv", dslGradDW, sizeof(PCGradDW));
        auto P_sgdw    = makePipeline("sgd_update_w.comp.spv", dslSGDW, sizeof(PCSGD));
        auto P_sgdb    = makePipeline("sgd_update_b.comp.spv", dslSGDB, sizeof(PCSGD));

        // =====================================================================================
        // 预创建 descriptor sets（教学上更清晰，也避免 cmd 中途 update descriptor）
        // =====================================================================================
        auto allocSet = [&](vk::raii::DescriptorSetLayout const& dsl) {
            vk::raii::DescriptorSets sets(device, vk::DescriptorSetAllocateInfo(*descPool, 1, &(*dsl)));
            return std::move(sets.front());
        };
        auto writeBuf = [&](vk::DescriptorSet set, uint32_t binding, vk::Buffer buf, vk::DeviceSize sz) {
            vk::DescriptorBufferInfo bi(buf, 0, sz);
            vk::WriteDescriptorSet w(set, binding, 0, 1, vk::DescriptorType::eStorageBuffer, nullptr, &bi);
            device.updateDescriptorSets(w, {});
        };

        // forward sets per layer
        std::vector<vk::raii::DescriptorSet> setForward; setForward.reserve(L);
        for (uint32_t l = 0; l < L; ++l) {
            auto s = allocSet(dslForward);
            writeBuf(*s, 0, *A[l].buffer,   A[l].size);
            writeBuf(*s, 1, *W[l].buffer,   W[l].size);
            writeBuf(*s, 2, *b[l].buffer,   b[l].size);
            writeBuf(*s, 3, *A[l+1].buffer, A[l+1].size);
            setForward.emplace_back(std::move(s));
        }

        // mse set: Y=A[L], T, dY=dA[L], lossTerm
        auto setMSE = allocSet(dslMSE);
        writeBuf(*setMSE, 0, *A[L].buffer,  A[L].size);
        writeBuf(*setMSE, 1, *Tbuf.buffer,  Tbuf.size);
        writeBuf(*setMSE, 2, *dA[L].buffer, dA[L].size);
        writeBuf(*setMSE, 3, *lossTerm.buffer, lossTerm.size);

        // =====================================================================================
        // Reduce descriptor sets（方案 A）：预创建 3 个 reduce set，整个程序复用
        //
        // reduce_sum.comp 只有两个 binding：In / Out。
        // reduce 的 in/out 组合只有三种：
        //   1) lossTerm -> reduceA
        //   2) reduceA  -> reduceB
        //   3) reduceB  -> reduceA
        //
        // 这样 runOneStep 里只需要 bind，不需要 alloc/free，不会再触发
        // “VkDescriptorSet was destroy or updated without UPDATE_AFTER_BIND”。
        // =====================================================================================
        auto setReduceLossToA = allocSet(dslReduce);
        writeBuf(*setReduceLossToA, 0, *lossTerm.buffer, lossTerm.size);
        writeBuf(*setReduceLossToA, 1, *reduceA.buffer, reduceA.size);

        auto setReduceAToB = allocSet(dslReduce);
        writeBuf(*setReduceAToB, 0, *reduceA.buffer, reduceA.size);
        writeBuf(*setReduceAToB, 1, *reduceB.buffer, reduceB.size);

        auto setReduceBToA = allocSet(dslReduce);
        writeBuf(*setReduceBToA, 0, *reduceB.buffer, reduceB.size);
        writeBuf(*setReduceBToA, 1, *reduceA.buffer, reduceA.size);

        // backward sets per layer:
        std::vector<vk::raii::DescriptorSet> setGDB, setGDW, setGDIN;
        setGDB.reserve(L); setGDW.reserve(L); setGDIN.reserve(L);

        for (uint32_t l = 0; l < L; ++l) {
            // grad_db uses dOut=dA[l+1], AOut=A[l+1], db= db[l]
            auto sdb = allocSet(dslGradDB);
            writeBuf(*sdb, 0, *dA[l+1].buffer, dA[l+1].size);
            writeBuf(*sdb, 1, *A[l+1].buffer,  A[l+1].size);
            writeBuf(*sdb, 2, *db[l].buffer,   db[l].size);
            setGDB.emplace_back(std::move(sdb));

            // grad_dw uses AIn=A[l], dOut=dA[l+1], AOut=A[l+1], dW=dW[l]
            auto sdw = allocSet(dslGradDW);
            writeBuf(*sdw, 0, *A[l].buffer,    A[l].size);
            writeBuf(*sdw, 1, *dA[l+1].buffer, dA[l+1].size);
            writeBuf(*sdw, 2, *A[l+1].buffer,  A[l+1].size);
            writeBuf(*sdw, 3, *dW[l].buffer,   dW[l].size);
            setGDW.emplace_back(std::move(sdw));

            // grad_input uses dOut=dA[l+1], W, AOut=A[l+1], dIn=dA[l]
            auto sdin = allocSet(dslGradIn);
            writeBuf(*sdin, 0, *dA[l+1].buffer, dA[l+1].size);
            writeBuf(*sdin, 1, *W[l].buffer,    W[l].size);
            writeBuf(*sdin, 2, *A[l+1].buffer,  A[l+1].size);
            writeBuf(*sdin, 3, *dA[l].buffer,   dA[l].size);
            setGDIN.emplace_back(std::move(sdin));
        }

        // SGD sets per layer
        std::vector<vk::raii::DescriptorSet> setSGDW, setSGDB;
        setSGDW.reserve(L); setSGDB.reserve(L);
        for (uint32_t l = 0; l < L; ++l) {
            auto sw = allocSet(dslSGDW);
            writeBuf(*sw, 0, *W[l].buffer,  W[l].size);
            writeBuf(*sw, 1, *dW[l].buffer, dW[l].size);
            setSGDW.emplace_back(std::move(sw));

            auto sb = allocSet(dslSGDB);
            writeBuf(*sb, 0, *b[l].buffer,  b[l].size);
            writeBuf(*sb, 1, *db[l].buffer, db[l].size);
            setSGDB.emplace_back(std::move(sb));
        }

        // Timestamp query（可选）
        vk::raii::QueryPool queryPool{nullptr};
        if (supportsTimestamps) queryPool = vk::raii::QueryPool(device, vk::QueryPoolCreateInfo({}, vk::QueryType::eTimestamp, 2, {}));

        // =====================================================================================
        // 训练 loop：每 step 录制一次命令并执行（为了读起来清楚，先不做 persistent cmd）
        // =====================================================================================
        auto runOneStep = [&](uint32_t stepIndex) -> float {
            // 清零中间输出/梯度（简化：每 step 都从零开始）
            for (uint32_t l = 1; l <= L; ++l) std::memset(A[l].mapped, 0, (size_t)A[l].size);
            for (uint32_t l = 0; l <= L; ++l) std::memset(dA[l].mapped, 0, (size_t)dA[l].size);
            for (uint32_t l = 0; l < L; ++l) {
                std::memset(dW[l].mapped, 0, (size_t)dW[l].size);
                std::memset(db[l].mapped, 0, (size_t)db[l].size);
            }
            std::memset(lossTerm.mapped, 0, (size_t)lossTerm.size);
            std::memset(reduceA.mapped, 0, (size_t)reduceA.size);
            std::memset(reduceB.mapped, 0, (size_t)reduceB.size);

            cmd.reset({});
            cmd.begin(vk::CommandBufferBeginInfo{});

            if (supportsTimestamps) {
                cmd.resetQueryPool(*queryPool, 0, 2);
                cmd.writeTimestamp(vk::PipelineStageFlagBits::eComputeShader, *queryPool, 0);
            }

            // ---------------- forward ----------------
            cmd.bindPipeline(vk::PipelineBindPoint::eCompute, *P_forward.pipe);

            for (uint32_t l = 0; l < L; ++l) {
                uint32_t inD = dims[l], outD = dims[l+1];
                uint32_t useRelu = (l == L - 1) ? 0u : 1u;

                cmd.bindDescriptorSets(vk::PipelineBindPoint::eCompute, *P_forward.pl, 0, {*setForward[l]}, {});
                PCForward pc{Batch, inD, outD, useRelu};
                cmd.pushConstants(*P_forward.pl, vk::ShaderStageFlagBits::eCompute, 0, sizeof(pc), &pc);

                // local_size_x=32; x covers outD, y covers Batch
                cmd.dispatch(ceilDiv(outD, 32), Batch, 1);

                // 层间依赖：A[l+1] 被写，下一层要读
                if (l + 1 < L) {
                    vk::BufferMemoryBarrier bmb(
                        vk::AccessFlagBits::eShaderWrite, vk::AccessFlagBits::eShaderRead,
                        VK_QUEUE_FAMILY_IGNORED, VK_QUEUE_FAMILY_IGNORED,
                        *A[l+1].buffer, 0, A[l+1].size
                    );
                    cmd.pipelineBarrier(vk::PipelineStageFlagBits::eComputeShader,
                                        vk::PipelineStageFlagBits::eComputeShader,
                                        {}, nullptr, bmb, nullptr);
                }
            }

            // ---------------- MSE: produce dY (into dA[L]) and lossTerm ----------------
            cmd.bindPipeline(vk::PipelineBindPoint::eCompute, *P_mse.pipe);
            cmd.bindDescriptorSets(vk::PipelineBindPoint::eCompute, *P_mse.pl, 0, {*setMSE}, {});
            {
                float scale = 2.0f / float((uint64_t)Batch * DimOut);
                PCMSE pc{Nloss, scale, 0, 0};
                cmd.pushConstants(*P_mse.pl, vk::ShaderStageFlagBits::eCompute, 0, sizeof(pc), &pc);
                cmd.dispatch(ceilDiv(Nloss, 256), 1, 1);
            }

            // barrier: lossTerm written -> reduce reads; dA[L] written -> backward reads
            {
                vk::BufferMemoryBarrier bm1(
                    vk::AccessFlagBits::eShaderWrite, vk::AccessFlagBits::eShaderRead,
                    VK_QUEUE_FAMILY_IGNORED, VK_QUEUE_FAMILY_IGNORED,
                    *lossTerm.buffer, 0, lossTerm.size
                );
                vk::BufferMemoryBarrier bm2(
                    vk::AccessFlagBits::eShaderWrite, vk::AccessFlagBits::eShaderRead,
                    VK_QUEUE_FAMILY_IGNORED, VK_QUEUE_FAMILY_IGNORED,
                    *dA[L].buffer, 0, dA[L].size
                );
                std::array<vk::BufferMemoryBarrier, 2> arr{bm1, bm2};
                cmd.pipelineBarrier(vk::PipelineStageFlagBits::eComputeShader,
                                    vk::PipelineStageFlagBits::eComputeShader,
                                    {}, nullptr, arr, nullptr);
            }

            // ---------------- Reduce lossTerm to one scalar (sum) ----------------
            // 方案 A：只 bind 预创建的 3 个 reduce set，不在 runOneStep 里 alloc/free/update descriptor
            //
            // pass0: lossTerm -> reduceA
            // pass1+: reduceA <-> reduceB ping-pong，直到 curN==1
            //
            // 注意：最终 scalar 落在哪个 buffer 取决于 ping-pong 轮数，我们用 scalarBuf/scalarInA 记录。
            cmd.bindPipeline(vk::PipelineBindPoint::eCompute, *P_reduce.pipe);

            uint32_t curN = Nloss;

            // inIsA 表示“下一轮输入”是否来自 reduceA
            bool inIsA = true;

            // 记录最终标量所在
            vk::Buffer scalarBuf = *reduceA.buffer;
            bool scalarInA = true;

            // ---- pass0：lossTerm -> reduceA ----
            {
                cmd.bindDescriptorSets(vk::PipelineBindPoint::eCompute, *P_reduce.pl, 0, {*setReduceLossToA}, {});
                PCReduce pc{curN, 0, 0, 0};
                cmd.pushConstants(*P_reduce.pl, vk::ShaderStageFlagBits::eCompute, 0, sizeof(pc), &pc);

                uint32_t groups = ceilDiv(curN, 256u * 2u);
                cmd.dispatch(groups, 1, 1);

                // barrier：reduceA 写完，后续轮要读
                vk::BufferMemoryBarrier bmb(
                    vk::AccessFlagBits::eShaderWrite, vk::AccessFlagBits::eShaderRead,
                    VK_QUEUE_FAMILY_IGNORED, VK_QUEUE_FAMILY_IGNORED,
                    *reduceA.buffer, 0, reduceA.size
                );
                cmd.pipelineBarrier(vk::PipelineStageFlagBits::eComputeShader,
                                    vk::PipelineStageFlagBits::eComputeShader,
                                    {}, nullptr, bmb, nullptr);

                curN = groups;
                inIsA = true;

                scalarBuf = *reduceA.buffer;
                scalarInA = true;
            }

            // ---- pass1+：A<->B ping-pong 直到 curN==1 ----
            while (curN > 1) {
                uint32_t groups = ceilDiv(curN, 256u * 2u);

                if (inIsA) {
                    // In=reduceA, Out=reduceB
                    cmd.bindDescriptorSets(vk::PipelineBindPoint::eCompute, *P_reduce.pl, 0, {*setReduceAToB}, {});
                    PCReduce pc{curN, 0, 0, 0};
                    cmd.pushConstants(*P_reduce.pl, vk::ShaderStageFlagBits::eCompute, 0, sizeof(pc), &pc);
                    cmd.dispatch(groups, 1, 1);

                    // barrier：reduceB 写完，下一轮读
                    vk::BufferMemoryBarrier bmb(
                        vk::AccessFlagBits::eShaderWrite, vk::AccessFlagBits::eShaderRead,
                        VK_QUEUE_FAMILY_IGNORED, VK_QUEUE_FAMILY_IGNORED,
                        *reduceB.buffer, 0, reduceB.size
                    );
                    cmd.pipelineBarrier(vk::PipelineStageFlagBits::eComputeShader,
                                        vk::PipelineStageFlagBits::eComputeShader,
                                        {}, nullptr, bmb, nullptr);

                    scalarBuf = *reduceB.buffer;
                    scalarInA = false;
                    inIsA = false; // 下一轮输入来自 B
                } else {
                    // In=reduceB, Out=reduceA
                    cmd.bindDescriptorSets(vk::PipelineBindPoint::eCompute, *P_reduce.pl, 0, {*setReduceBToA}, {});
                    PCReduce pc{curN, 0, 0, 0};
                    cmd.pushConstants(*P_reduce.pl, vk::ShaderStageFlagBits::eCompute, 0, sizeof(pc), &pc);
                    cmd.dispatch(groups, 1, 1);

                    // barrier：reduceA 写完，下一轮读
                    vk::BufferMemoryBarrier bmb(
                        vk::AccessFlagBits::eShaderWrite, vk::AccessFlagBits::eShaderRead,
                        VK_QUEUE_FAMILY_IGNORED, VK_QUEUE_FAMILY_IGNORED,
                        *reduceA.buffer, 0, reduceA.size
                    );
                    cmd.pipelineBarrier(vk::PipelineStageFlagBits::eComputeShader,
                                        vk::PipelineStageFlagBits::eComputeShader,
                                        {}, nullptr, bmb, nullptr);

                    scalarBuf = *reduceA.buffer;
                    scalarInA = true;
                    inIsA = true; // 下一轮输入来自 A
                }

                curN = groups;
            }

            // ---------------- backward (layer L-1 down to 0) ----------------
            for (int l = (int)L - 1; l >= 0; --l) {
                uint32_t inD = dims[l], outD = dims[l+1];
                uint32_t useMask = (l == (int)L - 1) ? 0u : 1u;

                // db
                cmd.bindPipeline(vk::PipelineBindPoint::eCompute, *P_gdb.pipe);
                cmd.bindDescriptorSets(vk::PipelineBindPoint::eCompute, *P_gdb.pl, 0, {*setGDB[l]}, {});
                {
                    PCGradDB pc{Batch, outD, useMask, 0};
                    cmd.pushConstants(*P_gdb.pl, vk::ShaderStageFlagBits::eCompute, 0, sizeof(pc), &pc);
                    cmd.dispatch(outD, 1, 1); // one group per out neuron
                }
                // dW
                cmd.bindPipeline(vk::PipelineBindPoint::eCompute, *P_gdw.pipe);
                cmd.bindDescriptorSets(vk::PipelineBindPoint::eCompute, *P_gdw.pl, 0, {*setGDW[l]}, {});
                {
                    PCGradDW pc{Batch, inD, outD, useMask};
                    cmd.pushConstants(*P_gdw.pl, vk::ShaderStageFlagBits::eCompute, 0, sizeof(pc), &pc);
                    cmd.dispatch(outD, inD, 1); // group (o,i)
                }
                // dA_in
                cmd.bindPipeline(vk::PipelineBindPoint::eCompute, *P_gdin.pipe);
                cmd.bindDescriptorSets(vk::PipelineBindPoint::eCompute, *P_gdin.pl, 0, {*setGDIN[l]}, {});
                {
                    PCGradIn pc{Batch, inD, outD, useMask};
                    cmd.pushConstants(*P_gdin.pl, vk::ShaderStageFlagBits::eCompute, 0, sizeof(pc), &pc);
                    // local_size = 16x16 => dispatch in tiles
                    cmd.dispatch(ceilDiv(inD, 16), ceilDiv(Batch, 16), 1);
                }

                // barrier: dA[l] written -> next layer reads (as dOut)
                if (l > 0) {
                    vk::BufferMemoryBarrier bmb(
                        vk::AccessFlagBits::eShaderWrite, vk::AccessFlagBits::eShaderRead,
                        VK_QUEUE_FAMILY_IGNORED, VK_QUEUE_FAMILY_IGNORED,
                        *dA[l].buffer, 0, dA[l].size
                    );
                    cmd.pipelineBarrier(vk::PipelineStageFlagBits::eComputeShader,
                                        vk::PipelineStageFlagBits::eComputeShader,
                                        {}, nullptr, bmb, nullptr);
                }
            }

            // ---------------- SGD update ----------------
            for (uint32_t l = 0; l < L; ++l) {
                // update W
                cmd.bindPipeline(vk::PipelineBindPoint::eCompute, *P_sgdw.pipe);
                cmd.bindDescriptorSets(vk::PipelineBindPoint::eCompute, *P_sgdw.pl, 0, {*setSGDW[l]}, {});
                {
                    uint32_t Nw = (uint32_t)((uint64_t)dims[l] * dims[l+1]);
                    PCSGD pc{Nw, lr, 0, 0};
                    cmd.pushConstants(*P_sgdw.pl, vk::ShaderStageFlagBits::eCompute, 0, sizeof(pc), &pc);
                    cmd.dispatch(ceilDiv(Nw, 256), 1, 1);
                }

                // update b
                cmd.bindPipeline(vk::PipelineBindPoint::eCompute, *P_sgdb.pipe);
                cmd.bindDescriptorSets(vk::PipelineBindPoint::eCompute, *P_sgdb.pl, 0, {*setSGDB[l]}, {});
                {
                    uint32_t Nb = dims[l+1];
                    PCSGD pc{Nb, lr, 0, 0};
                    cmd.pushConstants(*P_sgdb.pl, vk::ShaderStageFlagBits::eCompute, 0, sizeof(pc), &pc);
                    cmd.dispatch(ceilDiv(Nb, 256), 1, 1);
                }
            }

            // host-read barriers（我们要读 loss scalar + 做 CPU 对比用）
            std::array<vk::BufferMemoryBarrier, 3> hostBarriers = {
                // loss scalar: scalarBuf 的第一个 float
                vk::BufferMemoryBarrier(vk::AccessFlagBits::eShaderWrite, vk::AccessFlagBits::eHostRead,
                                        VK_QUEUE_FAMILY_IGNORED, VK_QUEUE_FAMILY_IGNORED,
                                        scalarBuf, 0, sizeof(float)),
                vk::BufferMemoryBarrier(vk::AccessFlagBits::eShaderWrite, vk::AccessFlagBits::eHostRead,
                                        VK_QUEUE_FAMILY_IGNORED, VK_QUEUE_FAMILY_IGNORED,
                                        *A[L].buffer, 0, A[L].size),
                vk::BufferMemoryBarrier(vk::AccessFlagBits::eShaderWrite, vk::AccessFlagBits::eHostRead,
                                        VK_QUEUE_FAMILY_IGNORED, VK_QUEUE_FAMILY_IGNORED,
                                        *dA[0].buffer, 0, dA[0].size)
            };
            cmd.pipelineBarrier(vk::PipelineStageFlagBits::eComputeShader,
                                vk::PipelineStageFlagBits::eHost,
                                {}, nullptr, hostBarriers, nullptr);

            if (supportsTimestamps) cmd.writeTimestamp(vk::PipelineStageFlagBits::eComputeShader, *queryPool, 1);

            cmd.end();

            // submit + fence（wall time）
            vk::raii::Fence fence(device, vk::FenceCreateInfo{});
            vk::SubmitInfo si({}, {}, {}, 1, &cmd);

            auto t0 = std::chrono::high_resolution_clock::now();
            queue.submit(si, *fence);
            vk::Result wr = device.waitForFences(*fence, VK_TRUE, UINT64_MAX);
            if (wr != vk::Result::eSuccess) throw std::runtime_error("waitForFences failed");
            auto t1 = std::chrono::high_resolution_clock::now();
            double wallMs = std::chrono::duration<double, std::milli>(t1 - t0).count();

            // 读回 loss scalar（sum），然后 mean = sum/Nloss
            float lossSum = 0.f;
            {
                float* pLoss = (float*)(scalarInA ? reduceA.mapped : reduceB.mapped);
                lossSum = pLoss[0];
            }
            float lossMean = lossSum / float((uint64_t)Batch * DimOut);

            // timestamp（可选）
            if (supportsTimestamps) {
                std::array<uint64_t, 2> ts{};
                vk::Device raw = *device;
                vk::Result r = raw.getQueryPoolResults(
                    *queryPool, 0, 2, sizeof(ts), ts.data(), sizeof(uint64_t),
                    vk::QueryResultFlagBits::e64 | vk::QueryResultFlagBits::eWait
                );
                if (r == vk::Result::eSuccess) {
                    double elapsedNs = double(ts[1] - ts[0]) * double(props.limits.timestampPeriod);
                    std::cout << "[step " << stepIndex << "] GPU timestamps: " << (elapsedNs / 1e6) << " ms";
                }
            }
            std::cout << "  wall=" << wallMs << " ms  loss=" << lossMean << "\n";

            return lossMean;
        };

        // =====================================================================================
        // CPU 对比（一次）：先用当前参数做 CPU forward/backward（不更新）
        // =====================================================================================
        auto cpuCheckOnce = [&]() {
            std::vector<std::vector<float>> Ws(L), Bs(L);
            for (uint32_t l = 0; l < L; ++l) {
                uint64_t wElems = (uint64_t)dims[l] * dims[l+1];
                uint64_t bElems = (uint64_t)dims[l+1];
                Ws[l].assign((float*)W[l].mapped, (float*)W[l].mapped + wElems);
                Bs[l].assign((float*)b[l].mapped, (float*)b[l].mapped + bElems);
            }

            CpuMlpCache cache;
            cpu_forward_mlp((float*)A[0].mapped, Batch, dims, Ws, Bs, cache);

            std::vector<float> dY;
            float cpuLoss = cpu_mse_loss_and_dAout(cache.A[L].data(), (float*)Tbuf.mapped, Batch, DimOut, dY);

            std::vector<std::vector<float>> cpu_dW, cpu_db;
            std::vector<float> cpu_dA0;
            cpu_backward_mlp_mse(Batch, dims, Ws, cache, dY, cpu_dW, cpu_db, cpu_dA0);

            std::cout << "[CPU ref] loss=" << cpuLoss << "  sampleY0=" << cache.A[L][0] << "\n";
            return std::tuple{std::move(cpu_dW), std::move(cpu_db), std::move(cpu_dA0), cpuLoss};
        };

        auto [cpu_dW0, cpu_db0, cpu_dA00, cpuLoss0] = cpuCheckOnce();

        // run training steps
        for (uint32_t s = 0; s < Steps; ++s) {
            float gpuLoss = runOneStep(s);

            // step0 做一次对比（dA0 / dW0 / db0）
            if (s == 0) {
                // 对比 dA0
                float maxAbs = 0.f, maxRel = 0.f;
                float* gpu_dA0 = (float*)dA[0].mapped;
                for (uint64_t i = 0; i < (uint64_t)Batch * dims[0]; ++i) {
                    float g = gpu_dA0[i], r = cpu_dA00[i];
                    float ae = std::fabs(g - r);
                    float re = ae / (std::fabs(r) + 1e-6f);
                    maxAbs = std::max(maxAbs, ae);
                    maxRel = std::max(maxRel, re);
                }
                std::cout << "[Compare dA0] maxAbs=" << maxAbs << " maxRel=" << maxRel << "\n";

                // 对比每层 dW/db
                for (uint32_t l = 0; l < L; ++l) {
                    float maxAbsW=0.f, maxRelW=0.f;
                    {
                        uint64_t n = (uint64_t)dims[l] * dims[l+1];
                        float* g = (float*)dW[l].mapped;
                        auto& r = cpu_dW0[l];
                        for (uint64_t i = 0; i < n; ++i) {
                            float ae = std::fabs(g[i] - r[i]);
                            float re = ae / (std::fabs(r[i]) + 1e-6f);
                            maxAbsW = std::max(maxAbsW, ae);
                            maxRelW = std::max(maxRelW, re);
                        }
                    }
                    float maxAbsB=0.f, maxRelB=0.f;
                    {
                        uint64_t n = (uint64_t)dims[l+1];
                        float* g = (float*)db[l].mapped;
                        auto& r = cpu_db0[l];
                        for (uint64_t i = 0; i < n; ++i) {
                            float ae = std::fabs(g[i] - r[i]);
                            float re = ae / (std::fabs(r[i]) + 1e-6f);
                            maxAbsB = std::max(maxAbsB, ae);
                            maxRelB = std::max(maxRelB, re);
                        }
                    }
                    std::cout << "[Compare layer " << l << "] dW maxAbs=" << maxAbsW << " maxRel=" << maxRelW
                              << " | db maxAbs=" << maxAbsB << " maxRel=" << maxRelB << "\n";
                }

                std::cout << "[Loss CPU=" << cpuLoss0 << " GPU(step0)=" << gpuLoss
                          << "] (CPU/GPU loss may be different because of floatpoint rounding)\n";
            }
        }

        return 0;
    } catch (const std::exception& e) {
        std::cerr << "Fatal: " << e.what() << "\n";
        return 1;
    }
}
