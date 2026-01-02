#include <vulkan/vulkan.hpp>
#include <vulkan/vulkan_raii.hpp>

// =============================================================================
// Vulkan-Hpp Dynamic Dispatcher（动态函数表）
// -----------------------------------------------------------------------------
// - Vulkan 的很多函数（特别是扩展函数）需要通过 vkGetInstanceProcAddr / vkGetDeviceProcAddr 获取。
// - Vulkan-Hpp 的 dynamic dispatcher 会把这些函数指针缓存起来，让你后续用 vk:: 的接口像“正常函数调用”。
// - 下面这行：为 dynamic dispatcher 提供“全局存储”，必须只在一个 .cpp 里定义一次。
//   你现在是单文件 demo，所以放这里最合适。
// =============================================================================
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

// =============================================================================
// 工具函数：读 SPIR-V（.spv）
// -----------------------------------------------------------------------------
// CMake 会把 matmul.comp.spv 复制到可执行文件旁边。
// 运行时我们：
//   1) 先在 CWD 读
//   2) 再尝试 exe 所在目录读
// =============================================================================
static std::vector<char> readFileBytes(const std::string& path) {
    std::ifstream f(path, std::ios::binary | std::ios::ate);
    if (!f) throw std::runtime_error("Failed to open file: " + path);
    size_t size = (size_t)f.tellg();
    std::vector<char> data(size);
    f.seekg(0);
    f.read(data.data(), size);
    return data;
}

static std::vector<char> readSpvWithFallback(int argc, char** argv) {
    (void)argc;
    try { return readFileBytes("matmul.comp.spv"); } catch (...) {}

#if __has_include(<filesystem>)
    try {
        fs::path exePath = fs::path(argv[0]).lexically_normal();
        fs::path exeDir = exePath.has_parent_path() ? exePath.parent_path() : fs::current_path();
        return readFileBytes((exeDir / "matmul.comp.spv").string());
    } catch (...) {}
#endif

    throw std::runtime_error("Cannot find matmul.comp.spv. Ensure CMake copied it next to the executable.");
}

// =============================================================================
// Validation / Debug Utils 探测
// -----------------------------------------------------------------------------
// Validation layer 对学习 Vulkan 太重要了：它能把大量“同步/绑定/越界/生命周期”错误直接打印出来。
// 但注意：layer/extension 不是所有机器都装了，所以我们 runtime 探测后再决定是否启用。
// =============================================================================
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

// Debug 回调：validation 层会把错误/警告通过这里吐出来。
// 你可以在这里做：过滤、统计、断点、输出到文件等。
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
    return VK_FALSE; // VK_FALSE 表示不阻止调用继续
}

// =============================================================================
// 显式内存管理：找 memory type index
// -----------------------------------------------------------------------------
// Vulkan 的 Buffer/Image 只是“资源描述”，真正存储是 VkDeviceMemory。
// - 创建 Buffer -> 查询 MemoryRequirements（size, alignment, memoryTypeBits）
// - 从物理设备的 memory types 中选一个符合 propertyFlags 的 index
// =============================================================================
static uint32_t findMemoryTypeIndex(vk::PhysicalDevice phys, uint32_t typeBits, vk::MemoryPropertyFlags props) {
    auto mp = phys.getMemoryProperties();
    for (uint32_t i = 0; i < mp.memoryTypeCount; ++i) {
        bool typeOk = (typeBits & (1u << i)) != 0;
        bool propsOk = (mp.memoryTypes[i].propertyFlags & props) == props;
        if (typeOk && propsOk) return i;
    }
    throw std::runtime_error("No suitable memory type found.");
}

// =============================================================================
// 一个最小 Buffer+Memory+Mapping 的 RAII 封装
// -----------------------------------------------------------------------------
// 为了“最小可跑”，我们直接用 HOST_VISIBLE | HOST_COHERENT：
// - CPU 可直接写 A/B、读 C
// - 不需要 staging buffer / copy
//
// 真实工程更常见：
// - A/B/C 在 DEVICE_LOCAL（更快）
// - CPU 更新用 staging + vkCmdCopyBuffer
// =============================================================================
struct MappedBuffer {
    vk::DeviceSize size = 0;
    void* mapped = nullptr;

    // 成员析构顺序：按声明逆序析构。
    // 我们希望 buffer 先释放、memory 后释放，所以 memory 先声明，buffer 后声明。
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
        // 1) create buffer handle
        buffer = vk::raii::Buffer(device,
            vk::BufferCreateInfo({}, sz, usage, vk::SharingMode::eExclusive));

        // 2) query memory requirements
        vk::MemoryRequirements req = buffer.getMemoryRequirements();

        // 3) allocate memory
        uint32_t memType = findMemoryTypeIndex(phys, req.memoryTypeBits, memProps);
        memory = vk::raii::DeviceMemory(device, vk::MemoryAllocateInfo(req.size, memType));

        // 4) bind buffer -> memory
        buffer.bindMemory(*memory, 0);

        // 5) map (optional)
        if (memProps & vk::MemoryPropertyFlagBits::eHostVisible) {
            mapped = memory.mapMemory(0, sz);
        }
    }

    ~MappedBuffer() {
        // HOST_VISIBLE 时我们 map 了，就显式 unmap。
        //（即便释放 memory 也会解除 mapping，显式 unmap 更清晰）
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

// Push constants：超轻量参数传递（适合 M/K/N 这种小参数）
struct PushConsts { uint32_t M, K, N; };

// CPU reference matmul（行主序）
static void cpuMatMul(const float* A, const float* B, float* C, uint32_t M, uint32_t K, uint32_t N) {
    for (uint32_t i = 0; i < M; ++i) {
        for (uint32_t j = 0; j < N; ++j) {
            float acc = 0.f;
            for (uint32_t k = 0; k < K; ++k) acc += A[i * K + k] * B[k * N + j];
            C[i * N + j] = acc;
        }
    }
}

int main(int argc, char** argv) {
    try {
        // =============================================================================
        // 0) 初始化 dynamic dispatcher（不使用 vk::DynamicLoader，避免版本命名空间坑）
        // ---------------------------------------------------------------------------
        // 你已经链接了 Vulkan loader（Windows: vulkan-1.dll），所以全局符号 ::vkGetInstanceProcAddr 可用。
        // =============================================================================
        VULKAN_HPP_DEFAULT_DISPATCHER.init(::vkGetInstanceProcAddr);

        // =============================================================================
        // 1) 决定是否启用 validation（Debug 默认开）
        // =============================================================================
        bool requestValidation = false;
#ifdef ENABLE_VULKAN_VALIDATION
        requestValidation = true;
#endif

        const char* kLayer = "VK_LAYER_KHRONOS_validation";
        bool enableValidation = requestValidation && hasLayer(kLayer);
        bool enableDebugUtils = enableValidation && hasInstanceExt(VK_EXT_DEBUG_UTILS_EXTENSION_NAME);

        if (requestValidation && !enableValidation)
            std::cerr << "Warning: requested validation but VK_LAYER_KHRONOS_validation not found.\n";
        if (enableValidation && !enableDebugUtils)
            std::cerr << "Warning: validation enabled but VK_EXT_debug_utils not found.\n";

        std::vector<char const*> layers;
        std::vector<char const*> exts;
        if (enableValidation) {
            layers.push_back(kLayer);
            if (enableDebugUtils) exts.push_back(VK_EXT_DEBUG_UTILS_EXTENSION_NAME);
        }

        // =============================================================================
        // 2) 创建 Instance + Debug Messenger（如果启用）
        // ---------------------------------------------------------------------------
        // Instance 是 Vulkan 的“入口对象”：枚举物理设备、启用 layers/extensions。
        // 真正做 compute 的资源/队列属于 Device，不属于 Instance。
        // =============================================================================
        vk::ApplicationInfo appInfo("vk_hpp_matmul_demo", 1, "NoEngine", 1, VK_API_VERSION_1_1);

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
            // 之所以保留一个 C struct：因为 InstanceCreateInfo::pNext 要求是 void* 指向 C ABI struct
            dbgCI_C = (VkDebugUtilsMessengerCreateInfoEXT)dbgCI;
        }

        vk::InstanceCreateInfo ici({}, &appInfo,
                                   (uint32_t)layers.size(), layers.data(),
                                   (uint32_t)exts.size(), exts.data());
        if (enableDebugUtils) {
            // 把 debug messenger 的 create info 链到 pNext，让 instance 创建阶段也能输出 validation 信息
            ici.pNext = &dbgCI_C;
        }

        vk::raii::Context context;
        vk::raii::Instance instance(context, ici);
        VULKAN_HPP_DEFAULT_DISPATCHER.init(*instance);

        vk::raii::DebugUtilsMessengerEXT messenger{nullptr};
        if (enableDebugUtils) {
            messenger = vk::raii::DebugUtilsMessengerEXT(instance, dbgCI);
        }

        // =============================================================================
        // 3) 选物理设备 + 选 compute queue family
        // ---------------------------------------------------------------------------
        // Queue family 是硬件队列能力集合：graphics/compute/transfer...
        // 我们策略：优先 compute-only（不含 graphics），否则选任意 compute。
        //
        // 关键点：为了匹配 vk::raii::Device 构造函数，我们要保留 vk::raii::PhysicalDevice（不是裸句柄）。
        // =============================================================================
        vk::raii::PhysicalDevices physicalDevices(instance);
        if (physicalDevices.empty()) throw std::runtime_error("No Vulkan physical device found.");

        int bestDevScore = -1;
        size_t bestDevIndex = 0;
        uint32_t bestComputeQF = UINT32_MAX;
        vk::QueueFamilyProperties chosenQFP{};

        for (size_t di = 0; di < physicalDevices.size(); ++di) {
            auto const& pd = physicalDevices[di];
            auto qfps = pd.getQueueFamilyProperties();

            int bestQScoreOnThisDev = -1;
            uint32_t bestQOnThisDev = UINT32_MAX;
            vk::QueueFamilyProperties bestQFPOnThisDev{};

            for (uint32_t qi = 0; qi < (uint32_t)qfps.size(); ++qi) {
                if (!(qfps[qi].queueFlags & vk::QueueFlagBits::eCompute)) continue;
                bool computeOnly = !(qfps[qi].queueFlags & vk::QueueFlagBits::eGraphics);
                int score = computeOnly ? 2 : 1;
                if (score > bestQScoreOnThisDev) {
                    bestQScoreOnThisDev = score;
                    bestQOnThisDev = qi;
                    bestQFPOnThisDev = qfps[qi];
                }
            }
            if (bestQOnThisDev == UINT32_MAX) continue;

            if (bestQScoreOnThisDev > bestDevScore) {
                bestDevScore = bestQScoreOnThisDev;
                bestDevIndex = di;
                bestComputeQF = bestQOnThisDev;
                chosenQFP = bestQFPOnThisDev;
            }
        }

        if (bestDevScore < 0) throw std::runtime_error("No compute-capable queue family found.");

        vk::raii::PhysicalDevice const& physR = physicalDevices[bestDevIndex];
        vk::PhysicalDevice phys = *physR; // 裸句柄：用于 getProperties / memory query 等更方便
        uint32_t computeQF = bestComputeQF;

        auto props = phys.getProperties();
        std::cout << "Using GPU: " << props.deviceName << "\n";

        // timestamp 支持：队列族里 timestampValidBits != 0 表示可以写 timestamp query
        bool supportsTimestamps = (chosenQFP.timestampValidBits != 0);
        std::cout << "timestampPeriod: " << props.limits.timestampPeriod << " ns/tick\n";
        std::cout << "queue timestampValidBits: " << chosenQFP.timestampValidBits << "\n";
        std::cout << "supportsTimestamps: " << (supportsTimestamps ? "YES" : "NO") << "\n";

        // =============================================================================
        // 4) 创建 Device + 获取 Queue
        // ---------------------------------------------------------------------------
        // Device 是你创建 buffer/pipeline/descriptor/command pool 的“工厂”。
        // Queue 是你提交命令（command buffer）执行的通道。
        //
        // 注意：vk::raii::Device 构造函数要求 vk::raii::PhysicalDevice，这就是你之前编译报错的根因。
        // =============================================================================
        float prio = 1.0f;
        vk::DeviceQueueCreateInfo dqci({}, computeQF, 1, &prio);
        vk::DeviceCreateInfo dci({}, 1, &dqci);

        vk::raii::Device device(physR, dci);
        VULKAN_HPP_DEFAULT_DISPATCHER.init(*device);

        vk::Queue queue = device.getQueue(computeQF, 0);

        // =============================================================================
        // 5) CommandPool + CommandBuffer
        // ---------------------------------------------------------------------------
        // Vulkan 执行模型：你先把命令录到 command buffer，然后提交给 queue 异步执行。
        // =============================================================================
        vk::raii::CommandPool cmdPool(device, vk::CommandPoolCreateInfo(
            vk::CommandPoolCreateFlagBits::eResetCommandBuffer, computeQF));

        vk::raii::CommandBuffers cmdBuffers(device, vk::CommandBufferAllocateInfo(
            *cmdPool, vk::CommandBufferLevel::ePrimary, 1));

        vk::CommandBuffer cmd = *cmdBuffers.front();

        // =============================================================================
        // 6) 准备数据：A/B/C buffer（Host Visible）
        // =============================================================================
        const uint32_t M = 32, K = 64, N = 512;
        const size_t bytesA = size_t(M) * K * sizeof(float);
        const size_t bytesB = size_t(K) * N * sizeof(float);
        const size_t bytesC = size_t(M) * N * sizeof(float);

        vk::MemoryPropertyFlags hostMem =
            vk::MemoryPropertyFlagBits::eHostVisible | vk::MemoryPropertyFlagBits::eHostCoherent;

        MappedBuffer bufA(device, phys, bytesA, vk::BufferUsageFlagBits::eStorageBuffer, hostMem);
        MappedBuffer bufB(device, phys, bytesB, vk::BufferUsageFlagBits::eStorageBuffer, hostMem);
        MappedBuffer bufC(device, phys, bytesC, vk::BufferUsageFlagBits::eStorageBuffer, hostMem);

        float* A = reinterpret_cast<float*>(bufA.mapped);
        float* B = reinterpret_cast<float*>(bufB.mapped);
        float* C = reinterpret_cast<float*>(bufC.mapped);

        std::mt19937 rng(114514);
        std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
        for (size_t i = 0; i < size_t(M) * K; ++i) A[i] = dist(rng);
        for (size_t i = 0; i < size_t(K) * N; ++i) B[i] = dist(rng);
        std::memset(C, 0, bytesC);

        // =============================================================================
        // 7) Descriptor Set：把 buffer “绑定”给 shader
        // ---------------------------------------------------------------------------
        // Vulkan 的资源绑定是两层：
        //   - DescriptorSetLayout：描述 shader 接口（binding/type/stage）
        //   - DescriptorSet：某次执行的资源实例（具体哪个 buffer/image）
        //
        // matmul.comp 里写的是：
        //   set=0 binding=0 -> A
        //   set=0 binding=1 -> B
        //   set=0 binding=2 -> C
        // =============================================================================
        std::array<vk::DescriptorSetLayoutBinding, 3> bindings = {
            vk::DescriptorSetLayoutBinding(0, vk::DescriptorType::eStorageBuffer, 1, vk::ShaderStageFlagBits::eCompute),
            vk::DescriptorSetLayoutBinding(1, vk::DescriptorType::eStorageBuffer, 1, vk::ShaderStageFlagBits::eCompute),
            vk::DescriptorSetLayoutBinding(2, vk::DescriptorType::eStorageBuffer, 1, vk::ShaderStageFlagBits::eCompute),
        };

        vk::raii::DescriptorSetLayout dsl(device, vk::DescriptorSetLayoutCreateInfo(
            {}, (uint32_t)bindings.size(), bindings.data()));

        // ---------------------------
        // DescriptorPool（非常关键的坑点解释）
        //
        // 你发现加 VK_DESCRIPTOR_POOL_CREATE_FREE_DESCRIPTOR_SET_BIT 后“修好了”，原因是：
        // - Vulkan 规则：只有带了 FREE_DESCRIPTOR_SET_BIT 的 pool 才允许 vkFreeDescriptorSets 单独释放 set。
        // - vk::raii::DescriptorSets 的析构通常会帮你调用 vkFreeDescriptorSets（更 RAII、也更安全）。
        // - 所以如果 pool 没有这个 flag，析构 DescriptorSets 就会触发 validation 错误/不合法行为。
        //
        // 另一种路线（不用这个 flag）：
        // - 你完全不 free 单个 set，而是统一在最后 destroy pool；
        //   但这要求你的 RAII 行为不要去 free set（实现/版本差异会踩坑），所以你这条路线最稳：直接开 flag。
        // ---------------------------
        vk::DescriptorPoolSize poolSize(vk::DescriptorType::eStorageBuffer, 3);

        vk::raii::DescriptorPool descPool(device,
            vk::DescriptorPoolCreateInfo(
                vk::DescriptorPoolCreateFlagBits::eFreeDescriptorSet, // <-- 你修复的关键
                1,                                                     // maxSets
                1,                                                     // poolSizeCount
                &poolSize));

        vk::raii::DescriptorSets dsets(device, vk::DescriptorSetAllocateInfo(*descPool, 1, &(*dsl)));
        vk::DescriptorSet dset = *dsets.front();

        vk::DescriptorBufferInfo infoA(*bufA.buffer, 0, bytesA);
        vk::DescriptorBufferInfo infoB(*bufB.buffer, 0, bytesB);
        vk::DescriptorBufferInfo infoC(*bufC.buffer, 0, bytesC);

        std::array<vk::WriteDescriptorSet, 3> writes = {
            vk::WriteDescriptorSet(dset, 0, 0, 1, vk::DescriptorType::eStorageBuffer, nullptr, &infoA),
            vk::WriteDescriptorSet(dset, 1, 0, 1, vk::DescriptorType::eStorageBuffer, nullptr, &infoB),
            vk::WriteDescriptorSet(dset, 2, 0, 1, vk::DescriptorType::eStorageBuffer, nullptr, &infoC),
        };
        device.updateDescriptorSets(writes, {});

        // =============================================================================
        // 8) PipelineLayout + Compute Pipeline
        // ---------------------------------------------------------------------------
        // PipelineLayout = descriptor set layouts + push constant ranges
        // - 这是 Vulkan 的“接口契约”：pipeline 创建时就固定了 shader 能访问哪些资源、push constant 范围等。
        //
        // Compute pipeline 比 graphics pipeline 简单：
        // - 没有 render pass / vertex input / rasterization / blending 等固定流水线状态
        // - 主要就是：shader + layout
        // =============================================================================
        vk::PushConstantRange pcr(vk::ShaderStageFlagBits::eCompute, 0, sizeof(PushConsts));
        vk::raii::PipelineLayout pipelineLayout(device, vk::PipelineLayoutCreateInfo({}, 1, &(*dsl), 1, &pcr));

        auto spv = readSpvWithFallback(argc, argv);
        vk::raii::ShaderModule shaderModule(device, vk::ShaderModuleCreateInfo(
            {}, spv.size(), reinterpret_cast<const uint32_t*>(spv.data())));

        vk::PipelineShaderStageCreateInfo stage({}, vk::ShaderStageFlagBits::eCompute, *shaderModule, "main");
        vk::ComputePipelineCreateInfo cpci({}, stage, *pipelineLayout);

        // 建议用 device.createComputePipeline，而不是直接构造 vk::raii::Pipeline(...)
        // 因为不同 headers 版本中构造函数重载/参数差异会让你踩坑。
        vk::raii::Pipeline pipeline = device.createComputePipeline(nullptr, cpci);

        // =============================================================================
        // 9) QueryPool（timestamp）用于 GPU 计时（可选）
        // ---------------------------------------------------------------------------
        // wall-time：submit 到 fence 返回（包含排队等待、调度等）
        // timestamp：在命令流里写时间戳，更接近“某段 GPU 工作”的耗时
        // =============================================================================
        vk::raii::QueryPool queryPool{nullptr};
        if (supportsTimestamps) {
            queryPool = vk::raii::QueryPool(device, vk::QueryPoolCreateInfo({}, vk::QueryType::eTimestamp, 2, {}));
        }

        // =============================================================================
        // 10) 录制 CommandBuffer：bind + push constants + dispatch + barrier
        // ---------------------------------------------------------------------------
        // dispatch 的工作方式（类似 CUDA grid/block）：
        // - shader local_size = 16x16（每个 workgroup 256 线程）
        // - vkCmdDispatch(gx, gy, gz) 传的是 workgroup 数量
        // - 全局线程 id：gl_GlobalInvocationID = workgroupID * localSize + localInvocationID
        //
        // 我们让：
        // - global_x 对应 col（N）
        // - global_y 对应 row（M）
        // 所以 gx=ceil(N/16)，gy=ceil(M/16)
        //
        // barrier 的意义（非常重要）：
        // - fence 只保证“GPU 完成这批命令”
        // - barrier 决定“内存可见性 / 访问顺序”
        // 这里我们需要：compute shader 写 bufC -> host 读 bufC
        // =============================================================================
        cmd.begin(vk::CommandBufferBeginInfo{});

        if (supportsTimestamps) {
            cmd.resetQueryPool(*queryPool, 0, 2);
            cmd.writeTimestamp(vk::PipelineStageFlagBits::eComputeShader, *queryPool, 0);
        }

        cmd.bindPipeline(vk::PipelineBindPoint::eCompute, *pipeline);
        cmd.bindDescriptorSets(vk::PipelineBindPoint::eCompute, *pipelineLayout, 0, dset, {});

        PushConsts pc{M, K, N};
        cmd.pushConstants(*pipelineLayout, vk::ShaderStageFlagBits::eCompute, 0, sizeof(PushConsts), &pc);

        auto ceilDiv = [](uint32_t a, uint32_t b) { return (a + b - 1) / b; };
        cmd.dispatch(ceilDiv(N, 16), ceilDiv(M, 16), 1);

        if (supportsTimestamps) {
            cmd.writeTimestamp(vk::PipelineStageFlagBits::eComputeShader, *queryPool, 1);
        }

        vk::BufferMemoryBarrier bmb(
            vk::AccessFlagBits::eShaderWrite,
            vk::AccessFlagBits::eHostRead,
            VK_QUEUE_FAMILY_IGNORED, VK_QUEUE_FAMILY_IGNORED,
            *bufC.buffer, 0, bytesC
        );

        cmd.pipelineBarrier(
            vk::PipelineStageFlagBits::eComputeShader,
            vk::PipelineStageFlagBits::eHost,
            {}, nullptr, bmb, nullptr
        );

        cmd.end();

        // =============================================================================
        // 11) 提交 queue + fence 等待（wall time）
        // ---------------------------------------------------------------------------
        // Fence 是 CPU 等 GPU 的同步原语：
        // - queue.submit(...) 异步提交
        // - waitForFences(...) 阻塞直到 GPU 执行完成
        // =============================================================================
        vk::raii::Fence fence(device, vk::FenceCreateInfo{});
        vk::SubmitInfo si({}, {}, {}, 1, &cmd);

        auto t0 = std::chrono::high_resolution_clock::now();
        queue.submit(si, *fence);
        vk::Result wr = device.waitForFences(*fence, VK_TRUE, UINT64_MAX);
        if (wr != vk::Result::eSuccess) throw std::runtime_error("waitForFences failed");
        auto t1 = std::chrono::high_resolution_clock::now();
        double gpuWallMs = std::chrono::duration<double, std::milli>(t1 - t0).count();

        // =============================================================================
        // 12) GPU timestamp 计时（如果支持）
        // ---------------------------------------------------------------------------
        // 注意：你的 SDK 下 vk::raii::Device 没有 getQueryPoolResults，所以用裸 vk::Device 调。
        // =============================================================================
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
            } else {
                std::cerr << "Warning: getQueryPoolResults failed -> skip timestamp timing.\n";
            }
        }

        // =============================================================================
        // 13) CPU 参考计算 + 对比
        // =============================================================================
        std::vector<float> cpuC(size_t(M) * N);

        auto c0 = std::chrono::high_resolution_clock::now();
        cpuMatMul(A, B, cpuC.data(), M, K, N);
        auto c1 = std::chrono::high_resolution_clock::now();
        double cpuMs = std::chrono::duration<double, std::milli>(c1 - c0).count();

        float maxAbsErr = 0.f, maxRelErr = 0.f;
        for (size_t i = 0; i < size_t(M) * N; ++i) {
            float g = C[i], ref = cpuC[i];
            float absErr = std::fabs(g - ref);
            float relErr = absErr / (std::fabs(ref) + 1e-6f);
            maxAbsErr = std::max(maxAbsErr, absErr);
            maxRelErr = std::max(maxRelErr, relErr);
        }

        std::cout << "\nMatMul M=" << M << " K=" << K << " N=" << N << "\n";
        std::cout << "Max abs error: " << maxAbsErr << "\n";
        std::cout << "Max rel error: " << maxRelErr << "\n";
        std::cout << "Sample C[0]: gpu=" << C[0] << " cpu=" << cpuC[0] << "\n";
        std::cout << "CPU time: " << cpuMs << " ms\n";
        std::cout << "GPU time (submit->fence wall): " << gpuWallMs << " ms\n";
        if (supportsTimestamps && gpuTimestampMs >= 0.0) {
            std::cout << "GPU time (timestamps): " << gpuTimestampMs << " ms\n";
        } else {
            std::cout << "GPU timestamps unsupported/unavailable -> skipped.\n";
        }

        // 作用域结束：所有 vk::raii::* 自动析构，完成资源释放
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "Fatal: " << e.what() << "\n";
        return 1;
    }
}
