#include <vulkan/vulkan.h>

#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <iostream>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>
#include <chrono>
/*
================================================================================
Vulkan Compute 最小 Demo：矩阵乘法 C = A(MxK) * B(KxN)，并与 CPU 结果对比。

你会在这份代码里看到 Vulkan 的典型“骨架”：
  1) Instance（可选 validation layer / debug）
  2) PhysicalDevice（选 GPU） + QueueFamily（选 compute queue）
  3) Device（逻辑设备） + Queue（提交执行的队列）
  4) Buffer + Memory（显式创建资源与分配显存/内存）
  5) DescriptorSet（把 buffer 绑定给 shader）
  6) ComputePipeline（由 SPIR-V shader + pipeline layout 组成）
  7) CommandBuffer（录制：bind pipeline / bind descriptor / push constants / dispatch）
  8) 同步（Fence 等待完成；Barrier 解决“可见性/顺序”）
  9) 读回数据，与 CPU 结果对比

核心思想：
- Vulkan 是“显式 API”：
  你必须明确告诉驱动：资源如何绑定、内存在哪里、什么时候读/写、何时同步。
- Compute shader 与 Graphics pipeline 能共享同一套资源与同步模型：
  你这份 demo 只做 compute，但它与渲染组合时结构相同：只是在后面加 render pass/draw。

================================================================================
*/


// -----------------------------
// 0) Validation Layer + Debug Utils
// -----------------------------
static const char* kValidationLayer = "VK_LAYER_KHRONOS_validation";

// 枚举是否存在某个 instance layer
static bool hasInstanceLayer(const char* name) {
    uint32_t count = 0;
    vkEnumerateInstanceLayerProperties(&count, nullptr);
    std::vector<VkLayerProperties> props(count);
    vkEnumerateInstanceLayerProperties(&count, props.data());
    for (auto& p : props) {
        if (std::string(p.layerName) == name) return true;
    }
    return false;
}

// 枚举是否存在某个 instance extension
static bool hasInstanceExtension(const char* name) {
    uint32_t count = 0;
    vkEnumerateInstanceExtensionProperties(nullptr, &count, nullptr);
    std::vector<VkExtensionProperties> exts(count);
    vkEnumerateInstanceExtensionProperties(nullptr, &count, exts.data());
    for (auto& e : exts) {
        if (std::string(e.extensionName) == name) return true;
    }
    return false;
}

// Debug messenger 回调：validation layer 的报错/警告会走这里
static VKAPI_ATTR VkBool32 VKAPI_CALL debugCallback(
    VkDebugUtilsMessageSeverityFlagBitsEXT severity,
    VkDebugUtilsMessageTypeFlagsEXT type,
    const VkDebugUtilsMessengerCallbackDataEXT* callbackData,
    void* userData) {

    (void)type;
    (void)userData;

    const char* sev =
        (severity & VK_DEBUG_UTILS_MESSAGE_SEVERITY_ERROR_BIT_EXT) ? "ERROR" :
        (severity & VK_DEBUG_UTILS_MESSAGE_SEVERITY_WARNING_BIT_EXT) ? "WARN" :
        (severity & VK_DEBUG_UTILS_MESSAGE_SEVERITY_INFO_BIT_EXT) ? "INFO" : "VERBOSE";

    std::cerr << "[VULKAN " << sev << "] " << callbackData->pMessage << "\n";
    return VK_FALSE;
}

static VkDebugUtilsMessengerCreateInfoEXT makeDebugMessengerCI() {
    VkDebugUtilsMessengerCreateInfoEXT ci{VK_STRUCTURE_TYPE_DEBUG_UTILS_MESSENGER_CREATE_INFO_EXT};
    ci.messageSeverity =
        VK_DEBUG_UTILS_MESSAGE_SEVERITY_WARNING_BIT_EXT |
        VK_DEBUG_UTILS_MESSAGE_SEVERITY_ERROR_BIT_EXT;
    ci.messageType =
        VK_DEBUG_UTILS_MESSAGE_TYPE_GENERAL_BIT_EXT |
        VK_DEBUG_UTILS_MESSAGE_TYPE_VALIDATION_BIT_EXT |
        VK_DEBUG_UTILS_MESSAGE_TYPE_PERFORMANCE_BIT_EXT;
    ci.pfnUserCallback = debugCallback;
    return ci;
}

// debug utils 是 extension 函数，需要 vkGetInstanceProcAddr
static VkResult CreateDebugUtilsMessengerEXT(
    VkInstance instance,
    const VkDebugUtilsMessengerCreateInfoEXT* pCreateInfo,
    const VkAllocationCallbacks* pAllocator,
    VkDebugUtilsMessengerEXT* pMessenger) {

    auto fn = (PFN_vkCreateDebugUtilsMessengerEXT)vkGetInstanceProcAddr(
        instance, "vkCreateDebugUtilsMessengerEXT");
    if (!fn) return VK_ERROR_EXTENSION_NOT_PRESENT;
    return fn(instance, pCreateInfo, pAllocator, pMessenger);
}

static void DestroyDebugUtilsMessengerEXT(
    VkInstance instance,
    VkDebugUtilsMessengerEXT messenger,
    const VkAllocationCallbacks* pAllocator) {

    auto fn = (PFN_vkDestroyDebugUtilsMessengerEXT)vkGetInstanceProcAddr(
        instance, "vkDestroyDebugUtilsMessengerEXT");
    if (fn) fn(instance, messenger, pAllocator);
}

// -----------------------------
// 简单的错误检查宏
// -----------------------------
static void VK_CHECK(VkResult r, const char* msg) {
    if (r != VK_SUCCESS) {
        throw std::runtime_error(std::string(msg) + " (VkResult=" + std::to_string(r) + ")");
    }
}

// 读取 SPIR-V 文件（注意：程序运行时工作目录必须能找到 matmul.comp.spv）
static std::vector<char> readFile(const std::string& path) {
    std::ifstream file(path, std::ios::binary | std::ios::ate);
    if (!file) throw std::runtime_error("Failed to open file: " + path);
    size_t size = (size_t)file.tellg();
    std::vector<char> data(size);
    file.seekg(0);
    file.read(data.data(), size);
    return data;
}

/*
================================================================================
MemoryType 选择：Vulkan 的“显式内存管理”是相对 OpenCL 的最大门槛之一。

- 创建 VkBuffer/VkImage 只是“描述资源”，真正的存储由 VkDeviceMemory 表示；
- 你必须：
    vkCreateBuffer
    vkGetBufferMemoryRequirements -> (size, alignment, memoryTypeBits)
    vkAllocateMemory (选一个 memoryTypeIndex)
    vkBindBufferMemory

memoryTypeIndex 需要你根据 memoryTypeBits 和你想要的属性（HOST_VISIBLE等）自己挑。

这就是很多人用 VMA (Vulkan Memory Allocator) 的原因：避免写一堆琐碎的分配逻辑。
================================================================================
*/
static uint32_t findMemoryTypeIndex(VkPhysicalDevice phys, uint32_t typeBits, VkMemoryPropertyFlags props) {
    VkPhysicalDeviceMemoryProperties mp{};
    vkGetPhysicalDeviceMemoryProperties(phys, &mp);

    for (uint32_t i = 0; i < mp.memoryTypeCount; ++i) {
        const bool typeOk = (typeBits & (1u << i)) != 0;
        const bool propsOk = (mp.memoryTypes[i].propertyFlags & props) == props;
        if (typeOk && propsOk) return i;
    }
    throw std::runtime_error("No suitable memory type found for requested properties.");
}

struct Buffer {
    VkBuffer buf = VK_NULL_HANDLE;
    VkDeviceMemory mem = VK_NULL_HANDLE;
    VkDeviceSize size = 0;
    void* mapped = nullptr; // 如果是 HOST_VISIBLE 内存，会 map 到 CPU 地址空间
};

/*
================================================================================
createBuffer：创建一个 buffer，并分配/绑定内存；如果 HOST_VISIBLE，则映射到 CPU。

注意点：
1) 这份 demo 为了“最小可跑”，直接用 HOST_VISIBLE | HOST_COHERENT 内存：
   - 优点：CPU 可直接写入/读回，不需要 staging；
   - 缺点：很多 GPU 上这类内存带宽/延迟不如 DEVICE_LOCAL，性能可能差。

2) 真正做性能优化时，常见套路：
   - A/B/C 放 DEVICE_LOCAL
   - CPU 写入用 staging buffer + vkCmdCopyBuffer
   - 读回也用 staging（或 persistent mapped staging）

3) HOST_COHERENT 的含义：
   - 你 map 后写入，通常不需要手动 vkFlushMappedMemoryRanges；
   - 读回通常不需要 vkInvalidateMappedMemoryRanges；
   但要注意：coherent ≠ automatically synchronized。
   仍然需要 GPU/CPU 同步点（比如 fence）保证 GPU 写完了你再读。
================================================================================
*/
static Buffer createBuffer(VkDevice dev, VkPhysicalDevice phys, VkDeviceSize size,
                           VkBufferUsageFlags usage, VkMemoryPropertyFlags memProps) {
    Buffer out{};
    out.size = size;

    VkBufferCreateInfo bci{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
    bci.size = size;
    bci.usage = usage;
    bci.sharingMode = VK_SHARING_MODE_EXCLUSIVE; // 单队列使用最简单；多队列需考虑并发/ownership transfer

    VK_CHECK(vkCreateBuffer(dev, &bci, nullptr, &out.buf), "vkCreateBuffer failed");

    VkMemoryRequirements req{};
    vkGetBufferMemoryRequirements(dev, out.buf, &req);

    VkMemoryAllocateInfo mai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
    mai.allocationSize = req.size;
    mai.memoryTypeIndex = findMemoryTypeIndex(phys, req.memoryTypeBits, memProps);

    VK_CHECK(vkAllocateMemory(dev, &mai, nullptr, &out.mem), "vkAllocateMemory failed");
    VK_CHECK(vkBindBufferMemory(dev, out.buf, out.mem, 0), "vkBindBufferMemory failed");

    if (memProps & VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT) {
        VK_CHECK(vkMapMemory(dev, out.mem, 0, size, 0, &out.mapped), "vkMapMemory failed");
    }
    return out;
}

static void destroyBuffer(VkDevice dev, Buffer& b) {
    if (b.mapped) vkUnmapMemory(dev, b.mem);
    if (b.buf) vkDestroyBuffer(dev, b.buf, nullptr);
    if (b.mem) vkFreeMemory(dev, b.mem, nullptr);
    b = {};
}

// Push Constants：一种“超轻量参数传递”方式。
// 相比 uniform buffer：无需创建/更新 buffer；缺点是容量小（受限于 device limit）。
// 对小参数（矩阵尺寸、标量系数、offset 等）非常适合。
struct PushConsts {
    uint32_t M;
    uint32_t K;
    uint32_t N;
};

// CPU 参考实现：行主序矩阵乘
static void cpuMatMul(const float* A, const float* B, float* C, uint32_t M, uint32_t K, uint32_t N) {
    for (uint32_t i = 0; i < M; ++i) {
        for (uint32_t j = 0; j < N; ++j) {
            float acc = 0.f;
            for (uint32_t k = 0; k < K; ++k) {
                acc += A[i * K + k] * B[k * N + j];
            }
            C[i * N + j] = acc;
        }
    }
}

int main() {
    try {
        // =========================================================================
        // (0) 问题规模：你可以改这里验证不同规模
        // =========================================================================
        const uint32_t M = 32;
        const uint32_t K = 64;
        const uint32_t N = 512;

        const size_t bytesA = size_t(M) * K * sizeof(float);
        const size_t bytesB = size_t(K) * N * sizeof(float);
        const size_t bytesC = size_t(M) * N * sizeof(float);

        // =========================================================================
        // (1) VkInstance：Vulkan 的“入口对象”
        //
        // - Instance 负责：加载 Vulkan 驱动、枚举物理设备、启用 layer/extension。
        // - 你真正执行 compute 的资源/队列属于 VkDevice（逻辑设备），不是 instance。
        //
        // 启用 validation layer + debug utils messenger

        const bool enableValidation = hasInstanceLayer(kValidationLayer);
        const bool hasDebugUtils = hasInstanceExtension(VK_EXT_DEBUG_UTILS_EXTENSION_NAME);

        if (!enableValidation) {
            std::cerr << "Warning: VK_LAYER_KHRONOS_validation not found. Running WITHOUT validation.\n";
        }
        if (enableValidation && !hasDebugUtils) {
            std::cerr << "Warning: VK_EXT_debug_utils not found. Running validation but without debug messenger.\n";
        }
        std::vector<const char*> layers;
        std::vector<const char*> exts;
        if (enableValidation) {
            layers.push_back(kValidationLayer);
            if (hasDebugUtils) exts.push_back(VK_EXT_DEBUG_UTILS_EXTENSION_NAME);
        }

        VkApplicationInfo app{VK_STRUCTURE_TYPE_APPLICATION_INFO};
        app.pApplicationName = "VulkanComputeMatMulDemo";
        app.applicationVersion = VK_MAKE_VERSION(1, 0, 0);
        app.pEngineName = "NoEngine";
        app.engineVersion = VK_MAKE_VERSION(1, 0, 0);
        app.apiVersion = VK_API_VERSION_1_1;

        // 小技巧：把 dbgCI 挂到 pNext，上报 instance 创建阶段的问题
        VkDebugUtilsMessengerCreateInfoEXT dbgCI{};
        if (enableValidation && hasDebugUtils) dbgCI = makeDebugMessengerCI();

        VkInstanceCreateInfo ici{VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO};
        ici.pApplicationInfo = &app;
        ici.enabledLayerCount = (uint32_t)layers.size();
        ici.ppEnabledLayerNames = layers.empty() ? nullptr : layers.data();
        ici.enabledExtensionCount = (uint32_t)exts.size();
        ici.ppEnabledExtensionNames = exts.empty() ? nullptr : exts.data();
        ici.pNext = (enableValidation && hasDebugUtils) ? &dbgCI : nullptr;

        VkInstance instance = VK_NULL_HANDLE;
        VK_CHECK(vkCreateInstance(&ici, nullptr, &instance), "vkCreateInstance failed");
        VkDebugUtilsMessengerEXT messenger = VK_NULL_HANDLE;

        if (enableValidation && hasDebugUtils) {
            VK_CHECK(CreateDebugUtilsMessengerEXT(instance, &dbgCI, nullptr, &messenger),
                     "CreateDebugUtilsMessengerEXT failed");
        }

        // =========================================================================
        // (2) 选择 VkPhysicalDevice + compute queue family
        //
        // - PhysicalDevice 代表真实 GPU（或 CPU/软件实现）。
        // - QueueFamily 代表硬件队列类型：
        //   * VK_QUEUE_COMPUTE_BIT：能跑 compute
        //   * VK_QUEUE_GRAPHICS_BIT：能跑图形
        //   * VK_QUEUE_TRANSFER_BIT：擅长 copy
        //
        // 很多 GPU 的 graphics queue 也支持 compute；
        // 有的设备还提供 compute-only queue（可能更适合并行/异步 compute）。
        // =========================================================================
        uint32_t devCount = 0;
        VK_CHECK(vkEnumeratePhysicalDevices(instance, &devCount, nullptr),
                 "vkEnumeratePhysicalDevices count failed");
        if (devCount == 0) throw std::runtime_error("No Vulkan physical device found.");

        std::vector<VkPhysicalDevice> physDevs(devCount);
        VK_CHECK(vkEnumeratePhysicalDevices(instance, &devCount, physDevs.data()),
                 "vkEnumeratePhysicalDevices failed");

        VkPhysicalDevice phys = VK_NULL_HANDLE;
        uint32_t computeQF = UINT32_MAX;

        for (auto pd : physDevs) {
            uint32_t qCount = 0;
            vkGetPhysicalDeviceQueueFamilyProperties(pd, &qCount, nullptr);
            std::vector<VkQueueFamilyProperties> qProps(qCount);
            vkGetPhysicalDeviceQueueFamilyProperties(pd, &qCount, qProps.data());

            // 选一个支持 compute 的 queue family；如果有 compute-only，就优先选它
            for (uint32_t i = 0; i < qCount; ++i) {
                if (qProps[i].queueFlags & VK_QUEUE_COMPUTE_BIT) {
                    bool isComputeOnly = (qProps[i].queueFlags & VK_QUEUE_GRAPHICS_BIT) == 0;
                    phys = pd;
                    computeQF = i;
                    if (isComputeOnly) break;
                }
            }
            if (phys != VK_NULL_HANDLE) break;
        }

        if (phys == VK_NULL_HANDLE) throw std::runtime_error("No suitable physical device with compute queue found.");

        // 打印一些关键 limit（做 compute 性能/正确性时经常要看这些）
        VkPhysicalDeviceProperties props{};
        vkGetPhysicalDeviceProperties(phys, &props);
        std::cout << "Using GPU: " << props.deviceName << "\n";
        std::cout << "API version: "
                  << VK_VERSION_MAJOR(props.apiVersion) << "."
                  << VK_VERSION_MINOR(props.apiVersion) << "."
                  << VK_VERSION_PATCH(props.apiVersion) << "\n";
        std::cout << "Max push constants size: " << props.limits.maxPushConstantsSize << " bytes\n";
        std::cout << "Max compute workgroup invocations: " << props.limits.maxComputeWorkGroupInvocations << "\n";
        std::cout << "Max compute workgroup size: "
                  << props.limits.maxComputeWorkGroupSize[0] << ", "
                  << props.limits.maxComputeWorkGroupSize[1] << ", "
                  << props.limits.maxComputeWorkGroupSize[2] << "\n";
        std::cout << "Max compute workgroup count: "
                  << props.limits.maxComputeWorkGroupCount[0] << ", "
                  << props.limits.maxComputeWorkGroupCount[1] << ", "
                  << props.limits.maxComputeWorkGroupCount[2] << "\n";

        // queue family 的 timestampValidBits=0 表示不支持 timestamp
        uint32_t timestampValidBits = 0;
        {
            uint32_t qCount = 0;
            vkGetPhysicalDeviceQueueFamilyProperties(phys, &qCount, nullptr);
            std::vector<VkQueueFamilyProperties> qProps(qCount);
            vkGetPhysicalDeviceQueueFamilyProperties(phys, &qCount, qProps.data());
            timestampValidBits = qProps[computeQF].timestampValidBits;
        }
        const bool supportsTimestamps =
            (timestampValidBits != 0) && (props.limits.timestampComputeAndGraphics == VK_TRUE);

        std::cout << "supportsTimestamps: " << (supportsTimestamps ? "YES" : "NO")
                  << " (timestampValidBits=" << timestampValidBits
                  << ", timestampComputeAndGraphics=" << (props.limits.timestampComputeAndGraphics ? "YES" : "NO") << ")\n";

        // =========================================================================
        // (3) VkDevice（逻辑设备）+ VkQueue（执行队列）
        //
        // - 逻辑设备是你真正创建 buffer/pipeline/descriptor 的地方；
        // - 队列是提交命令（command buffers）执行的地方。
        //
        // Vulkan 的思想是：你先录制命令到 VkCommandBuffer，然后提交到 queue。
        // =========================================================================
        float qPriority = 1.0f;
        VkDeviceQueueCreateInfo dqci{VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO};
        dqci.queueFamilyIndex = computeQF;
        dqci.queueCount = 1;
        dqci.pQueuePriorities = &qPriority;

        VkDeviceCreateInfo dci{VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO};
        dci.queueCreateInfoCount = 1;
        dci.pQueueCreateInfos = &dqci;

        VkDevice device = VK_NULL_HANDLE;
        VK_CHECK(vkCreateDevice(phys, &dci, nullptr, &device), "vkCreateDevice failed");

        VkQueue queue = VK_NULL_HANDLE;
        vkGetDeviceQueue(device, computeQF, 0, &queue);

        // =========================================================================
        // (4) CommandPool + CommandBuffer
        //
        // - CommandPool 管理 command buffer 的内存；
        // - CommandBuffer 是“命令录制容器”：
        //   你在里面写：bind pipeline / bind descriptor / dispatch / barrier ...
        //
        // 这里用 RESET_COMMAND_BUFFER_BIT，方便未来重复录制（demo 里只录一次）
        // =========================================================================
        VkCommandPoolCreateInfo cpci{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO};
        cpci.queueFamilyIndex = computeQF;
        cpci.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;

        VkCommandPool cmdPool = VK_NULL_HANDLE;
        VK_CHECK(vkCreateCommandPool(device, &cpci, nullptr, &cmdPool), "vkCreateCommandPool failed");

        VkCommandBufferAllocateInfo cbai{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
        cbai.commandPool = cmdPool;
        cbai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
        cbai.commandBufferCount = 1;

        VkCommandBuffer cmd = VK_NULL_HANDLE;
        VK_CHECK(vkAllocateCommandBuffers(device, &cbai, &cmd), "vkAllocateCommandBuffers failed");

        // =========================================================================
        // (5) 创建 A/B/C buffer
        //
        // 关键点：在 Vulkan 里 buffer 只是“句柄”，真正的数据存储在 VkDeviceMemory 中。
        //
        // demo 为了最简单，使用 HOST_VISIBLE|HOST_COHERENT：
        // - CPU 直接写 A/B
        // - GPU 写 C
        // - CPU 直接读 C
        //
        // 注意：HOST_COHERENT 不等于不需要同步；仍然必须等待 GPU 写完（fence）。
        // =========================================================================
        const VkMemoryPropertyFlags hostMem =
            VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;

        Buffer bufA = createBuffer(device, phys, bytesA, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, hostMem);
        Buffer bufB = createBuffer(device, phys, bytesB, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, hostMem);
        Buffer bufC = createBuffer(device, phys, bytesC, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, hostMem);

        // 填充输入
        std::mt19937 rng(114514);
        std::uniform_real_distribution<float> dist(-1.0f, 1.0f);

        float* A = reinterpret_cast<float*>(bufA.mapped);
        float* B = reinterpret_cast<float*>(bufB.mapped);
        float* C = reinterpret_cast<float*>(bufC.mapped);

        for (size_t i = 0; i < size_t(M) * K; ++i) A[i] = dist(rng);
        for (size_t i = 0; i < size_t(K) * N; ++i) B[i] = dist(rng);
        std::memset(C, 0, bytesC);

        // =========================================================================
        // (6) Descriptor：把资源“绑定”给 shader
        //
        // Vulkan 的绑定模型比 OpenCL 更“工程化”：
        // - DescriptorSetLayout：定义 shader 需要哪些资源（binding、类型、数量、可见 stage）
        // - DescriptorSet：某次执行用到的“具体资源实例”（具体哪个 VkBuffer/VkImage）
        //
        // 这份 shader 需要三个 storage buffer：
        //   set=0 binding=0: A
        //   set=0 binding=1: B
        //   set=0 binding=2: C
        // =========================================================================
        VkDescriptorSetLayoutBinding b0{};
        b0.binding = 0;
        b0.descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        b0.descriptorCount = 1;
        b0.stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;

        VkDescriptorSetLayoutBinding b1 = b0; b1.binding = 1;
        VkDescriptorSetLayoutBinding b2 = b0; b2.binding = 2;

        VkDescriptorSetLayoutBinding bindings[3] = {b0, b1, b2};

        VkDescriptorSetLayoutCreateInfo dsci{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
        dsci.bindingCount = 3;
        dsci.pBindings = bindings;

        VkDescriptorSetLayout dsl = VK_NULL_HANDLE;
        VK_CHECK(vkCreateDescriptorSetLayout(device, &dsci, nullptr, &dsl),
                 "vkCreateDescriptorSetLayout failed");

        // =========================================================================
        // (7) PipelineLayout + PushConstants
        //
        // PipelineLayout = DescriptorSetLayouts + PushConstantRanges
        //
        // “layout”在 Vulkan 里非常重要：它把 shader 可见的资源/常量接口固定下来。
        //
        // PushConstants 非常适合传矩阵尺寸（M,K,N）这类小参数；
        // 你也可以改成 UBO，但没必要。
        // =========================================================================
        VkPushConstantRange pcr{};
        pcr.stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
        pcr.offset = 0;
        pcr.size = sizeof(PushConsts);

        VkPipelineLayoutCreateInfo plci{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
        plci.setLayoutCount = 1;
        plci.pSetLayouts = &dsl;
        plci.pushConstantRangeCount = 1;


        plci.pPushConstantRanges = &pcr;

        VkPipelineLayout pipelineLayout = VK_NULL_HANDLE;
        VK_CHECK(vkCreatePipelineLayout(device, &plci, nullptr, &pipelineLayout),
                 "vkCreatePipelineLayout failed");

        // =========================================================================
        // (8) Compute Pipeline
        //
        // Vulkan 的 pipeline 本质是：
        // - shader module（SPIR-V）
        // - pipeline layout（资源接口）
        // - （graphics pipeline 还会多很多 fixed-function state）
        //
        // 注意：Vulkan 不支持“直接传 GLSL”，必须传 SPIR-V。
        // 你的 CMake 已经自动 glslc matmul.comp -> matmul.comp.spv。
        // =========================================================================
        auto spv = readFile("matmul.comp.spv");

        VkShaderModuleCreateInfo smci{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
        smci.codeSize = spv.size();
        smci.pCode = reinterpret_cast<const uint32_t*>(spv.data());

        VkShaderModule shaderModule = VK_NULL_HANDLE;
        VK_CHECK(vkCreateShaderModule(device, &smci, nullptr, &shaderModule),
                 "vkCreateShaderModule failed");

        VkPipelineShaderStageCreateInfo stage{VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO};
        stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
        stage.module = shaderModule;
        stage.pName = "main";

        VkComputePipelineCreateInfo cp{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};
        cp.stage = stage;
        cp.layout = pipelineLayout;

        VkPipeline pipeline = VK_NULL_HANDLE;
        VK_CHECK(vkCreateComputePipelines(device, VK_NULL_HANDLE, 1, &cp, nullptr, &pipeline),
                 "vkCreateComputePipelines failed");

        // =========================================================================
        // (9) DescriptorPool + DescriptorSet + 更新绑定
        //
        // Vulkan 里 descriptor set 不是随便 new 的：
        // - 你要先创建 descriptor pool（类似“分配器”）
        // - 再从 pool 分配 descriptor set
        // - 再用 vkUpdateDescriptorSets 把 buffer/image 写进去
        //
        // 真实工程里通常会有一套 descriptor 管理系统（per-frame/per-pass）。
        // =========================================================================
        VkDescriptorPoolSize poolSize{};
        poolSize.type = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        poolSize.descriptorCount = 3;

        VkDescriptorPoolCreateInfo dpci{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};
        dpci.maxSets = 1;
        dpci.poolSizeCount = 1;
        dpci.pPoolSizes = &poolSize;

        VkDescriptorPool descPool = VK_NULL_HANDLE;
        VK_CHECK(vkCreateDescriptorPool(device, &dpci, nullptr, &descPool),
                 "vkCreateDescriptorPool failed");

        VkDescriptorSetAllocateInfo dsai{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
        dsai.descriptorPool = descPool;
        dsai.descriptorSetCount = 1;
        dsai.pSetLayouts = &dsl;

        VkDescriptorSet dset = VK_NULL_HANDLE;
        VK_CHECK(vkAllocateDescriptorSets(device, &dsai, &dset),
                 "vkAllocateDescriptorSets failed");

        VkDescriptorBufferInfo infoA{bufA.buf, 0, bytesA};
        VkDescriptorBufferInfo infoB{bufB.buf, 0, bytesB};
        VkDescriptorBufferInfo infoC{bufC.buf, 0, bytesC};

        VkWriteDescriptorSet w[3]{};
        for (int i = 0; i < 3; ++i) w[i].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;

        w[0].dstSet = dset; w[0].dstBinding = 0;
        w[0].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        w[0].descriptorCount = 1; w[0].pBufferInfo = &infoA;

        w[1].dstSet = dset; w[1].dstBinding = 1;
        w[1].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        w[1].descriptorCount = 1; w[1].pBufferInfo = &infoB;

        w[2].dstSet = dset; w[2].dstBinding = 2;
        w[2].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        w[2].descriptorCount = 1; w[2].pBufferInfo = &infoC;

        vkUpdateDescriptorSets(device, 3, w, 0, nullptr);

        // =========================================================================
        // (10) GPU timestamp query（可选）
        // =========================================================================
        VkQueryPool queryPool = VK_NULL_HANDLE;
        if (supportsTimestamps) {
            VkQueryPoolCreateInfo qpci{VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO};
            qpci.queryType = VK_QUERY_TYPE_TIMESTAMP;
            qpci.queryCount = 2; // start/end
            VK_CHECK(vkCreateQueryPool(device, &qpci, nullptr, &queryPool), "vkCreateQueryPool failed");
        }

        // =========================================================================
        // (10) 录制 CommandBuffer：bind + push constants + dispatch + barrier
        //
        // 关键概念：dispatch 是异步的，你只是把命令录到 cmd 里。
        //
        // dispatch 维度：
        // - gl_WorkGroupSize（shader 里 local_size_x/y/z）
        // - vkCmdDispatch(gx, gy, gz) 传的是“workgroup 的数量”
        // - GlobalInvocationID = workgroupID * localSize + localInvocationID
        //
        // 我们 shader local_size = 16x16，计算 C(MxN) 的每个元素：
        // - x 对应 col（0..N-1）
        // - y 对应 row（0..M-1）
        // 所以 gx=ceil(N/16)，gy=ceil(M/16)
        //
        // Barrier 的意义：
        // - fence 解决“GPU 完成”的时间点；
        // - barrier 解决“写入对后续阶段可见/顺序正确”的问题。
        // 这里把 compute shader 对 bufC 的写入，变成对 host 读取可见：
        //   srcStage: COMPUTE_SHADER
        //   dstStage: HOST
        //   srcAccess: SHADER_WRITE
        //   dstAccess: HOST_READ
        // =========================================================================
        VkCommandBufferBeginInfo cbbi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
        VK_CHECK(vkBeginCommandBuffer(cmd, &cbbi), "vkBeginCommandBuffer failed");

        if (supportsTimestamps) {
            vkCmdResetQueryPool(cmd, queryPool, 0, 2);
            // start timestamp：在 compute 阶段记录“前”
            vkCmdWriteTimestamp(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, queryPool, 0);
        }

        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipeline);
        vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipelineLayout, 0, 1, &dset, 0, nullptr);

        PushConsts pcData{M, K, N};
        vkCmdPushConstants(cmd, pipelineLayout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(PushConsts), &pcData);

        auto ceilDiv = [](uint32_t a, uint32_t b) { return (a + b - 1) / b; };
        uint32_t gx = ceilDiv(N, 16);
        uint32_t gy = ceilDiv(M, 16);
        vkCmdDispatch(cmd, gx, gy, 1);

        if (supportsTimestamps) {
            // end timestamp：同样在 compute 阶段记录“后”（确保 dispatch 的 compute 工作完成）
            vkCmdWriteTimestamp(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, queryPool, 1);
        }

        // 让 shader 写 bufC 对 host 读可见
        VkBufferMemoryBarrier bmb{VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER};
        bmb.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
        bmb.dstAccessMask = VK_ACCESS_HOST_READ_BIT;
        bmb.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        bmb.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        bmb.buffer = bufC.buf;
        bmb.offset = 0;
        bmb.size = bytesC;

        vkCmdPipelineBarrier(
            cmd,
            VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
            VK_PIPELINE_STAGE_HOST_BIT,
            0,
            0, nullptr,
            1, &bmb,
            0, nullptr
        );

        VK_CHECK(vkEndCommandBuffer(cmd), "vkEndCommandBuffer failed");

        // =========================================================================
        // (11) 提交到 queue + fence 等待
        //
        // Fence 是 CPU 侧同步原语：让 CPU 等 GPU 执行完本次提交。
        // - vkQueueSubmit 提交
        // - vkWaitForFences 等待
        //
        // 真实渲染/计算循环里通常会用：
        // - semaphore：GPU-GPU 同步（例如 compute 完成 -> graphics 等待）
        // - fence：CPU 等 GPU（例如回收 per-frame 资源）
        // =========================================================================
        VkFenceCreateInfo fci{VK_STRUCTURE_TYPE_FENCE_CREATE_INFO};
        VkFence fence = VK_NULL_HANDLE;
        VK_CHECK(vkCreateFence(device, &fci, nullptr, &fence), "vkCreateFence failed");

        VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO};
        si.commandBufferCount = 1;
        si.pCommandBuffers = &cmd;

        auto tSubmit0 = std::chrono::high_resolution_clock::now();
        VK_CHECK(vkQueueSubmit(queue, 1, &si, fence), "vkQueueSubmit failed");
        VK_CHECK(vkWaitForFences(device, 1, &fence, VK_TRUE, UINT64_MAX), "vkWaitForFences failed");
        auto tSubmit1 = std::chrono::high_resolution_clock::now();

        double gpuWallMs = std::chrono::duration<double, std::milli>(tSubmit1 - tSubmit0).count();

        // 读 timestamp（若支持）
        double gpuTimestampMs = -1.0;
        if (supportsTimestamps) {
            uint64_t ts[2] = {0, 0};
            VkResult qr = vkGetQueryPoolResults(
                device, queryPool,
                0, 2,
                sizeof(ts), ts,
                sizeof(uint64_t),
                VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT
            );
            VK_CHECK(qr, "vkGetQueryPoolResults failed");

            // timestampPeriod 单位：ns/tick
            // elapsed_ns = (ts1 - ts0) * period
            double elapsedNs = double(ts[1] - ts[0]) * double(props.limits.timestampPeriod);
            gpuTimestampMs = elapsedNs / 1e6;
        }

        // =========================================================================
        // (12) CPU 参考计算 + 误差对比
        //
        // 注意浮点误差：GPU 与 CPU 的 FMA/舍入可能略有差别。
        // 但这个简单 matmul 一般误差会非常小。
        // =========================================================================
        std::vector<float> cpuC(size_t(M) * N);

        auto tCpu0 = std::chrono::high_resolution_clock::now();
        cpuMatMul(A, B, cpuC.data(), M, K, N);
        auto tCpu1 = std::chrono::high_resolution_clock::now();
        double cpuMs = std::chrono::duration<double, std::milli>(tCpu1 - tCpu0).count();

        // compare

        float maxAbsErr = 0.f;
        float maxRelErr = 0.f;
        for (size_t i = 0; i < size_t(M) * N; ++i) {
            float gpu = C[i];
            float ref = cpuC[i];
            float absErr = std::fabs(gpu - ref);
            float relErr = absErr / (std::fabs(ref) + 1e-6f);
            maxAbsErr = std::max(maxAbsErr, absErr);
            maxRelErr = std::max(maxRelErr, relErr);
        }

        std::cout << "MatMul M=" << M << " K=" << K << " N=" << N << "\n";
        std::cout << "Max abs error: " << maxAbsErr << "\n";
        std::cout << "Max rel error: " << maxRelErr << "\n";
        std::cout << "Sample C[0]: gpu=" << C[0] << " cpu=" << cpuC[0] << "\n";

        std::cout << "CPU time (reference): " << cpuMs << " ms\n";
        std::cout << "GPU time (submit->fence wall): " << gpuWallMs << " ms\n";
        if (supportsTimestamps) {
            std::cout << "GPU time (timestamps, compute stage): " << gpuTimestampMs << " ms\n";
        } else {
            std::cout << "GPU timestamps not supported -> skipped timestamp timing.\n";
        }


        // =========================================================================
        // (13) 清理资源（Vulkan 里资源生命周期你要负责）
        //
        // 规则：谁创建谁销毁，销毁顺序通常“先用的后销毁”，避免依赖悬空。
        // demo 简化：我们已经 wait fence，GPU 不再使用资源，安全销毁。
        // =========================================================================
        vkDestroyFence(device, fence, nullptr);

        if (queryPool) vkDestroyQueryPool(device, queryPool, nullptr);

        vkDestroyDescriptorPool(device, descPool, nullptr);
        vkDestroyPipeline(device, pipeline, nullptr);
        vkDestroyShaderModule(device, shaderModule, nullptr);
        vkDestroyPipelineLayout(device, pipelineLayout, nullptr);
        vkDestroyDescriptorSetLayout(device, dsl, nullptr);

        destroyBuffer(device, bufA);
        destroyBuffer(device, bufB);
        destroyBuffer(device, bufC);

        vkDestroyCommandPool(device, cmdPool, nullptr);
        vkDestroyDevice(device, nullptr);
        if (enableValidation && hasDebugUtils && messenger != VK_NULL_HANDLE) {
            DestroyDebugUtilsMessengerEXT(instance, messenger, nullptr);
        }
        vkDestroyInstance(instance, nullptr);

        return 0;
    } catch (const std::exception& e) {
        std::cerr << "Fatal: " << e.what() << "\n";
        return 1;
    }
}
