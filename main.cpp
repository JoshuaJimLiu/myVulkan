// main.cpp
// =====================================================================================
// Vulkan Compute MLP Training Demo (vk::raii + Vulkan-Hpp, tutorial-level comments)
//
// 目标：
//  - 用 Vulkan Compute 跑一个可训练的 MLP（forward + MSE + backward + SGD）
//  - 全程 vk::raii（RAII）管理 Vulkan 对象生命周期
//  - 通过 CPU 参考实现对比 GPU 的梯度/输出，便于查错
//
// 说明：
//  - 这份 demo 为了“更容易理解/更容易查错”，把所有 buffer 都放在 HOST_VISIBLE|HOST_COHERENT 内存里。
//    这不是高性能最佳实践，但非常适合学习 Vulkan Compute 的核心：
//      资源创建/绑定、descriptor、command buffer 录制、同步与可见性、生命周期。
//  - 真正工程化追求性能时，一般会把大部分数据放在 DEVICE_LOCAL，并用 staging buffer 上传/读回。
// =====================================================================================

#include <vulkan/vulkan.hpp>
#include <vulkan/vulkan_raii.hpp>

// -------------------------------------------------------------------------------------
// Vulkan-Hpp 动态分发（Dynamic Dispatcher）说明
// -------------------------------------------------------------------------------------
// Vulkan-Hpp 里 API 调用有两种主要路线：
//  1) 静态分发（默认）：直接链接/解析 vkCreateInstance 等符号。
//  2) 动态分发（本 demo 选用）：通过函数指针表（dispatch loader）调用 Vulkan API。
//     好处：跨平台/更显式，能清晰看到“创建 instance/device 后，需要 init dispatcher”的过程。
//     代价：需要在不同阶段 init 三次：
//        - init(vkGetInstanceProcAddr)  : 装载全局函数（无 instance/device 也能用的那部分）
//        - init(instance)              : 装载 instance 级函数
//        - init(device)                : 装载 device 级函数
//
// VULKAN_HPP_DEFAULT_DISPATCH_LOADER_DYNAMIC_STORAGE
//  - 这看起来像个“无参宏”，本质是：展开定义一个全局默认 dispatcher 的存储对象。
//  - 它必须在某个 .cpp 中出现一次（通常只放在 main.cpp / 一个编译单元里）。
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
  vkCmdBindDescriptorSets / vkCmdPushConstants / vkCmdDispatch / vkCmdPipelineBarrier / vkCmdWriteTimestamp / vkEndCommandBuffer
  都会被提示 “command buffer not in recording” 或 “invalid state”
表面像“主循环坏了”，本质是“引用对象（descriptor set）被你弄失效了”。

【工程化推荐修法（最标准/最稳的方式）】
  - 预分配固定的 descriptor sets（例如 ping-pong 需要 2~3 套）
  - 循环/训练 step 内只做 bind，不做 update/free/reset pool
  - 如果需要 ping-pong，把“不同输入/输出组合”做成不同 descriptor set，初始化阶段写死。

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
// 0) 工具：读 SPIR-V（优先 cwd，其次 exe 目录）
// =====================================================================================
// Vulkan 不接受 “源码级 GLSL/HLSL”，shader module 的输入是 SPIR-V 字节码。
// 工程上通常通过 glslc 把 .comp 编译成 .spv，并在构建时 copy 到可执行文件旁边。
// 这里做了“更不容易踩坑”的查找策略：
//   1) 先在当前工作目录（cwd）找
//   2) 若失败，再用 argv[0] 推断 exe 目录，从 exe 旁边找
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
// validation layer / debug utils 都是 “Instance 级”能力：
//   - 是否启用 layer/extension 必须在创建 VkInstance 时决定。
//   - DebugUtilsMessengerEXT 也是 Instance 扩展对象，依赖 instance 存活。
// 使用 vk::raii 的好处：对象生命周期清晰，避免忘记销毁或销毁顺序错误。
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
// Vulkan 的显式内存管理是学习门槛之一：
//   - VkBuffer/VkImage 是“资源描述”
//   - VkDeviceMemory 才是“真实内存分配”
// 一般流程：CreateBuffer -> GetRequirements -> AllocateMemory(选 memoryType) -> BindMemory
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
// 为什么 demo 选 HOST_VISIBLE|HOST_COHERENT：
//   - CPU 能直接写入输入/读回输出，无需 staging buffer，学习和查错更快。
//   - 代价：性能通常不如 DEVICE_LOCAL（尤其离散显卡）。
//
// 重要：HOST_COHERENT != 自动同步
//   - coherent 只影响 flush/invalidate 是否需要显式调用
//   - 仍然需要 fence / pipeline barrier 来保证“GPU 写完、对 CPU 可见、对下一段 shader 可见”。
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
        // 1) 创建 VkBuffer（描述资源：大小、用途、sharing mode）
        buffer = vk::raii::Buffer(device, vk::BufferCreateInfo({}, sz, usage, vk::SharingMode::eExclusive));

        // 2) 查询内存需求（对齐、大小、可用 memoryTypeBits）
        vk::MemoryRequirements req = buffer.getMemoryRequirements();

        // 3) 选择 memoryTypeIndex（满足 typeBits 且满足属性需求）
        uint32_t memType = findMemoryTypeIndex(phys, req.memoryTypeBits, memProps);

        // 4) 分配 VkDeviceMemory
        memory = vk::raii::DeviceMemory(device, vk::MemoryAllocateInfo(req.size, memType));

        // 5) Bind：把 buffer 和 memory 绑定在一起
        buffer.bindMemory(*memory, 0);

        // 6) 如果可见，则 map 出 CPU 指针（注意：mapped 的有效期依赖 memory 的生命周期）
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
// 对应数学形式（便于对照 shader）：
//   A_0 = X
//   Z_l = A_l W_l + b_l
//   A_{l+1} = (l==L-1) ? Z_l : ReLU(Z_l)
//
//   loss = (1/N) * Σ (Y_i - T_i)^2 , N=B*DimOut
//   dY_i = 2/N * (Y_i - T_i)
//
//   dZ_l = dA_{l+1} ⊙ ReLU'(Z_l)（最后一层不乘）
//   db_l = Σ_b dZ_l
//   dW_l = A_l^T dZ_l
//   dA_l = dZ_l W_l^T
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

        // dZ：最后一层不乘 ReLU'，其他层按 A_out>0 作为 ReLU mask
        dZ[l].assign((uint64_t)B * outD, 0.f);
        for (uint32_t bb = 0; bb < B; ++bb) {
            uint64_t base = (uint64_t)bb * outD;
            for (uint32_t o = 0; o < outD; ++o) {
                float g = dA[l + 1][base + o];
                if (l != (int)L - 1) g *= (cache.A[l + 1][base + o] > 0.f) ? 1.f : 0.f;
                dZ[l][base + o] = g;
            }
        }

        // db：对 batch 维求和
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
// Push constants 是非常轻量的“参数通道”，但属于 pipeline layout ABI 的一部分：
//   - host 与 shader 侧必须在字段大小/顺序/对齐上严格一致
//   - 建议只用 uint32_t / float 等标量，避免结构体 padding 误伤
// push constant 总大小受设备限制（props.limits.maxPushConstantsSize）。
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
        // 这一步只装载“全局函数”（不需要 instance/device 的那部分）。
        // 后面创建 instance/device 后，还会分别 init 一次以装载对应级别函数。
        VULKAN_HPP_DEFAULT_DISPATCHER.init(::vkGetInstanceProcAddr);

        // -------------------- 网络配置（支持 1~5 hidden） --------------------
        uint32_t Batch        = argU32(argc, argv, "batch", 1024);
        uint32_t DimIn        = argU32(argc, argv, "in", 128);
        uint32_t DimOut       = argU32(argc, argv, "out", 16);
        uint32_t HiddenLayers = argU32(argc, argv, "hidden", 3);
        uint32_t HiddenDim    = argU32(argc, argv, "h", 64);
        uint32_t Steps        = argU32(argc, argv, "steps", 100);
        float lr              = argF32(argc, argv, "lr", 1e-3f);

        if (HiddenLayers < 1 || HiddenLayers > 5) throw std::runtime_error("hidden must be 1..5");

        // dims: [Din, H, H, ..., Dout]
        std::vector<uint32_t> dims;
        dims.push_back(DimIn);
        for (uint32_t i = 0; i < HiddenLayers; ++i) dims.push_back(HiddenDim);
        dims.push_back(DimOut);

        // L = 层数（线性层数量）= hiddenLayers + 1（最后一层输出层）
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
        // Instance 是 Vulkan 对象树的根：物理设备枚举、layer/extension 都在这里生效。
        vk::ApplicationInfo appInfo("vk_mlp_train_demo", 1, "NoEngine", 1, VK_API_VERSION_1_1);

        // Debug messenger 的创建信息会通过 pNext 链挂到 InstanceCreateInfo 上，
        // 这样 validation layer 在 instance 创建早期就能输出更多信息。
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

        // instance 创建后，init instance 级函数指针
        VULKAN_HPP_DEFAULT_DISPATCHER.init(*instance);

        vk::raii::DebugUtilsMessengerEXT messenger{nullptr};
        if (enableDebugUtils) messenger = vk::raii::DebugUtilsMessengerEXT(instance, dbgCI);

        // -------------------- pick physical device + compute queue family --------------------
        // Vulkan 的执行入口是 Queue。Queue 来自某个 QueueFamily。
        // QueueFamilyProperties 描述该 family 支持的能力：Graphics/Compute/Transfer 等。
        //
        // 策略：
        //  - 必须支持 Compute
        //  - 若有 compute-only（不带 graphics），优先选它（更容易“专用计算队列”的工程化分离）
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

        // timestampValidBits!=0 说明该队列支持 timestamp query
        bool supportsTimestamps = (chosenQFP.timestampValidBits != 0);
        std::cout << "supportsTimestamps: " << (supportsTimestamps ? "YES" : "NO")
                  << " timestampPeriod=" << props.limits.timestampPeriod << " ns/tick\n";

        // -------------------- device + queue --------------------
        // Logical Device：从 PhysicalDevice 上创建，决定启用哪些队列/特性/扩展。
        // 注意：vk::raii::Device 的构造参数是 vk::raii::PhysicalDevice（不是裸 vk::PhysicalDevice）。
        float prio = 1.0f;
        vk::DeviceQueueCreateInfo dqci({}, computeQF, 1, &prio);
        vk::DeviceCreateInfo dci({}, 1, &dqci);

        vk::raii::Device device(physR, dci);

        // device 创建后，init device 级函数指针
        VULKAN_HPP_DEFAULT_DISPATCHER.init(*device);

        // 获取队列句柄（裸 vk::Queue 是轻量 handle，不是 RAII）
        vk::Queue queue = device.getQueue(computeQF, 0);

        // -------------------- command pool + cmd buffer --------------------
        // CommandPool：用来分配 command buffer 的“分配器”。
        // 这里使用 eResetCommandBuffer：允许我们每 step reset command buffer 重新录制。
        vk::raii::CommandPool cmdPool(device, vk::CommandPoolCreateInfo(
            vk::CommandPoolCreateFlagBits::eResetCommandBuffer, computeQF));
        vk::raii::CommandBuffers cmdBuffers(device, vk::CommandBufferAllocateInfo(
            *cmdPool, vk::CommandBufferLevel::ePrimary, 1));
        vk::CommandBuffer cmd = *cmdBuffers.front();

        // -------------------- memory policy（教学/查错：全 HOST_VISIBLE） --------------------
        // 现实工程：通常 params/activations 放 DEVICE_LOCAL，使用 staging 上传/读回。
        // demo：全部 host visible，保证你能快速对比 CPU/GPU 与定位同步/descriptor 问题。
        vk::MemoryPropertyFlags hostMem =
            vk::MemoryPropertyFlagBits::eHostVisible | vk::MemoryPropertyFlagBits::eHostCoherent;

        auto bytes = [](uint64_t n) { return vk::DeviceSize(n * sizeof(float)); };
        auto ceilDiv = [](uint32_t a, uint32_t b) { return (a + b - 1) / b; };

        // =====================================================================================
        // 资源规划：
        //   Activations: A[0..L]  (A[0]=input, A[L]=output)
        //   Weights/Bias: W[0..L-1], b[0..L-1]
        //   Gradients:
        //     dA[0..L]（dA[L] = dY from MSE）
        //     dW[0..L-1], db[0..L-1]
        //   Targets: T (same shape as A[L])
        //   Loss terms: lossTerm (N elems), and reduce buffers (multi-pass)
        //
        // 为什么把 A/dA 也做成数组：
        //   - forward/backward 都需要按层读写
        //   - 结构上接近深度学习框架的“activation tape”
        // =====================================================================================
        std::vector<MappedBuffer> A;  A.reserve(L + 1);
        std::vector<MappedBuffer> dA; dA.reserve(L + 1);
        std::vector<MappedBuffer> W;  W.reserve(L);
        std::vector<MappedBuffer> b;  b.reserve(L);
        std::vector<MappedBuffer> dW; dW.reserve(L);
        std::vector<MappedBuffer> db; db.reserve(L);

        // A[0] + dA[0]
        A.emplace_back(device, phys, bytes((uint64_t)Batch * dims[0]), vk::BufferUsageFlagBits::eStorageBuffer, hostMem);
        dA.emplace_back(device, phys, bytes((uint64_t)Batch * dims[0]), vk::BufferUsageFlagBits::eStorageBuffer, hostMem);

        // A[1..L] + dA[1..L]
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
        // 简化策略：准备两块足够大（Nloss）当 ping-pong，牺牲一点内存换取代码稳定与清晰。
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
        // Descriptor / Pipeline 结构总览（Compute 管线骨架）
        // =====================================================================================
        //
        // 1) DescriptorSetLayout（DSL）
        //    - 描述 shader 在某个 set 上有哪些 binding：类型/数量/可见 stage
        //    - 相当于“shader 参数接口/签名”
        //
        // 2) PipelineLayout（PL）
        //    - 由 1 个或多个 DSL + push constant range 组成
        //    - pipeline layout = shader ABI（资源绑定 + push constants 的固定契约）
        //
        // 3) Pipeline（ComputePipeline）
        //    - 由 ShaderModule(SPIR-V) + PipelineLayout 组成
        //    - pipeline 是“可执行对象”
        //
        // 4) DescriptorSet（DS）
        //    - 从 DescriptorPool 分配（pool 类似 allocator）
        //    - updateDescriptorSets 把具体 buffer/image 写进 binding
        //    - command buffer 里 bindDescriptorSets 让 shader 在 dispatch 时读到它们
        //
        // 5) 生命周期（今天的大坑）
        //    - CommandBuffer 一旦录制引用了某 DS，在其可能被执行期间：
        //        不要 update/free/destroy 该 DS（除非启用 UPDATE_AFTER_BIND 完整链）
        //    - 工程化：初始化阶段预创建全部 DS；循环里只 bind，不 update/free。
        // =====================================================================================

        // =====================================================================================
        // 我们会为不同 shaders 准备不同 DSL（因为 binding 个数/含义不同）。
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
        // =====================================================================================
        // vk::raii::DescriptorSet 的析构往往会调用 vkFreeDescriptorSets。
        // 因此 DescriptorPool 必须带 VK_DESCRIPTOR_POOL_CREATE_FREE_DESCRIPTOR_SET_BIT，
        // 否则单独 free descriptor set 是非法的（只能整体 destroy pool）。
        //
        // 工程化建议（尤其学习阶段）：
        //   - pool 开启 eFreeDescriptorSet：更不容易被 RAII 行为“背刺”
        //   - 初始化阶段一次性分配所有 DS，循环里只 bind
        uint32_t maxSets = L + 1 + 16 + 3 * L + 2 * L;
        uint32_t maxDesc = 4 * maxSets;

        vk::DescriptorPoolSize ps(vk::DescriptorType::eStorageBuffer, maxDesc);
        vk::raii::DescriptorPool descPool(device,
            vk::DescriptorPoolCreateInfo(vk::DescriptorPoolCreateFlagBits::eFreeDescriptorSet, maxSets, 1, &ps));

        // =====================================================================================
        // Pipeline 创建（每个 shader 一个 pipeline）：
        // =====================================================================================
        // - pipeline layout 固化了：descriptor set layout + push constants（ABI）
        // - pipeline 由：shader module + pipeline layout 组成
        // 为了阅读清晰，这里每个 shader 一个 pipeline（对象数多一点，但结构直观）
        auto makePipeline = [&](const char* spvName, vk::raii::DescriptorSetLayout const& dsl, uint32_t pushSize) {
            vk::PushConstantRange pcr(vk::ShaderStageFlagBits::eCompute, 0, pushSize);
            vk::raii::PipelineLayout pl(device, vk::PipelineLayoutCreateInfo({}, 1, &(*dsl), pushSize ? 1u : 0u, pushSize ? &pcr : nullptr));

            // ShaderModule 输入必须是 SPIR-V 字节码
            auto spv = readSpvWithFallback(argc, argv, spvName);
            vk::raii::ShaderModule sm(device, vk::ShaderModuleCreateInfo({}, spv.size(), (const uint32_t*)spv.data()));

            vk::PipelineShaderStageCreateInfo stage({}, vk::ShaderStageFlagBits::eCompute, *sm, "main");
            vk::ComputePipelineCreateInfo cpci({}, stage, *pl);

            // device.createComputePipeline 返回 vk::raii::Pipeline（RAII 自动销毁）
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
        // 预创建 descriptor sets（避免循环内 alloc/free/update）：
        // =====================================================================================
        // 关键点（避免 RAII 坑）：
        //   不要写： auto s = vk::raii::DescriptorSets(...)[0];
        //   因为临时容器会立刻析构，导致 set 被自动 free。
        //
        // 我们这里：
        //   1) 先创建 vk::raii::DescriptorSets sets(...)（有名字的局部变量）
        //   2) 然后把 sets.front() move 出去
        // 前提：pool 需要 eFreeDescriptorSet（上面已经开了）
        auto allocSet = [&](vk::raii::DescriptorSetLayout const& dsl) {
            vk::raii::DescriptorSets sets(device, vk::DescriptorSetAllocateInfo(*descPool, 1, &(*dsl)));
            return std::move(sets.front());
        };
        auto writeBuf = [&](vk::DescriptorSet set, uint32_t binding, vk::Buffer buf, vk::DeviceSize sz) {
            vk::DescriptorBufferInfo bi(buf, 0, sz);
            vk::WriteDescriptorSet w(set, binding, 0, 1, vk::DescriptorType::eStorageBuffer, nullptr, &bi);
            device.updateDescriptorSets(w, {});
        };

        // forward sets per layer: X=A[l], W[l], b[l], Y=A[l+1]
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
        // Reduce descriptor sets（固定 3 套组合，循环复用）：
        // =====================================================================================
        // reduce_sum 只有两个 binding：In / Out。
        // reduce 的 in/out 组合只有三种：
        //   1) lossTerm -> reduceA
        //   2) reduceA  -> reduceB
        //   3) reduceB  -> reduceA
        //
        // 这样 runOneStep 里只 bind，不 alloc/free/update descriptor，避免 descriptor 生命周期炸裂。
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

        // Timestamp query（可选）：
        // - timestamp 是 GPU 侧时间戳（对比 CPU wall time 更准确反映 GPU 工作本身）
        // - 需队列支持 timestampValidBits
        vk::raii::QueryPool queryPool{nullptr};
        if (supportsTimestamps) queryPool = vk::raii::QueryPool(device, vk::QueryPoolCreateInfo({}, vk::QueryType::eTimestamp, 2, {}));

        // =====================================================================================
        // 训练 loop：每 step 录制一次命令并执行（为了读起来清楚，先不做 persistent cmd）
        // =====================================================================================
        auto runOneStep = [&](uint32_t stepIndex) -> float {
            // 清零中间输出/梯度（简化：每 step 都从零开始）
            // 注意：这要求 shader 端是 += 还是 = 写法与你的清零逻辑一致（否则会累积）
            for (uint32_t l = 1; l <= L; ++l) std::memset(A[l].mapped, 0, (size_t)A[l].size);
            for (uint32_t l = 0; l <= L; ++l) std::memset(dA[l].mapped, 0, (size_t)dA[l].size);
            for (uint32_t l = 0; l < L; ++l) {
                std::memset(dW[l].mapped, 0, (size_t)dW[l].size);
                std::memset(db[l].mapped, 0, (size_t)db[l].size);
            }
            std::memset(lossTerm.mapped, 0, (size_t)lossTerm.size);
            std::memset(reduceA.mapped, 0, (size_t)reduceA.size);
            std::memset(reduceB.mapped, 0, (size_t)reduceB.size);

            // ---------------- CommandBuffer 状态机（核心理解点） ----------------
            // reset()  : 回到 initial 状态，可再次 begin()
            // begin()  : 进入 recording，后续的 cmd.xxx() 都是在“写脚本”
            // end()    : 结束录制，变为 executable，可提交到 queue
            cmd.reset({});
            cmd.begin(vk::CommandBufferBeginInfo{});

            if (supportsTimestamps) {
                cmd.resetQueryPool(*queryPool, 0, 2);
                cmd.writeTimestamp(vk::PipelineStageFlagBits::eComputeShader, *queryPool, 0);
            }

            // ---------------- forward ----------------
            // forward 每层：Y = (UseRelu?ReLU) (X*W + b)
            // 并行：通常 (batch, outDim) 是输出网格
            cmd.bindPipeline(vk::PipelineBindPoint::eCompute, *P_forward.pipe);

            for (uint32_t l = 0; l < L; ++l) {
                uint32_t inD = dims[l], outD = dims[l+1];
                uint32_t useRelu = (l == L - 1) ? 0u : 1u;

                // bindDescriptorSets：把这一层 forward 的 X/W/b/Y 具体资源绑定给 shader
                cmd.bindDescriptorSets(vk::PipelineBindPoint::eCompute, *P_forward.pl, 0, {*setForward[l]}, {});

                // push constants：传这一层的维度等小参数
                PCForward pc{Batch, inD, outD, useRelu};
                cmd.pushConstants(*P_forward.pl, vk::ShaderStageFlagBits::eCompute, 0, sizeof(pc), &pc);

                // local_size_x=32; x covers outD, y covers Batch
                cmd.dispatch(ceilDiv(outD, 32), Batch, 1);

                // 层间依赖 barrier（A[l+1] 写 -> 下一层读）
                // Vulkan 不会自动推断你对 buffer 的 RAW 依赖；必须显式声明：
                //   src: ComputeShader 写（ShaderWrite）
                //   dst: ComputeShader 读（ShaderRead）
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
            // mse_prepare.comp：读 Y 与 Target，写出：
            //   1) dA[L] = dY（MSE 对输出的梯度）
            //   2) lossTerm[i] = (Y[i]-T[i])^2（为 reduce 做准备）
            cmd.bindPipeline(vk::PipelineBindPoint::eCompute, *P_mse.pipe);
            cmd.bindDescriptorSets(vk::PipelineBindPoint::eCompute, *P_mse.pl, 0, {*setMSE}, {});
            {
                float scale = 2.0f / float((uint64_t)Batch * DimOut);
                PCMSE pc{Nloss, scale, 0, 0};
                cmd.pushConstants(*P_mse.pl, vk::ShaderStageFlagBits::eCompute, 0, sizeof(pc), &pc);
                cmd.dispatch(ceilDiv(Nloss, 256), 1, 1);
            }

            // barrier：lossTerm 写完 -> reduce 读；dA[L] 写完 -> backward 读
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
            // reduce_sum.comp 多轮归约，最终得到 sum(lossTerm)：
            //   groups = ceil(N / (2*256))（典型二路归约：每组处理 2*local_size）
            // 多轮 ping-pong：A <-> B，直到 curN==1
            cmd.bindPipeline(vk::PipelineBindPoint::eCompute, *P_reduce.pipe);

            uint32_t curN = Nloss;

            // inIsA 表示“下一轮输入”是否来自 reduceA
            bool inIsA = true;

            // 记录最终标量所在 buffer（reduceA 或 reduceB）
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
            // 每层 backward 三件事：
            //   1) db：对 batch 求和（每个 out neuron 一个输出）
            //   2) dW：A_in^T * dZ（这里按 (outDim, inDim) 二维并行）
            //   3) dA_in：dZ * W^T（按 (batch, inDim) 网格并行）
            //
            // UseReluMask：
            //   - 最后一层没有 ReLU，mask=0
            //   - 其他层需要乘 ReLU'(Z)。这里用 AOut>0 作为 mask（因为 AOut=ReLU(Z)）
            for (int l = (int)L - 1; l >= 0; --l) {
                uint32_t inD = dims[l], outD = dims[l+1];
                uint32_t useMask = (l == (int)L - 1) ? 0u : 1u;

                // --- db ---
                cmd.bindPipeline(vk::PipelineBindPoint::eCompute, *P_gdb.pipe);
                cmd.bindDescriptorSets(vk::PipelineBindPoint::eCompute, *P_gdb.pl, 0, {*setGDB[l]}, {});
                {
                    PCGradDB pc{Batch, outD, useMask, 0};
                    cmd.pushConstants(*P_gdb.pl, vk::ShaderStageFlagBits::eCompute, 0, sizeof(pc), &pc);
                    cmd.dispatch(outD, 1, 1); // one group per out neuron
                }

                // --- dW ---
                cmd.bindPipeline(vk::PipelineBindPoint::eCompute, *P_gdw.pipe);
                cmd.bindDescriptorSets(vk::PipelineBindPoint::eCompute, *P_gdw.pl, 0, {*setGDW[l]}, {});
                {
                    PCGradDW pc{Batch, inD, outD, useMask};
                    cmd.pushConstants(*P_gdw.pl, vk::ShaderStageFlagBits::eCompute, 0, sizeof(pc), &pc);
                    cmd.dispatch(outD, inD, 1); // group (o,i)
                }

                // --- dA_in ---
                cmd.bindPipeline(vk::PipelineBindPoint::eCompute, *P_gdin.pipe);
                cmd.bindDescriptorSets(vk::PipelineBindPoint::eCompute, *P_gdin.pl, 0, {*setGDIN[l]}, {});
                {
                    PCGradIn pc{Batch, inD, outD, useMask};
                    cmd.pushConstants(*P_gdin.pl, vk::ShaderStageFlagBits::eCompute, 0, sizeof(pc), &pc);
                    // local_size = 16x16 => dispatch in tiles
                    cmd.dispatch(ceilDiv(inD, 16), ceilDiv(Batch, 16), 1);
                }

                // barrier：dA[l] 写完 -> 下一层（更前一层）要读 dA[l] 作为 dOut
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
            // element-wise 更新：W -= lr*dW, b -= lr*db
            // 注意：这里 dW/db 是对 batch 求和的梯度（没有 /Batch），你可以：
            //   - 认为 lr 吸收了 batch scale
            //   - 或者在 shader 里再除以 Batch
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

            // ---------------- Host-read barriers（读回） ----------------
            // Fence 只保证“GPU 执行结束”，不等价于“写入对 host 可见”；
            // 因此显式声明：ComputeShader 写 -> Host 读
            std::array<vk::BufferMemoryBarrier, 3> hostBarriers = {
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

            // end：结束录制，command buffer 变为 executable
            cmd.end();

            // ---------------- submit + fence ----------------
            // vkQueueSubmit 是异步的：把“脚本”交给队列，不等 GPU 真跑完
            // waitForFences：CPU 等 GPU 完成（时间点同步）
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
        // CPU 对比（一次）：用当前参数做 CPU forward/backward（不更新），再与 step0 GPU 对比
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

        // =====================================================================================
        // 工程化改进方向（保持正确性前提下再谈性能/结构）
        // =====================================================================================
        // 1) 内存：把 W/b/activations 放 DEVICE_LOCAL，用 staging buffer 上传/读回。
        // 2) CommandBuffer：把“静态不变”的命令做成 persistent cmd，循环内只更新 push constants。
        // 3) Descriptor：按 step/frame 预分配 DS，循环里只 bind；需要 ping-pong 时预做多套 DS。
        // 4) 同步：减少 barrier 数量/合并 barrier，优化 stage/access mask（先正确，再优化）。
        // 5) 数值：可考虑 fp16/vectorized load，但会引入对齐与精度复杂度。
        // =====================================================================================

        return 0;
    } catch (const std::exception& e) {
        std::cerr << "Fatal: " << e.what() << "\n";
        return 1;
    }
}
