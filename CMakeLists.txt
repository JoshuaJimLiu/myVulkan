cmake_minimum_required(VERSION 3.20)
project(vulkan_mm_train_demo LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

find_package(Vulkan REQUIRED)

add_executable(vulkan_mm_train_demo main.cpp)
target_link_libraries(vulkan_mm_train_demo PRIVATE Vulkan::Vulkan)

# 动态 dispatcher + Debug 时开 validation（你也可以改成手动开关）
target_compile_definitions(vulkan_mm_train_demo PRIVATE
        VULKAN_HPP_DISPATCH_LOADER_DYNAMIC=1
        $<$<CONFIG:Debug>:ENABLE_VULKAN_VALIDATION=1>
)

# -------- Shader build --------
find_program(GLSLC glslc HINTS
        "$ENV{VULKAN_SDK}/Bin"
        "$ENV{VULKAN_SDK}/Bin32"
)
if (NOT GLSLC)
    message(FATAL_ERROR "glslc not found. Install Vulkan SDK and ensure glslc is in PATH (or set VULKAN_SDK).")
endif()

set(SHADER_DIR ${CMAKE_CURRENT_SOURCE_DIR}/shaders)
set(SPV_DIR    ${CMAKE_CURRENT_BINARY_DIR}/spv)

file(MAKE_DIRECTORY ${SPV_DIR})

set(SHADERS
        mlp_forward.comp
        mse_prepare.comp
        reduce_sum.comp
        mlp_grad_input.comp
        mlp_grad_db.comp
        mlp_grad_dw.comp
        sgd_update_w.comp
        sgd_update_b.comp
)

set(SPV_OUTPUTS "")
foreach(S ${SHADERS})
    set(SRC ${SHADER_DIR}/${S})
    set(SPV ${SPV_DIR}/${S}.spv)

    add_custom_command(
            OUTPUT ${SPV}
            COMMAND ${GLSLC} -O ${SRC} -o ${SPV}
            DEPENDS ${SRC}
            COMMENT "Compiling shader: ${S}"
            VERBATIM
    )
    list(APPEND SPV_OUTPUTS ${SPV})
endforeach()

add_custom_target(shaders DEPENDS ${SPV_OUTPUTS})
add_dependencies(vulkan_mm_train_demo shaders)

# 拷贝所有 spv 到可执行文件目录（运行时直接按名字打开）
foreach(S ${SHADERS})
    add_custom_command(TARGET vulkan_mm_train_demo POST_BUILD
            COMMAND ${CMAKE_COMMAND} -E copy_if_different
            ${SPV_DIR}/${S}.spv
            $<TARGET_FILE_DIR:vulkan_mm_train_demo>/${S}.spv
    )
endforeach()
