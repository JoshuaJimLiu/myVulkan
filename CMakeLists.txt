cmake_minimum_required(VERSION 3.20)
project(vulkan_mm_demo LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

find_package(Vulkan REQUIRED)

add_executable(vulkan_mm_demo main.cpp)
target_link_libraries(vulkan_mm_demo PRIVATE Vulkan::Vulkan)

# Vulkan-Hpp 动态 dispatcher（推荐工程化写法）
target_compile_definitions(vulkan_mm_demo PRIVATE
        VULKAN_HPP_DISPATCH_LOADER_DYNAMIC=1
)

# Debug 才启用 validation（Release 默认不开）
target_compile_definitions(vulkan_mm_demo PRIVATE
        $<$<CONFIG:Debug>:ENABLE_VULKAN_VALIDATION=1>
)

# ---- shader build ----
find_program(GLSLC glslc HINTS
        "$ENV{VULKAN_SDK}/Bin"
        "$ENV{VULKAN_SDK}/Bin32"
)
if (NOT GLSLC)
    message(FATAL_ERROR "glslc not found. Install Vulkan SDK and ensure glslc is in PATH (or set VULKAN_SDK).")
endif()

set(SHADER_SRC ${CMAKE_CURRENT_SOURCE_DIR}/matmul.comp)
set(SHADER_SPV ${CMAKE_CURRENT_BINARY_DIR}/matmul.comp.spv)

add_custom_command(
        OUTPUT ${SHADER_SPV}
        COMMAND ${GLSLC} -O ${SHADER_SRC} -o ${SHADER_SPV}
        DEPENDS ${SHADER_SRC}
        COMMENT "Compiling shader: matmul.comp -> matmul.comp.spv"
)

add_custom_target(shaders DEPENDS ${SHADER_SPV})
add_dependencies(vulkan_mm_demo shaders)

# copy spv next to exe
add_custom_command(TARGET vulkan_mm_demo POST_BUILD
        COMMAND ${CMAKE_COMMAND} -E copy_if_different
        ${SHADER_SPV}
        $<TARGET_FILE_DIR:vulkan_mm_demo>/matmul.comp.spv
)
