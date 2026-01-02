cmake_minimum_required(VERSION 3.16)
project(vulkan_mm_demo LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

find_package(Vulkan REQUIRED)

# ---- Find glslc (from Vulkan SDK) ----
find_program(GLSLC_EXECUTABLE glslc
        HINTS
        "$ENV{VULKAN_SDK}/Bin"
        "$ENV{VULKAN_SDK}/Bin32"
)

if(NOT GLSLC_EXECUTABLE)
    message(FATAL_ERROR "glslc not found. Please install Vulkan SDK and make sure glslc is in PATH or VULKAN_SDK is set.")
endif()

# ---- Shader build rule ----
set(SHADER_SRC ${CMAKE_CURRENT_SOURCE_DIR}/shader/matmul.comp)
set(SHADER_SPV ${CMAKE_CURRENT_BINARY_DIR}/matmul.comp.spv)

add_custom_command(
        OUTPUT ${SHADER_SPV}
        COMMAND ${GLSLC_EXECUTABLE} -O ${SHADER_SRC} -o ${SHADER_SPV}
        DEPENDS ${SHADER_SRC}
        COMMENT "Compiling shader: matmul.comp -> matmul.comp.spv"
        VERBATIM
)

# Build shaders automatically when building default target
add_custom_target(shaders ALL DEPENDS ${SHADER_SPV})

# ---- Executable ----
add_executable(vulkan_mm_demo main.cpp)
target_link_libraries(vulkan_mm_demo PRIVATE Vulkan::Vulkan)

# Ensure shader is built before the executable (important for IDE builds)
add_dependencies(vulkan_mm_demo shaders)
