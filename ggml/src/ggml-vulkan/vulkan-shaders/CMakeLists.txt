cmake_minimum_required(VERSION 3.19)
project("vulkan-shaders-gen" C CXX)

set(TARGET vulkan-shaders-gen)
add_executable(${TARGET} vulkan-shaders-gen.cpp)
install(TARGETS ${TARGET} RUNTIME)
target_compile_features(${TARGET} PRIVATE cxx_std_17)
# retro delta: this is a standalone project, so ggml/src is not on the include
# path by default; the generator reads GGML_RETRO_DEQUANT_TYPES from there.
target_include_directories(${TARGET} PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/../..)
