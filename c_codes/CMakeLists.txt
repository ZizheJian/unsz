cmake_minimum_required(VERSION 3.10)
project(unsz)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(BUILD_SHARED_LIBS OFF CACHE BOOL "Build shared libraries" FORCE)

# 优化标志。-ffp-contract=off不让编译器把a*b+c合并成FMA，和GPU上的-fmad=false一起保证两边的浮点结果逐位相同，见unsz_core/canonical_math.hpp
# -fno-math-errno让sqrt能向量化，不改变结果
set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -Wall -O3 -march=native -mavx2 -mfma -Wno-dangling-else")
set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -ffp-contract=off -fno-math-errno")

# 寻找/添加依赖库
add_subdirectory(third_party/zstd)
add_subdirectory(../third_party/parsers/c_codes parsers)
find_package(OpenMP REQUIRED)

# GPU版本：-DUNSZ_CUDA=ON时编译unsz_gpu里的kernel，链接进压缩器和解压器。-fmad=false不让编译器合并乘加，保证GPU和CPU的浮点结果逐位相同
option(UNSZ_CUDA "Build the GPU kernels" OFF)
if(UNSZ_CUDA)
    if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
        set(CMAKE_CUDA_ARCHITECTURES 80)
    endif()
    enable_language(CUDA)
    find_package(CUDAToolkit REQUIRED)
    add_library(unsz_gpu STATIC unsz_gpu/spatial_preprocessing_gpu.cu)
    set_target_properties(unsz_gpu PROPERTIES CUDA_STANDARD 17 CUDA_STANDARD_REQUIRED ON)
    target_compile_options(unsz_gpu PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:-O3 -fmad=false -Xcompiler=-fopenmp>)
    target_link_libraries(unsz_gpu PUBLIC CUDA::cudart_static OpenMP::OpenMP_CXX)
    target_compile_definitions(unsz_gpu PUBLIC UNSZ_CUDA)
endif()

# 确定要构建的目标
set(CODE_NAME "" CACHE STRING "which target to build")
if(CODE_NAME STREQUAL "")
    message(FATAL_ERROR "Please provide -DCODE_NAME=<name>")
endif()
set(SRC_FILE "${CODE_NAME}.cpp")
if(NOT EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/${SRC_FILE}")
    message(FATAL_ERROR "Source file ${SRC_FILE} not found")
endif()

add_executable(${CODE_NAME} ${SRC_FILE})
if(CODE_NAME STREQUAL "s1_compress")
    target_sources(${CODE_NAME} PRIVATE compress_cli.cpp)
endif()
target_link_libraries(${CODE_NAME} PRIVATE libzstd_static parsers OpenMP::OpenMP_CXX)
if(UNSZ_CUDA)
    target_link_libraries(${CODE_NAME} PRIVATE unsz_gpu)
endif()
install(TARGETS ${CODE_NAME} DESTINATION bin)

# 构建压缩器时同时构建配套解压器，保证两端使用完全相同的头文件实现。
if(CODE_NAME STREQUAL "s1_compress")
    add_executable(s1_decompress s1_decompress.cpp)
    target_link_libraries(s1_decompress PRIVATE libzstd_static parsers OpenMP::OpenMP_CXX)
    if(UNSZ_CUDA)
        target_link_libraries(s1_decompress PRIVATE unsz_gpu)
    endif()
    install(TARGETS s1_decompress DESTINATION bin)
endif()
