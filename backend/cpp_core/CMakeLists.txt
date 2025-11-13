cmake_minimum_required(VERSION 3.15)

project(SynthEchoCore LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

# Define source files
set(CORE_SOURCES
    src/main.cpp
    src/synth_echo.cpp
    src/onnx_runtime_accelerator.cpp
    src/audio_processor.cpp
    src/language_processor.cpp
    src/speaker_encoder.cpp
)

# Define header directories
include_directories(include)
include_directories(src) # For onnx_runtime_accelerator.h, audio_processor.h, language_processor.h, speaker_encoder.h

# Find ONNX Runtime
find_package(ONNXRuntime CONFIG REQUIRED)
message(STATUS "Found ONNX Runtime: ${ONNXRuntime_INCLUDE_DIRS}")

# Find LibTorch (PyTorch C++ API)
find_package(Torch REQUIRED)
message(STATUS "Found Torch: ${TORCH_INCLUDE_DIRS}")

# CQC-001: Find and link libsamplerate
find_package(LibSamplerate REQUIRED)
message(STATUS "Found LibSamplerate: ${LIBSAMPLERATE_INCLUDE_DIRS}")

# CQC-002: Find and link libsndfile
find_package(Sndfile REQUIRED)
message(STATUS "Found Sndfile: ${SNDFILE_INCLUDE_DIRS}")

# CQC-003: Find and link espeak-ng
find_package(ESpeakNG REQUIRED)
message(STATUS "Found ESpeakNG: ${ESPEAKNG_INCLUDE_DIRS}")

# CQC-006: Find and link GTest for unit tests
find_package(GTest REQUIRED)
message(STATUS "Found GTest: ${GTEST_INCLUDE_DIRS}")

# STORY-307, STORY-910: Ensure CMakeLists.txt supports conditional compilation/linking for different hardware backends.
# Options to enable specific ONNX Runtime execution providers
option(SYNTHECHO_USE_CUDA "Enable CUDA execution provider for ONNX Runtime" OFF)
option(SYNTHECHO_USE_OPENVINO "Enable OpenVINO execution provider for ONNX Runtime" OFF)
option(SYNTHECHO_USE_TENSORRT "Enable TensorRT execution provider for ONNX Runtime" OFF) # STORY-308
option(SYNTHECHO_USE_DIRECTML "Enable DirectML execution provider for ONNX Runtime" OFF) # STORY-309
option(SYNTHECHO_USE_VULKAN "Enable Vulkan execution provider for ONNX Runtime" OFF)   # STORY-310
option(SYNTHECHO_USE_METAL "Enable Metal execution provider for ONNX Runtime" OFF)     # STORY-311
option(SYNTHECHO_USE_ROCM "Enable ROCm execution provider for ONNX Runtime" OFF)       # STORY-312
option(SYNTHECHO_USE_TVM "Enable TVM execution provider for ONNX Runtime" OFF)         # STORY-313

if(SYNTHECHO_USE_CUDA)
    find_package(CUDA REQUIRED)
    message(STATUS "Found CUDA: ${CUDA_TOOLKIT_ROOT_DIR}")
    add_compile_definitions(SYNTHECHO_ENABLE_CUDA_EP)
endif()

if(SYNTHECHO_USE_OPENVINO)
    find_package(OpenVINO REQUIRED)
    message(STATUS "Found OpenVINO: ${OpenVINO_INCLUDE_DIRS}")
    add_compile_definitions(SYNTHECHO_ENABLE_OPENVINO_EP)
    target_link_libraries(synth_echo_core PRIVATE ${OpenVINO_LIBRARIES})
endif()

if(SYNTHECHO_USE_TENSORRT)
    find_package(TensorRT REQUIRED)
    message(STATUS "Found TensorRT: ${TensorRT_INCLUDE_DIRS}")
    add_compile_definitions(SYNTHECHO_ENABLE_TENSORRT_EP)
    target_link_libraries(synth_echo_core PRIVATE nvinfer nvinfer_plugin)
endif()

if(SYNTHECHO_USE_DIRECTML)
    find_package(DirectML REQUIRED)
    message(STATUS "Found DirectML: ${DirectML_INCLUDE_DIRS}")
    add_compile_definitions(SYNTHECHO_ENABLE_DIRECTML_EP)
    target_link_libraries(synth_echo_core PRIVATE DirectML)
endif()

if(SYNTHECHO_USE_VULKAN)
    find_package(Vulkan REQUIRED)
    message(STATUS "Found Vulkan: ${Vulkan_INCLUDE_DIRS}")
    add_compile_definitions(SYNTHECHO_ENABLE_VULKAN_EP)
    target_link_libraries(synth_echo_core PRIVATE Vulkan::Vulkan)
endif()

if(SYNTHECHO_USE_METAL)
    # Metal is macOS/iOS specific. Requires Xcode/Metal SDK.
    if(APPLE)
        message(STATUS "Metal support enabled. This is macOS/iOS specific.")
        add_compile_definitions(SYNTHECHO_ENABLE_METAL_EP)
        # Metal is typically linked via framework on macOS
        target_link_libraries(synth_echo_core PRIVATE "-framework Metal" "-framework CoreGraphics")
    else()
        message(WARNING "Metal support requested but not on macOS. Skipping Metal linking.")
    endif()
endif()

if(SYNTHECHO_USE_ROCM)
    find_package(ROCM REQUIRED)
    message(STATUS "Found ROCm: ${ROCM_INCLUDE_DIRS}")
    add_compile_definitions(SYNTHECHO_ENABLE_ROCM_EP)
    target_link_libraries(synth_echo_core PRIVATE hip_hcc)
endif()

if(SYNTHECHO_USE_TVM)
    find_package(TVM REQUIRED)
    message(STATUS "Found TVM: ${TVM_INCLUDE_DIRS}")
    add_compile_definitions(SYNTHECHO_ENABLE_TVM_EP)
    target_link_libraries(synth_echo_core PRIVATE tvm_runtime)
endif()

# Add the executable
add_executable(synth_echo_core ${CORE_SOURCES})

# Link external libraries
target_link_libraries(synth_echo_core PRIVATE
    ONNXRuntime::onnxruntime
    ${TORCH_LIBRARIES}
    LibSamplerate::samplerate
    Sndfile::sndfile
    ESpeakNG::espeak-ng
)

# CQC-006: Add unit tests
enable_testing()
add_executable(synth_echo_tests tests/unit_tests.cpp)
target_link_libraries(synth_echo_tests PRIVATE
    synth_echo_core
    GTest::gtest_main
)
add_test(NAME SynthEchoUnitTests COMMAND synth_echo_tests)
