#include "onnx_runtime_accelerator.h"
#include <iostream>
#include <algorithm> // For std::find
#include <sstream>   // For parsing options
#include <stdexcept> // For std::stoi, std::stoul exceptions

namespace SynthEcho {

OnnxRuntimeAccelerator::OnnxRuntimeAccelerator()
    : env_(ORT_LOGGING_LEVEL_WARNING, "SynthEchoAI_ORT_Env") {
    // Default session options
    session_options_.SetIntraOpNumThreads(1);
    session_options_.SetGraphOptimizationLevel(GraphOptimizationLevel::ORT_ENABLE_EXTENDED);
}

bool OnnxRuntimeAccelerator::initialize(const HardwareConfig& config) {
    current_config_ = config;
    std::cout << "OnnxRuntimeAccelerator: Initializing with backend: " << HardwareConfig::backend_to_string(config.backend)
              << ", device_id: " << config.device_id << std::endl;

    // Get available providers to check if the requested one is supported
    std::vector<std::string> available_providers = Ort::GetAvailableProviders();

    switch (config.backend) {
        case AcceleratorBackend::CPU: {
            // CPU is always available and default, no explicit provider needed
            std::cout << "OnnxRuntimeAccelerator: Using CPU execution provider." << std::endl;
            break;
        }
        case AcceleratorBackend::CUDA: {
            if (std::find(available_providers.begin(), available_providers.end(), "CUDAExecutionProvider") != available_providers.end()) {
                OrtCUDAProviderOptions cuda_options{};
                cuda_options.device_id = config.device_id; // CQC-005: Use config.device_id as base

                // CQC-011: Apply CUDA options from config.backend_options
                for (const auto& pair : config.backend_options) {
                    if (pair.first == "cudnn_conv_algo_search") {
                        if (pair.second == "EXHAUSTIVE") cuda_options.cudnn_conv_algo_search = OrtCudnnConvAlgoSearchExhaustive;
                        else if (pair.second == "HEURISTIC") cuda_options.cudnn_conv_algo_search = OrtCudnnConvAlgoSearchHeuristic;
                        else if (pair.second == "DEFAULT") cuda_options.cudnn_conv_algo_search = OrtCudnnConvAlgoSearchDefault;
                    } else if (pair.first == "do_copy_in_default_stream") {
                        cuda_options.do_copy_in_default_stream = (pair.second == "1");
                    } else if (pair.first == "gpu_mem_limit") {
                        try { cuda_options.gpu_mem_limit = std::stoul(pair.second); }
                        catch (const std::exception& e) { std::cerr << "Warning: Failed to parse gpu_mem_limit: " << e.what() << std::endl; } // CQC-002
                    } else if (pair.first == "arena_extend_strategy") {
                        if (pair.second == "kNextPowerOfTwo") cuda_options.arena_extend_strategy = OrtArenaExtendStrategy::kNextPowerOfTwo;
                        else if (pair.second == "kSameAsRequested") cuda_options.arena_extend_strategy = OrtArenaExtendStrategy::kSameAsRequested;
                    } else if (pair.first == "tunable_op_enabled") {
                        cuda_options.tunable_op_enabled = (pair.second == "1");
                    } else if (pair.first == "tunable_op_max_tuning_duration_ms") {
                        try { cuda_options.tunable_op_max_tuning_duration_ms = std::stoi(pair.second); }
                        catch (const std::exception& e) { std::cerr << "Warning: Failed to parse tunable_op_max_tuning_duration_ms: " << e.what() << std::endl; } // CQC-002
                    } else if (pair.first == "tunable_op_tuning_enable_where_possible") {
                        cuda_options.tunable_op_tuning_enable_where_possible = (pair.second == "1");
                    }
                }
                session_options_.AppendExecutionProvider_CUDA(cuda_options);
                std::cout << "OnnxRuntimeAccelerator: Appended CUDA execution provider (device_id: " << cuda_options.device_id << ")." << std::endl; // CQC-005: Log actual device_id
            } else {
                std::cerr << "OnnxRuntimeAccelerator: CUDAExecutionProvider not available. Falling back to CPU." << std::endl;
                current_config_.backend = AcceleratorBackend::CPU; // Fallback
            }
            break;
        }
        case AcceleratorBackend::OpenVINO: {
            if (std::find(available_providers.begin(), available_providers.end(), "OpenVINOExecutionProvider") != available_providers.end()) {
                OrtOpenVINOProviderOptions ov_options{};
                // CQC-011: Apply OpenVINO options from config.backend_options
                for (const auto& pair : config.backend_options) {
                    if (pair.first == "device_type") {
                        ov_options.device_type = pair.second.c_str();
                    } else if (pair.first == "num_of_threads") {
                        try { ov_options.num_of_threads = std::stoi(pair.second); }
                        catch (const std::exception& e) { std::cerr << "Warning: Failed to parse num_of_threads: " << e.what() << std::endl; } // CQC-002
                    } else if (pair.first == "cache_dir") {
                        ov_options.cache_dir = pair.second.c_str();
                    } else if (pair.first == "enable_vpu_fast_compile") {
                        ov_options.enable_vpu_fast_compile = (pair.second == "1");
                    }
                }
                session_options_.AppendExecutionProvider_OpenVINO(ov_options);
                std::cout << "OnnxRuntimeAccelerator: Appended OpenVINO execution provider." << std::endl;
            } else {
                std::cerr << "OnnxRuntimeAccelerator: OpenVINOExecutionProvider not available. Falling back to CPU." << std::endl;
                current_config_.backend = AcceleratorBackend::CPU; // Fallback
            }
            break;
        }
        // STORY-308: Implement TensorRT execution provider
        case AcceleratorBackend::TensorRT: {
            if (std::find(available_providers.begin(), available_providers.end(), "TensorRTExecutionProvider") != available_providers.end()) {
                OrtTensorRTProviderOptions trt_options{};
                int trt_device_id = config.device_id; // CQC-005: Use config.device_id as base

                // Apply TensorRT options from config.backend_options
                for (const auto& pair : config.backend_options) {
                    if (pair.first == "device_id") { try { trt_device_id = std::stoi(pair.second); } catch (const std::exception& e) { std::cerr << "Warning: Failed to parse TensorRT device_id: " << e.what() << std::endl; } } // CQC-002, CQC-005
                    else if (pair.first == "fp16_enable") { trt_options.fp16_enable = (pair.second == "1"); }
                    else if (pair.first == "int8_enable") { trt_options.int8_enable = (pair.second == "1"); }
                    else if (pair.first == "int8_calibration_table_name") { trt_options.int8_calibration_table_name = pair.second.c_str(); }
                    else if (pair.first == "max_workspace_size") { try { trt_options.max_workspace_size = std::stoul(pair.second); } catch (const std::exception& e) { std::cerr << "Warning: Failed to parse TensorRT max_workspace_size: " << e.what() << std::endl; } } // CQC-002
                    else if (pair.first == "max_partition_iterations") { try { trt_options.max_partition_iterations = std::stoi(pair.second); } catch (const std::exception& e) { std::cerr << "Warning: Failed to parse TensorRT max_partition_iterations: " << e.what() << std::endl; } } // CQC-002
                    else if (pair.first == "min_subgraph_size") { try { trt_options.min_subgraph_size = std::stoi(pair.second); } catch (const std::exception& e) { std::cerr << "Warning: Failed to parse TensorRT min_subgraph_size: " << e.what() << std::endl; } } // CQC-002
                    else if (pair.first == "force_sequential_engine_build") { trt_options.force_sequential_engine_build = (pair.second == "1"); }
                }
                trt_options.device_id = trt_device_id; // CQC-005: Set the final device_id
                session_options_.AppendExecutionProvider_TensorRT(trt_options);
                std::cout << "OnnxRuntimeAccelerator: Appended TensorRT execution provider (device_id: " << trt_device_id << ")." << std::endl; // CQC-005: Log actual device_id
            } else {
                std::cerr << "OnnxRuntimeAccelerator: TensorRTExecutionProvider not available. Falling back to CPU." << std::endl;
                current_config_.backend = AcceleratorBackend::CPU; // Fallback
            }
            break;
        }
        // STORY-309: Implement DirectML execution provider
        case AcceleratorBackend::DirectML: {
            if (std::find(available_providers.begin(), available_providers.end(), "DmlExecutionProvider") != available_providers.end()) {
                OrtDirectMLProviderOptions dml_options{};
                dml_options.device_id = config.device_id;
                // Apply DirectML options from config.backend_options
                // CQC-005: DirectML uses config.device_id directly, no override from backend_options for device_id here.
                session_options_.AppendExecutionProvider_DML(dml_options);
                std::cout << "OnnxRuntimeAccelerator: Appended DirectML execution provider (device_id: " << dml_options.device_id << ")." << std::endl; // CQC-005: Log actual device_id
            } else {
                std::cerr << "OnnxRuntimeAccelerator: DmlExecutionProvider not available. Falling back to CPU." << std::endl;
                current_config_.backend = AcceleratorBackend::CPU; // Fallback
            }
            break;
        }
        // STORY-310: Implement Vulkan execution provider
        case AcceleratorBackend::Vulkan: {
            if (std::find(available_providers.begin(), available_providers.end(), "VulkanExecutionProvider") != available_providers.end()) {
                OrtVulkanProviderOptions vulkan_options{};
                int vulkan_device_id = config.device_id; // CQC-005: Use config.device_id as base

                // Apply Vulkan options from config.backend_options
                for (const auto& pair : config.backend_options) {
                    if (pair.first == "device_id") { try { vulkan_device_id = std::stoi(pair.second); } catch (const std::exception& e) { std::cerr << "Warning: Failed to parse Vulkan device_id: " << e.what() << std::endl; } } // CQC-002, CQC-005
                    else if (pair.first == "gpu_mem_limit") { try { vulkan_options.gpu_mem_limit = std::stoul(pair.second); } catch (const std::exception& e) { std::cerr << "Warning: Failed to parse Vulkan gpu_mem_limit: " << e.what() << std::endl; } } // CQC-002
                }
                vulkan_options.device_id = vulkan_device_id; // CQC-005: Set the final device_id
                session_options_.AppendExecutionProvider_Vulkan(vulkan_options);
                std::cout << "OnnxRuntimeAccelerator: Appended Vulkan execution provider (device_id: " << vulkan_device_id << ")." << std::endl; // CQC-005: Log actual device_id
            } else {
                std::cerr << "OnnxRuntimeAccelerator: VulkanExecutionProvider not available. Falling back to CPU." << std::endl;
                current_config_.backend = AcceleratorBackend::CPU; // Fallback
            }
            break;
        }
        // STORY-311: Implement Metal execution provider
        case AcceleratorBackend::Metal: {
            if (std::find(available_providers.begin(), available_providers.end(), "MetalExecutionProvider") != available_providers.end()) {
                OrtMetalProviderOptions metal_options{};
                int metal_device_id = config.device_id; // CQC-005: Use config.device_id as base

                // Apply Metal options from config.backend_options
                for (const auto& pair : config.backend_options) {
                    if (pair.first == "device_id") { try { metal_device_id = std::stoi(pair.second); } catch (const std::exception& e) { std::cerr << "Warning: Failed to parse Metal device_id: " << e.what() << std::endl; } } // CQC-002, CQC-005
                    else if (pair.first == "gpu_mem_limit") { try { metal_options.gpu_mem_limit = std::stoul(pair.second); } catch (const std::exception& e) { std::cerr << "Warning: Failed to parse Metal gpu_mem_limit: " << e.what() << std::endl; } } // CQC-002
                }
                metal_options.device_id = metal_device_id; // CQC-005: Set the final device_id
                session_options_.AppendExecutionProvider_Metal(metal_options);
                std::cout << "OnnxRuntimeAccelerator: Appended Metal execution provider (device_id: " << metal_device_id << ")." << std::endl; // CQC-005: Log actual device_id
            } else {
                std::cerr << "OnnxRuntimeAccelerator: MetalExecutionProvider not available. Falling back to CPU." << std::endl;
                current_config_.backend = AcceleratorBackend::CPU; // Fallback
            }
            break;
        }
        // STORY-312: Implement ROCm execution provider
        case AcceleratorBackend::ROCm: {
            if (std::find(available_providers.begin(), available_providers.end(), "ROCMExecutionProvider") != available_providers.end()) {
                OrtROCMProviderOptions rocm_options{};
                rocm_options.device_id = config.device_id;
                // Apply ROCm options from config.backend_options
                // CQC-005: ROCm uses config.device_id directly, no override from backend_options for device_id here.
                session_options_.AppendExecutionProvider_ROCM(rocm_options);
                std::cout << "OnnxRuntimeAccelerator: Appended ROCm execution provider (device_id: " << rocm_options.device_id << ")." << std::endl; // CQC-005: Log actual device_id
            } else {
                std::cerr << "OnnxRuntimeAccelerator: ROCMExecutionProvider not available. Falling back to CPU." << std::endl;
                current_config_.backend = AcceleratorBackend::CPU; // Fallback
            }
            break;
        }
        // STORY-313: Implement TVM execution provider
        case AcceleratorBackend::TVM: {
            if (std::find(available_providers.begin(), available_providers.end(), "TvmExecutionProvider") != available_providers.end()) {
                OrtTVMProviderOptions tvm_options{};
                // Apply TVM options from config.backend_options
                for (const auto& pair : config.backend_options) {
                    if (pair.first == "target") { tvm_options.target = pair.second.c_str(); }
                    else if (pair.first == "target_host") { tvm_options.target_host = pair.second.c_str(); }
                    else if (pair.first == "opt_level") { try { tvm_options.opt_level = std::stoi(pair.second); } catch (const std::exception& e) { std::cerr << "Warning: Failed to parse TVM opt_level: " << e.what() << std::endl; } } // CQC-002
                }
                session_options_.AppendExecutionProvider_TVM(tvm_options);
                std::cout << "OnnxRuntimeAccelerator: Appended TVM execution provider." << std::endl;
            } else {
                std::cerr << "OnnxRuntimeAccelerator: TvmExecutionProvider not available. Falling back to CPU." << std::endl;
                current_config_.backend = AcceleratorBackend::CPU; // Fallback
            }
            break;
        }
        case AcceleratorBackend::UNKNOWN:
        default: {
            std::cerr << "OnnxRuntimeAccelerator: Unknown or unsupported backend specified. Falling back to CPU." << std::endl;
            current_config_.backend = AcceleratorBackend::CPU; // Fallback
            break;
        }
    }
    return true;
}

std::vector<std::string> OnnxRuntimeAccelerator::get_available_providers() const {
    return Ort::GetAvailableProviders();
}

const Ort::SessionOptions& OnnxRuntimeAccelerator::get_session_options() const {
    return session_options_;
}

const Ort::Env& OnnxRuntimeAccelerator::get_ort_env() const {
    return env_;
}

// CQ-002: Implementation for getting the current backend
AcceleratorBackend OnnxRuntimeAccelerator::get_current_backend() const {
    return current_config_.backend;
}

} // namespace SynthEcho
