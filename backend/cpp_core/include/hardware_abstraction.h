#ifndef HARDWARE_ABSTRACTION_H
#define HARDWARE_ABSTRACTION_H

#include <string>
#include <vector>
#include <map>
#include <memory> // For std::unique_ptr
#include <onnxruntime_cxx_api.h> // Include ONNX Runtime C++ API

namespace SynthEcho {

enum class AcceleratorBackend {
    CPU,
    CUDA,
    OpenVINO,
    TensorRT, // STORY-308
    DirectML, // STORY-309
    Vulkan,   // STORY-310
    Metal,    // STORY-311
    ROCm,     // STORY-312
    TVM,      // STORY-313
    UNKNOWN
};

// STORY-315: Define a configuration structure for hardware acceleration settings.
struct HardwareConfig {
    AcceleratorBackend backend = AcceleratorBackend::CPU;
    int device_id = 0; // For multi-GPU systems, or specific device selection
    std::map<std::string, std::string> backend_options; // Provider-specific options
    bool enable_quantization = false; // STORY-314: Flag to indicate if a quantized model is expected

    // Helper to convert string to enum
    static AcceleratorBackend string_to_backend(const std::string& s) {
        if (s == "CPU") return AcceleratorBackend::CPU;
        if (s == "CUDA") return AcceleratorBackend::CUDA;
        if (s == "OpenVINO") return AcceleratorBackend::OpenVINO;
        if (s == "TensorRT") return AcceleratorBackend::TensorRT;
        if (s == "DirectML") return AcceleratorBackend::DirectML;
        if (s == "Vulkan") return AcceleratorBackend::Vulkan;
        if (s == "Metal") return AcceleratorBackend::Metal;
        if (s == "ROCm") return AcceleratorBackend::ROCm;
        if (s == "TVM") return AcceleratorBackend::TVM;
        return AcceleratorBackend::UNKNOWN;
    }

    // Helper to convert enum to string
    static std::string backend_to_string(AcceleratorBackend b) {
        switch (b) {
            case AcceleratorBackend::CPU: return "CPU";
            case AcceleratorBackend::CUDA: return "CUDA";
            case AcceleratorBackend::OpenVINO: return "OpenVINO";
            case AcceleratorBackend::TensorRT: return "TensorRT";
            case AcceleratorBackend::DirectML: return "DirectML";
            case AcceleratorBackend::Vulkan: return "Vulkan";
            case AcceleratorBackend::Metal: return "Metal";
            case AcceleratorBackend::ROCm: return "ROCm";
            case AcceleratorBackend::TVM: return "TVM";
            case AcceleratorBackend::UNKNOWN: return "UNKNOWN";
            default: return "UNKNOWN";
        }
    }
};

// STORY-301: Implement a Hardware Abstraction Layer (HAL) interface in C++ for GPU/CPU selection.
class IHardwareAccelerator {
public:
    virtual ~IHardwareAccelerator() = default;

    // STORY-303: Expose device selection (CPU/GPU) through the HAL.
    // STORY-304: Allow selection of specific hardware acceleration backend (e.g., CUDA, OpenCL, CPU) via configuration.
    virtual bool initialize(const HardwareConfig& config) = 0;

    // STORY-305: Implement basic device enumeration to detect available hardware accelerators.
    virtual std::vector<std::string> get_available_providers() const = 0;

    // Provide access to the configured Ort::SessionOptions for model loading
    virtual const Ort::SessionOptions& get_session_options() const = 0;

    // Provide access to the Ort::Env for session creation
    virtual const Ort::Env& get_ort_env() const = 0;

    // CQ-002: Add method to get the currently configured backend for accurate logging
    virtual AcceleratorBackend get_current_backend() const = 0;
};

} // namespace SynthEcho

#endif // HARDWARE_ABSTRACTION_H
