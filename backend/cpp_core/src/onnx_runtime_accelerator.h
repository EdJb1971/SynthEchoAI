#ifndef ONNX_RUNTIME_ACCELERATOR_H
#define ONNX_RUNTIME_ACCELERATOR_H

#include "hardware_abstraction.h"
#include <onnxruntime_cxx_api.h>
// Include specific provider headers if needed, though onnxruntime_cxx_api.h often pulls them in.
// For explicit declaration of options structs:
#ifdef SYNTHECHO_ENABLE_CUDA_EP
#include <onnxruntime_cxx_api.h>
#endif
#ifdef SYNTHECHO_ENABLE_TENSORRT_EP
#include <onnxruntime_cxx_api.h>
#endif
#ifdef SYNTHECHO_ENABLE_DIRECTML_EP
#include <onnxruntime_cxx_api.h>
#endif
#ifdef SYNTHECHO_ENABLE_OPENVINO_EP
#include <onnxruntime_cxx_api.h>
#endif
#ifdef SYNTHECHO_ENABLE_VULKAN_EP
#include <onnxruntime_cxx_api.h>
#endif
#ifdef SYNTHECHO_ENABLE_METAL_EP
#include <onnxruntime_cxx_api.h>
#endif
#ifdef SYNTHECHO_ENABLE_ROCM_EP
#include <onnxruntime_cxx_api.h>
#endif
#ifdef SYNTHECHO_ENABLE_TVM_EP
#include <onnxruntime_cxx_api.h>
#endif

namespace SynthEcho {

class OnnxRuntimeAccelerator : public IHardwareAccelerator {
public:
    OnnxRuntimeAccelerator();
    ~OnnxRuntimeAccelerator() override = default;

    bool initialize(const HardwareConfig& config) override;
    std::vector<std::string> get_available_providers() const override;
    const Ort::SessionOptions& get_session_options() const override;
    const Ort::Env& get_ort_env() const override;
    // CQ-002: Implement the new method for accurate backend logging
    AcceleratorBackend get_current_backend() const override;

private:
    Ort::Env env_;
    Ort::SessionOptions session_options_;
    HardwareConfig current_config_;
};

} // namespace SynthEcho

#endif // ONNX_RUNTIME_ACCELERATOR_H
