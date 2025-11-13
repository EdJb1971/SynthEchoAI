#pragma once
#include "synth_echo.h" // For IHardwareAccelerator interface
#include "onnx_runtime_accelerator.h" // For Ort::Env and Ort::SessionOptions
#include <gmock/gmock.h>
#include <vector>
#include <string>
#include <memory>

// Mock Ort::Session to control its behavior
class MockOrtSession : public Ort::Session {
public:
    // Constructor for MockOrtSession, required by Ort::Session inheritance
    // We don't actually use these parameters in the mock, but the base class requires them.
    MockOrtSession(Ort::Env& env, const char* model_path, const Ort::SessionOptions& options) : Ort::Session(env, model_path, options) {}
    MockOrtSession() : Ort::Session(static_cast<Ort::Env&>(get_mock_env()), "dummy_model.onnx", static_cast<Ort::SessionOptions&>(get_mock_session_options_static())) {}

    MOCK_METHOD(size_t, GetInputCount, (), (const, override));
    MOCK_METHOD(size_t, GetOutputCount, (), (const, override));
    MOCK_METHOD(Ort::AllocatedStringPtr, GetInputNameAllocated, (size_t index, Ort::AllocatorWithDefaultOptions& allocator), (const, override));
    MOCK_METHOD(Ort::AllocatedStringPtr, GetOutputNameAllocated, (size_t index, Ort::AllocatorWithDefaultOptions& allocator), (const, override));
    MOCK_METHOD(Ort::TypeInfo, GetInputTypeInfo, (size_t index), (const, override));
    MOCK_METHOD(Ort::TypeInfo, GetOutputTypeInfo, (size_t index), (const, override));
    MOCK_METHOD(std::vector<Ort::Value>, Run, (const Ort::RunOptions* run_options, const char* const* input_names, Ort::Value* input_values, size_t input_count, const char* const* output_names, size_t output_count), (override));

private:
    // Static helpers for default constructor
    static Ort::Env& get_mock_env() {
        static Ort::Env env(ORT_LOGGING_LEVEL_WARNING, "MockEnv");
        return env;
    }
    static Ort::SessionOptions& get_mock_session_options_static() {
        static Ort::SessionOptions options;
        return options;
    }
};

// Mock IHardwareAccelerator
class MockHardwareAccelerator : public SynthEcho::IHardwareAccelerator {
public:
    MOCK_METHOD(bool, initialize, (const SynthEcho::HardwareConfig& config), (override));
    MOCK_METHOD(Ort::Env&, get_ort_env, (), (override));
    MOCK_METHOD(Ort::SessionOptions&, get_session_options, (), (override));
    MOCK_METHOD(SynthEcho::AcceleratorBackend, get_current_backend, (), (const override));

    // Helper to provide a mock Ort::Env
    Ort::Env& get_mock_ort_env() {
        static Ort::Env env(ORT_LOGGING_LEVEL_WARNING, "MockEnv");
        return env;
    }

    // Helper to provide a mock Ort::SessionOptions
    Ort::SessionOptions& get_mock_session_options() {
        static Ort::SessionOptions options;
        return options;
    }
};

// Custom action to return a mock Ort::AllocatedStringPtr
ACTION_P(ReturnAllocatedStringPtr, str) {
    Ort::AllocatorWithDefaultOptions allocator;
    char* c_str = static_cast<char*>(allocator.Alloc(strlen(str) + 1));
    strcpy(c_str, str);
    return Ort::AllocatedStringPtr(c_str, allocator);
}

// Custom action to return a mock Ort::TypeInfo for a tensor
ACTION_P2(ReturnTensorTypeInfo, element_type, shape) {
    Ort::TypeInfo type_info = Ort::TypeInfo::CreateTensorTypeAndShapeInfo(element_type, shape.data(), shape.size());
    return type_info;
}

// Custom action to return a vector of Ort::Value for Run method
ACTION_P(ReturnOrtValues, values) {
    return values;
}
