#include "ffi_bridge.h"
#include <nlohmann/json.hpp>
#include <iostream>
#include <cstring>
#include <sstream>
#include <algorithm>

// Simple base64 encoding function
static const std::string base64_chars = 
    "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
    "abcdefghijklmnopqrstuvwxyz"
    "0123456789+/";

std::string base64_encode(const std::vector<uint8_t>& data) {
    std::string encoded;
    int i = 0;
    int j = 0;
    uint8_t char_array_3[3];
    uint8_t char_array_4[4];

    for (size_t idx = 0; idx < data.size(); ++idx) {
        char_array_3[i++] = data[idx];
        if (i == 3) {
            char_array_4[0] = (char_array_3[0] & 0xfc) >> 2;
            char_array_4[1] = ((char_array_3[0] & 0x03) << 4) + ((char_array_3[1] & 0xf0) >> 4);
            char_array_4[2] = ((char_array_3[1] & 0x0f) << 2) + ((char_array_3[2] & 0xc0) >> 6);
            char_array_4[3] = char_array_3[2] & 0x3f;

            for (i = 0; i < 4; i++)
                encoded += base64_chars[char_array_4[i]];
            i = 0;
        }
    }

    if (i) {
        for (j = i; j < 3; j++)
            char_array_3[j] = '\0';

        char_array_4[0] = (char_array_3[0] & 0xfc) >> 2;
        char_array_4[1] = ((char_array_3[0] & 0x03) << 4) + ((char_array_3[1] & 0xf0) >> 4);
        char_array_4[2] = ((char_array_3[1] & 0x0f) << 2) + ((char_array_3[2] & 0xc0) >> 6);
        char_array_4[3] = char_array_3[2] & 0x3f;

        for (j = 0; j < i + 1; j++)
            encoded += base64_chars[char_array_4[j]];

        while ((i++ < 3))
            encoded += '=';
    }

    return encoded;
}

namespace SynthEcho {

// Static global instance for C API
static std::unique_ptr<FFIBridge> g_ffi_bridge;

FFIBridge::FFIBridge() : initialized_(false) {
    std::cout << "FFIBridge: Created" << std::endl;
}

FFIBridge::~FFIBridge() {
    std::cout << "FFIBridge: Destroyed" << std::endl;
}

FFIError FFIBridge::initialize(const std::string& model_path,
                              const std::string& speaker_encoder_path,
                              const HardwareConfig& hw_config) {
    try {
        synthesizer_ = std::make_unique<Synthesizer>();

        if (!synthesizer_->initialize(model_path, "", speaker_encoder_path, hw_config)) {
            std::cerr << "FFIBridge: Failed to initialize synthesizer" << std::endl;
            return FFIError::SYNTHESIZER_INIT_FAILED;
        }

        initialized_ = true;
        std::cout << "FFIBridge: Successfully initialized" << std::endl;
        return FFIError::SUCCESS;

    } catch (const std::exception& e) {
        std::cerr << "FFIBridge: Exception during initialization: " << e.what() << std::endl;
        return FFIError::SYNTHESIZER_INIT_FAILED;
    }
}

FFIError FFIBridge::synthesize_batch(const std::string& input_json,
                                    std::string& output_json) {
    if (!initialized_) {
        std::cout << "FFIBridge: Not initialized" << std::endl;
        return FFIError::SYNTHESIZER_INIT_FAILED;
    }

    std::cout << "FFIBridge: Starting synthesis..." << std::endl;

    try {
        // Parse input JSON
        FFIInput input;
        FFIError parse_result = parse_input_json(input_json, input);
        if (parse_result != FFIError::SUCCESS) {
            return parse_result;
        }

        std::cout << "FFIBridge: Parsed input, text: " << input.text_data[0].raw_text << std::endl;

        // Perform synthesis
        std::map<std::string, std::string> tts_params;
        std::map<std::string, std::string> vocoder_params;
        
        // Set parameters from input
        tts_params["speed"] = std::to_string(input.params.speed);
        tts_params["pitch"] = std::to_string(input.params.pitch);
        
        std::vector<AudioData> results = synthesizer_->synthesize(input.text_data, tts_params, vocoder_params);
        
        std::cout << "FFIBridge: Synthesis completed, results size: " << results.size() << std::endl;
        
        if (results.empty()) {
            std::cerr << "FFIBridge: Synthesis returned no results" << std::endl;
            return FFIError::INFERENCE_FAILED;
        }

        std::cout << "FFIBridge: First result has " << results[0].data.size() << " samples" << std::endl;

        // Prepare output
        FFIOutput output;
        if (!results.empty()) {
            output.audio_data = results[0]; // Return first result for now
        }
        output.error_code = FFIError::SUCCESS;

        // Serialize to JSON
        std::cout << "FFIBridge: Starting JSON serialization..." << std::endl;
        FFIError serialize_result = serialize_output_json(output, output_json);
        std::cout << "FFIBridge: JSON serialization completed, size: " << output_json.size() << std::endl;
        if (serialize_result != FFIError::SUCCESS) {
            return serialize_result;
        }

        return FFIError::SUCCESS;

    } catch (const std::exception& e) {
        std::cerr << "FFIBridge: Exception during synthesis: " << e.what() << std::endl;
        return FFIError::INFERENCE_FAILED;
    }
}

FFIError FFIBridge::parse_input_json(const std::string& json_str, FFIInput& input) {
    try {
        nlohmann::json j = nlohmann::json::parse(json_str);

        // Parse text data
        if (j.contains("text")) {
            TextData text_data;
            text_data.raw_text = j["text"];
            input.text_data.push_back(text_data);
        }

        // Parse speaker embedding (optional, use default if not provided)
        if (j.contains("speaker_embedding") && j["speaker_embedding"].is_array()) {
            input.speaker_embedding.data = j["speaker_embedding"].get<std::vector<float>>();
        } else {
            // Generate dummy speaker embedding
            input.speaker_embedding.data.resize(256, 0.0f); // Default size
        }

        // Parse parameters
        if (j.contains("voice_id")) {
            // For now, we'll ignore voice_id and use default
        }
        input.params.speed = j.value("speed", 1.0f);
        input.params.pitch = j.value("pitch", 1.0f);

        return FFIError::SUCCESS;

    } catch (const nlohmann::json::exception& e) {
        std::cerr << "FFIBridge: JSON parsing error: " << e.what() << std::endl;
        return FFIError::INVALID_JSON;
    } catch (const std::exception& e) {
        std::cerr << "FFIBridge: Unexpected error during JSON parsing: " << e.what() << std::endl;
        return FFIError::INVALID_JSON;
    }
}

FFIError FFIBridge::serialize_output_json(const FFIOutput& output, std::string& json_str) {
    try {
        nlohmann::json j;

        // Serialize audio data as base64-encoded bytes (convert float to int16)
        if (!output.audio_data.data.empty()) {
            std::vector<int16_t> pcm_data;
            pcm_data.reserve(output.audio_data.data.size());
            for (float sample : output.audio_data.data) {
                // Clamp and convert to int16
                int16_t pcm_sample = static_cast<int16_t>(std::max(-32768.0f, std::min(32767.0f, sample * 32767.0f)));
                pcm_data.push_back(pcm_sample);
            }
            
            // Convert to bytes
            std::vector<uint8_t> audio_bytes(reinterpret_cast<uint8_t*>(pcm_data.data()), 
                                           reinterpret_cast<uint8_t*>(pcm_data.data() + pcm_data.size()));
            
            // Base64 encode
            std::string encoded_audio = base64_encode(audio_bytes);
            j["audio_data"] = encoded_audio;
        }

        // Serialize metadata
        j["sample_rate"] = output.audio_data.sample_rate;
        j["channels"] = output.audio_data.channels;
        j["bit_depth"] = output.audio_data.bit_depth;
        j["data_size"] = output.audio_data.data.size();

        // Serialize error info
        j["error_code"] = static_cast<int32_t>(output.error_code);
        j["error_message"] = output.error_message;

        json_str = j.dump();
        return FFIError::SUCCESS;

    } catch (const std::exception& e) {
        std::cerr << "FFIBridge: JSON serialization error: " << e.what() << std::endl;
        return FFIError::UNKNOWN_ERROR;
    }
}

// C API Implementation
extern "C" {

int32_t synth_echo_init(const char* model_path,
                       const char* speaker_encoder_path,
                       const char* hw_config_json) {
    try {
        // Parse hardware config JSON
        HardwareConfig hw_config;
        if (hw_config_json && strlen(hw_config_json) > 0) {
            nlohmann::json j = nlohmann::json::parse(hw_config_json);
            // Parse hw config from JSON - for now use defaults
        }
        hw_config.backend = AcceleratorBackend::CPU; // Default to CPU

        // Create FFI bridge
        g_ffi_bridge = std::make_unique<FFIBridge>();

        // Initialize
        FFIError result = g_ffi_bridge->initialize(
            model_path ? model_path : "models",
            speaker_encoder_path ? speaker_encoder_path : "models/speaker_encoder.onnx",
            hw_config
        );

        return static_cast<int32_t>(result);

    } catch (const std::exception& e) {
        std::cerr << "C API: Exception in synth_echo_init: " << e.what() << std::endl;
        return static_cast<int32_t>(FFIError::UNKNOWN_ERROR);
    }
}

int32_t synth_echo_synthesize_batch(const char* input_json,
                                   char* output_buffer,
                                   size_t buffer_size) {
    if (!g_ffi_bridge) {
        return static_cast<int32_t>(FFIError::SYNTHESIZER_INIT_FAILED);
    }

    if (!input_json || !output_buffer || buffer_size == 0) {
        return static_cast<int32_t>(FFIError::INVALID_PARAMETERS);
    }

    try {
        std::string output_json;
        FFIError result = g_ffi_bridge->synthesize_batch(input_json, output_json);
        std::cout << "C API: synthesize_batch returned " << static_cast<int32_t>(result) << std::endl;

        if (result != FFIError::SUCCESS) {
            return static_cast<int32_t>(result);
        }

        // Copy result to output buffer
        if (output_json.size() >= buffer_size) {
            std::cerr << "C API: Output buffer too small. Need " << output_json.size() + 1
                      << " bytes, got " << buffer_size << std::endl;
            return static_cast<int32_t>(FFIError::MEMORY_ALLOCATION_FAILED);
        }

        strcpy(output_buffer, output_json.c_str());
        return static_cast<int32_t>(FFIError::SUCCESS);

    } catch (const std::exception& e) {
        std::cerr << "C API: Exception in synth_echo_synthesize_batch: " << e.what() << std::endl;
        return static_cast<int32_t>(FFIError::UNKNOWN_ERROR);
    }
}

void synth_echo_cleanup() {
    g_ffi_bridge.reset();
}

const char* synth_echo_version() {
    return "SynthEchoAI FFI v1.0.0";
}

} // extern "C"

} // namespace SynthEcho