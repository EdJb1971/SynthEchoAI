#pragma once

#include <string>
#include <vector>
#include <memory>
#include "synth_echo.h"

namespace SynthEcho {

// FFI Error Codes (0-99 range)
enum class FFIError : int32_t {
    SUCCESS = 0,
    INVALID_JSON = 1,
    SYNTHESIZER_INIT_FAILED = 2,
    MODEL_LOAD_FAILED = 3,
    INFERENCE_FAILED = 4,
    MEMORY_ALLOCATION_FAILED = 5,
    INVALID_PARAMETERS = 6,
    SPEAKER_EMBEDDING_FAILED = 7,
    TEXT_PROCESSING_FAILED = 8,
    AUDIO_PROCESSING_FAILED = 9,
    UNKNOWN_ERROR = 99
};

// FFI Data Structures (C-compatible)
struct FFITextData {
    const char* raw_text;
    const char** tokens;      // Array of strings
    size_t token_count;
    const char** phonemes;    // Array of strings
    size_t phoneme_count;
};

struct FFISpeakerEmbedding {
    const float* data;
    size_t size;
};

struct FFISynthesisParams {
    const char* voice_id;
    float speed;
    float pitch;
    // Add more parameters as needed
};

struct FFIAudioData {
    const float* data;
    size_t size;
    uint32_t sample_rate;
    uint32_t channels;
    uint32_t bit_depth;
};

// JSON Serialization structures for FFI boundary
struct FFIInput {
    std::vector<TextData> text_data;
    SpeakerEmbedding speaker_embedding;
    FFISynthesisParams params;
};

struct FFIOutput {
    AudioData audio_data;
    FFIError error_code;
    std::string error_message;
};

// FFI Bridge Class
class FFIBridge {
public:
    FFIBridge();
    ~FFIBridge();

    // Initialize the synthesizer (called once)
    FFIError initialize(const std::string& model_path,
                       const std::string& speaker_encoder_path,
                       const HardwareConfig& hw_config);

    // Main synthesis function
    FFIError synthesize_batch(const std::string& input_json,
                             std::string& output_json);

private:
    std::unique_ptr<Synthesizer> synthesizer_;
    bool initialized_;

    // JSON serialization helpers
    FFIError parse_input_json(const std::string& json_str, FFIInput& input);
    FFIError serialize_output_json(const FFIOutput& output, std::string& json_str);

    // Data conversion helpers
    TextData convert_ffi_text_data(const FFITextData& ffi_text);
    SpeakerEmbedding convert_ffi_speaker_embedding(const FFISpeakerEmbedding& ffi_embedding);
    FFIAudioData convert_audio_data(const AudioData& audio);
};

} // namespace SynthEcho

// C Interface Functions (extern "C" for FFI)
extern "C" {

// Initialize the FFI bridge (call once at startup)
int32_t synth_echo_init(const char* model_path,
                       const char* speaker_encoder_path,
                       const char* hw_config_json);

// Main synthesis function
int32_t synth_echo_synthesize_batch(const char* input_json,
                                   char* output_buffer,
                                   size_t buffer_size);

// Cleanup function
void synth_echo_cleanup();

// Get version info
const char* synth_echo_version();

}