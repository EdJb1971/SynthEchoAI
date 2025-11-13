#ifndef SPEAKER_ENCODER_H
#define SPEAKER_ENCODER_H

#include "synth_echo.h"
#include "hardware_abstraction.h"
#include <onnxruntime_cxx_api.h>
#include <vector>
#include <string>
#include <memory>

namespace SynthEcho {

// STORY-201: Define C++ API for speaker embedding extraction.
struct SpeakerEmbedding {
    std::vector<float> data;
};

class SpeakerEncoder {
public:
    SpeakerEncoder();
    ~SpeakerEncoder();

    bool load_model(const std::string& model_path, IHardwareAccelerator& accelerator);
    // STORY-202: Implement speaker embedding extraction.
    SpeakerEmbedding embed_speaker(const AudioData& audio_data) const;

private:
    std::string model_name_;
    bool is_loaded_;
    std::unique_ptr<Ort::Session> session_;
    std::vector<char*> input_node_names_;
    std::vector<char*> output_node_names_;
    std::vector<std::vector<int64_t>> input_node_shapes_;
    std::vector<std::vector<int64_t>> output_node_shapes_;

    // Internal audio processor for resampling/normalization before embedding
    std::unique_ptr<AudioProcessor> audio_processor_;

    // Expected input parameters for the speaker encoder model
    size_t expected_sample_rate_ = 16000; // Common for speaker encoders
    size_t expected_input_length_ = 16000 * 3; // e.g., 3 seconds of audio at 16kHz
    size_t embedding_dimension_ = 256; // Example embedding dimension
};

} // namespace SynthEcho

#endif // SPEAKER_ENCODER_H
