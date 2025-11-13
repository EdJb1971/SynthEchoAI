#ifndef VOICE_MORPHER_H
#define VOICE_MORPHER_H

#include "synth_echo.h"
#include "hardware_abstraction.h"
#include <onnxruntime_cxx_api.h>
#include <vector>
#include <string>
#include <memory>

namespace SynthEcho {

// STORY-601: Define C++ API for Voice Morphing.
class VoiceMorpher {
public:
    VoiceMorpher();
    ~VoiceMorpher();

    bool load_model(const std::string& model_path, IHardwareAccelerator& accelerator);
    // STORY-602: Implement voice morphing logic.
    // Takes source audio and a target speaker embedding to guide the morphing.
    AudioData morph_voice(const AudioData& source_audio,
                          const SpeakerEmbedding& target_embedding,
                          const std::map<std::string, std::string>& morph_params) const;

private:
    std::string model_name_;
    bool is_loaded_;
    std::unique_ptr<Ort::Session> session_;
    std::vector<char*> input_node_names_;
    std::vector<char*> output_node_names_;
    std::vector<std::vector<int64_t>> input_node_shapes_;
    std::vector<std::vector<int64_t>> output_node_shapes_;

    // Internal audio processor for resampling/normalization before morphing
    std::unique_ptr<AudioProcessor> audio_processor_;

    // Expected input parameters for the voice morphing model
    size_t expected_sample_rate_ = 22050; // Common for audio processing
    size_t expected_embedding_dim_ = 256; // Should match SpeakerEncoder output

    // Store the index of the speaker embedding input node
    int speaker_embedding_input_idx_ = -1;
};

} // namespace SynthEcho

#endif // VOICE_MORPHER_H
