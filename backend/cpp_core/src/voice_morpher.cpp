#include "voice_morpher.h"
#include <iostream>
#include <numeric>
#include <stdexcept>
#include <algorithm>
#include <string>

namespace SynthEcho {

// Forward declaration of helper from synth_echo.cpp
extern void get_model_io_info(Ort::Session& session,
                              std::vector<char*>& input_names,
                              std::vector<char*>& output_names,
                              std::vector<std::vector<int64_t>>& input_shapes,
                              std::vector<std::vector<int64_t>>& output_shapes);

VoiceMorpher::VoiceMorpher() : is_loaded_(false) {
    audio_processor_ = std::make_unique<AudioProcessor>();
    std::cout << "VoiceMorpher: Initialized." << std::endl;
}

VoiceMorpher::~VoiceMorpher() {
    Ort::AllocatorWithDefaultOptions allocator;
    for (char* name : input_node_names_) {
        allocator.Free(name);
    }
    for (char* name : output_node_names_) {
        allocator.Free(name);
    }
}

bool VoiceMorpher::load_model(const std::string& model_path, IHardwareAccelerator& accelerator) {
    std::cout << "VoiceMorpher: Loading model from " << model_path << " using "
              << HardwareConfig::backend_to_string(accelerator.get_current_backend())
              << " backend." << std::endl;
    try {
        session_ = std::make_unique<Ort::Session>(accelerator.get_ort_env(), model_path.c_str(), accelerator.get_session_options());
        get_model_io_info(*session_, input_node_names_, output_node_names_, input_node_shapes_, output_node_shapes_);
        is_loaded_ = true;
        std::cout << "VoiceMorpher: Model loaded successfully from " << model_path << std::endl;

        // Dynamically find the speaker embedding input node
        speaker_embedding_input_idx_ = -1; // Reset
        Ort::AllocatorWithDefaultOptions allocator;
        for (size_t i = 0; i < input_node_names_.size(); ++i) {
            std::string input_name = session_->GetInputNameAllocated(i, allocator).get();
            // Common names for speaker embedding inputs
            if (input_name == "target_speaker_embedding" || input_name == "target_spk_emb" || input_name == "spk_embed") {
                speaker_embedding_input_idx_ = i;
                std::cout << "VoiceMorpher: Found target speaker embedding input at index " << i << " with name: " << input_name << std::endl;
                break;
            }
        }
        if (speaker_embedding_input_idx_ == -1) {
            std::cout << "VoiceMorpher: Info: Target speaker embedding input node not found by common names. If the model requires it, inference might fail or produce unexpected results." << std::endl;
        }

        // Attempt to infer expected input/output shapes from the loaded model
        // Assuming first input is audio, second is embedding
        if (!input_node_shapes_.empty() && !input_node_shapes_[0].empty()) {
            // Assuming audio input is [batch_size, sequence_length]
            if (input_node_shapes_[0].size() == 2) {
                // expected_input_length_ = input_node_shapes_[0][1]; // Not strictly needed for morphing, as audio length can vary
            }
        }
        if (speaker_embedding_input_idx_ != -1 && speaker_embedding_input_idx_ < input_node_shapes_.size() && !input_node_shapes_[speaker_embedding_input_idx_].empty()) {
            // Assuming embedding input is [batch_size, embedding_dim]
            if (input_node_shapes_[speaker_embedding_input_idx_].size() == 2) {
                expected_embedding_dim_ = input_node_shapes_[speaker_embedding_input_idx_][1];
            }
        }
        std::cout << "VoiceMorpher: Inferred expected embedding dimension: " << expected_embedding_dim_ << std::endl;

        return true;
    } catch (const Ort::Exception& e) {
        std::cerr << "VoiceMorpher: Error loading model " << model_path << ": " << e.what() << std::endl;
        is_loaded_ = false;
        return false;
    }
}

// STORY-602: Implement voice morphing logic.
AudioData VoiceMorpher::morph_voice(const AudioData& source_audio,
                                    const SpeakerEmbedding& target_embedding,
                                    const std::map<std::string, std::string>& morph_params) const {
    if (!is_loaded_ || !session_) {
        std::cerr << "VoiceMorpher: Error: Model not loaded or session invalid." << std::endl;
        return {};
    }
    if (source_audio.data.empty()) {
        std::cerr << "VoiceMorpher: Error: Empty source audio data for morphing." << std::endl;
        return {};
    }
    if (target_embedding.data.empty()) {
        std::cerr << "VoiceMorpher: Error: Empty target speaker embedding for morphing." << std::endl;
        return {};
    }
    if (target_embedding.data.size() != expected_embedding_dim_) {
        std::cerr << "VoiceMorpher: Error: Target embedding dimension mismatch. Expected " << expected_embedding_dim_ << ", got " << target_embedding.data.size() << "." << std::endl;
        return {};
    }

    std::cout << "VoiceMorpher: Performing morphing from source audio (samples: " << source_audio.data.size() << ") to target embedding (dim: " << target_embedding.data.size() << ")." << std::endl;

    // 1. Preprocess source audio: Resample and normalize
    AudioData processed_source_audio = source_audio;
    if (source_audio.sample_rate != expected_sample_rate_) {
        processed_source_audio = audio_processor_->resample(source_audio, expected_sample_rate_);
    }
    processed_source_audio = audio_processor_->normalize(processed_source_audio, 0.95f); // Normalize to a standard peak

    // 2. Prepare input tensors
    Ort::MemoryInfo memory_info = Ort::MemoryInfo::CreateCpu(OrtAllocatorType::OrtArenaAllocator, OrtMemType::OrtMemTypeCPUInput);
    std::vector<Ort::Value> input_tensors;
    std::vector<const char*> current_input_node_names_const;

    // First input: source audio waveform
    std::vector<int64_t> audio_input_shape = {1, (int64_t)processed_source_audio.data.size()}; // Batch size 1, sequence length
    input_tensors.push_back(Ort::Value::CreateTensor<float>(memory_info, processed_source_audio.data.data(), processed_source_audio.data.size(), audio_input_shape.data(), audio_input_shape.size()));
    current_input_node_names_const.push_back(input_node_names_[0]);

    // Second input (if exists and found): target speaker embedding
    if (speaker_embedding_input_idx_ != -1 && speaker_embedding_input_idx_ < input_node_names_.size()) {
        std::vector<int64_t> embedding_shape = {1, (int64_t)target_embedding.data.size()};
        input_tensors.push_back(Ort::Value::CreateTensor<float>(memory_info, target_embedding.data.data(), target_embedding.data.size(), embedding_shape.data(), embedding_shape.size()));
        current_input_node_names_const.push_back(input_node_names_[speaker_embedding_input_idx_]);
    }

    // Run inference
    std::vector<Ort::Value> output_tensors;
    try {
        output_tensors = session_->Run(Ort::RunOptions{nullptr},
                                       current_input_node_names_const.data(), input_tensors.data(), input_tensors.size(),
                                       output_node_names_.data(), output_node_names_.size());
    } catch (const Ort::Exception& e) {
        std::cerr << "VoiceMorpher: Error during inference: " << e.what() << std::endl;
        return {};
    }

    // 3. Extract morphed audio
    if (output_tensors.empty() || output_tensors[0].GetTensorTypeAndShapeInfo().GetElementType() != ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT) {
        std::cerr << "VoiceMorpher: Error: Invalid or empty output tensor from voice morpher model." << std::endl;
        return {};
    }

    AudioData morphed_audio;
    const float* output_data = output_tensors[0].GetTensorData<float>();
    auto output_shape = output_tensors[0].GetTensorTypeAndShapeInfo().GetShape();

    size_t total_elements = 1;
    for (int64_t dim : output_shape) {
        total_elements *= dim;
    }
    morphed_audio.data.assign(output_data, output_data + total_elements);
    morphed_audio.sample_rate = processed_source_audio.sample_rate; // Assume output sample rate is same as processed input
    morphed_audio.channels = processed_source_audio.channels; // Assume same channels
    morphed_audio.bit_depth = processed_source_audio.bit_depth; // Assume same bit depth

    // CQC-002: Apply morphing parameters (e.g., intensity, timbre, pitch shift)
    float morph_intensity = 0.0f; // Default to no morphing
    auto intensity_it = morph_params.find("morph_intensity");
    if (intensity_it != morph_params.end()) {
        try {
            morph_intensity = std::stof(intensity_it->second);
            morph_intensity = std::clamp(morph_intensity, 0.0f, 1.0f); // Clamp between 0 and 1
            std::cout << "VoiceMorpher: Applying morph intensity: " << morph_intensity << std::endl;
        } catch (const std::exception& e) {
            std::cerr << "VoiceMorpher: Warning: Invalid morph_intensity parameter: " << e.what() << ". Using default 0.0." << std::endl;
        }
    }

    // Simple blending based on intensity: morphed_audio = (morphed_output * intensity) + (source_audio * (1 - intensity))
    // This assumes morphed_audio.data and processed_source_audio.data have similar lengths.
    // If the model output length differs significantly from input, more complex alignment/resampling would be needed.
    if (morph_intensity > 0.0f && !morphed_audio.data.empty() && !processed_source_audio.data.empty()) {
        size_t min_len = std::min(morphed_audio.data.size(), processed_source_audio.data.size());
        for (size_t i = 0; i < min_len; ++i) {
            morphed_audio.data[i] = (morphed_audio.data[i] * morph_intensity) + (processed_source_audio.data[i] * (1.0f - morph_intensity));
        }
        // If lengths differ, handle remaining part (e.g., just use morphed_audio or pad)
        // For simplicity, we'll just use the shorter length for blending.
        if (morphed_audio.data.size() > min_len) {
            std::cout << "VoiceMorpher: Warning: Morphed audio is longer than source, remaining part not blended." << std::endl;
        } else if (processed_source_audio.data.size() > min_len) {
            std::cout << "VoiceMorpher: Warning: Source audio is longer than morphed, remaining part not blended." << std::endl;
        }
    }

    auto timbre_it = morph_params.find("timbre_strength");
    if (timbre_it != morph_params.end()) {
        std::cout << "VoiceMorpher: Timbre strength parameter '" << timbre_it->second << "' received. (Advanced timbre manipulation logic not implemented in this fix)." << std::endl;
        // Placeholder for more advanced timbre manipulation logic.
        // This would typically involve spectral manipulation or more sophisticated model control.
    }

    std::cout << "VoiceMorpher: Morphed audio generated (samples: " << morphed_audio.data.size() << ")." << std::endl;
    return morphed_audio;
}

} // namespace SynthEcho
