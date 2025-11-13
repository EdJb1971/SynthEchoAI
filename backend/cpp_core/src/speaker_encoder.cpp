#include "speaker_encoder.h"
#include <iostream>
#include <numeric>
#include <stdexcept>
#include <algorithm>

namespace SynthEcho {

// Forward declaration of helper from synth_echo.cpp
extern void get_model_io_info(Ort::Session& session,
                              std::vector<char*>& input_names,
                              std::vector<char*>& output_names,
                              std::vector<std::vector<int64_t>>& input_shapes,
                              std::vector<std::vector<int64_t>>& output_shapes);

SpeakerEncoder::SpeakerEncoder() : is_loaded_(false) {
    audio_processor_ = std::make_unique<AudioProcessor>();
    std::cout << "SpeakerEncoder: Initialized." << std::endl;
}

SpeakerEncoder::~SpeakerEncoder() {
    Ort::AllocatorWithDefaultOptions allocator;
    for (char* name : input_node_names_) {
        allocator.Free(name);
    }
    for (char* name : output_node_names_) {
        allocator.Free(name);
    }
}

bool SpeakerEncoder::load_model(const std::string& model_path, IHardwareAccelerator& accelerator) {
    std::cout << "SpeakerEncoder: Loading model from " << model_path << " using "
              << HardwareConfig::backend_to_string(accelerator.get_current_backend())
              << " backend." << std::endl;
    try {
        session_ = std::make_unique<Ort::Session>(accelerator.get_ort_env(), model_path.c_str(), accelerator.get_session_options());
        get_model_io_info(*session_, input_node_names_, output_node_names_, input_node_shapes_, output_node_shapes_);
        is_loaded_ = true;
        std::cout << "SpeakerEncoder: Model loaded successfully from " << model_path << std::endl;

        // Attempt to infer expected input/output shapes from the loaded model
        if (!input_node_shapes_.empty() && !input_node_shapes_[0].empty()) {
            // Assuming input is [batch_size, sequence_length]
            if (input_node_shapes_[0].size() == 2) {
                expected_input_length_ = input_node_shapes_[0][1];
            }
        }
        if (!output_node_shapes_.empty() && !output_node_shapes_[0].empty()) {
            // Assuming output is [batch_size, embedding_dim]
            if (output_node_shapes_[0].size() == 2) {
                embedding_dimension_ = output_node_shapes_[0][1];
            }
        }
        std::cout << "SpeakerEncoder: Inferred input length: " << expected_input_length_ << ", embedding dimension: " << embedding_dimension_ << std::endl;

        return true;
    } catch (const Ort::Exception& e) {
        std::cerr << "SpeakerEncoder: Error loading model " << model_path << ": " << e.what() << std::endl;
        is_loaded_ = false;
        return false;
    }
}

SpeakerEmbedding SpeakerEncoder::embed_speaker(const AudioData& audio_data) const {
    if (!is_loaded_ || !session_) {
        std::cerr << "SpeakerEncoder: Error: Model not loaded or session invalid." << std::endl;
        return {};
    }
    if (audio_data.data.empty()) {
        std::cerr << "SpeakerEncoder: Error: Empty audio data for embedding." << std::endl;
        return {};
    }

    std::cout << "SpeakerEncoder: Extracting embedding from audio (sample_rate: " << audio_data.sample_rate << ", samples: " << audio_data.data.size() << ")." << std::endl;

    // 1. Preprocess audio: Resample and normalize
    AudioData processed_audio = audio_data;
    if (audio_data.sample_rate != expected_sample_rate_) {
        processed_audio = audio_processor_->resample(audio_data, expected_sample_rate_);
    }
    processed_audio = audio_processor_->normalize(processed_audio, 0.95f); // Normalize to a standard peak

    // Ensure audio is of expected length (e.g., trim or pad)
    std::vector<float> input_audio_buffer = processed_audio.data;
    if (input_audio_buffer.size() > expected_input_length_) {
        input_audio_buffer.resize(expected_input_length_); // Trim
    } else if (input_audio_buffer.size() < expected_input_length_) {
        input_audio_buffer.resize(expected_input_length_, 0.0f); // Pad with zeros
    }

    // 2. Create input tensor
    std::vector<int64_t> input_shape = {1, (int64_t)input_audio_buffer.size()}; // Batch size 1, sequence length
    Ort::MemoryInfo memory_info = Ort::MemoryInfo::CreateCpu(OrtAllocatorType::OrtArenaAllocator, OrtMemType::OrtMemTypeDefault);
    std::vector<Ort::Value> input_tensors;
    input_tensors.push_back(Ort::Value::CreateTensor<float>(memory_info, input_audio_buffer.data(), input_audio_buffer.size(), input_shape.data(), input_shape.size()));

    // 3. Run inference
    std::vector<Ort::Value> output_tensors;
    try {
        output_tensors = session_->Run(Ort::RunOptions{nullptr},
                                       input_node_names_.data(), input_tensors.data(), input_tensors.size(),
                                       output_node_names_.data(), output_node_names_.size());
    } catch (const Ort::Exception& e) {
        std::cerr << "SpeakerEncoder: Error during inference: " << e.what() << std::endl;
        return {};
    }

    // 4. Extract embedding
    if (output_tensors.empty() || output_tensors[0].GetTensorTypeAndShapeInfo().GetElementType() != ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT) {
        std::cerr << "SpeakerEncoder: Error: Invalid or empty output tensor from speaker encoder model." << std::endl;
        return {};
    }

    SpeakerEmbedding embedding;
    const float* output_data = output_tensors[0].GetTensorData<float>();
    auto output_shape = output_tensors[0].GetTensorTypeAndShapeInfo().GetShape();

    if (output_shape.size() != 2 || output_shape[0] != 1) { // Expecting [1, embedding_dim]
        std::cerr << "SpeakerEncoder: Error: Unexpected output shape for speaker embedding." << std::endl;
        return {};
    }

    embedding.data.assign(output_data, output_data + output_shape[1]);
    std::cout << "SpeakerEncoder: Extracted speaker embedding of dimension: " << embedding.data.size() << std::endl;
    return embedding;
}

} // namespace SynthEcho
