#include "synth_echo.h"
#include "onnx_runtime_accelerator.h" // Include the concrete HAL implementation
#include <iostream>
#include <numeric> // For std::iota
#include <stdexcept> // For std::runtime_error
#include <algorithm> // For std::transform, std::find, std::max_element
#include <string>    // For std::stoi, std::stoul
#include <set>       // For CQC-004 vocabulary

namespace SynthEcho {

    void greet() {
        std::cout << "SynthEcho C++ Core: Initialized." << std::endl;
    }

    // TTSModel Implementations
    TTSModel::TTSModel() : is_loaded_(false) {
        load_default_vocabulary(); // CQC-004: Load default vocabulary
    }

    TTSModel::~TTSModel() {
        // Free allocated input/output node names
        Ort::AllocatorWithDefaultOptions allocator;
        for (char* name : input_node_names_) {
            allocator.Free(name);
        }
        for (char* name : output_node_names_) {
            allocator.Free(name);
        }
    }

    // CQC-004: Helper to populate a more structured default vocabulary
    void TTSModel::load_default_vocabulary() {
        // Example ARPABET-like phonemes and special tokens
        // This is still a simplified demo vocabulary, but more structured than arbitrary ASCII.
        // A real system would load this from a configuration file.
        int64_t id = 0;
        phoneme_to_id_map_["<pad>"] = id++; // Padding token
        phoneme_to_id_map_["<unk>"] = id++; // Unknown token
        phoneme_to_id_map_["<sos>"] = id++; // Start of sequence
        phoneme_to_id_map_["<eos>"] = id++; // End of sequence
        phoneme_to_id_map_[" "] = id++;    // Space/pause

        // Vowels
        phoneme_to_id_map_["AA"] = id++; phoneme_to_id_map_["AE"] = id++; phoneme_to_id_map_["AH"] = id++;
        phoneme_to_id_map_["AO"] = id++; phoneme_to_id_map_["AW"] = id++; phoneme_to_id_map_["AY"] = id++;
        phoneme_to_id_map_["EH"] = id++; phoneme_to_id_map_["ER"] = id++; phoneme_to_id_map_["EY"] = id++;
        phoneme_to_id_map_["IH"] = id++; phoneme_to_id_map_["IY"] = id++; phoneme_to_id_map_["OW"] = id++;
        phoneme_to_id_map_["OY"] = id++; phoneme_to_id_map_["UH"] = id++; phoneme_to_id_map_["UW"] = id++;

        // Consonants
        phoneme_to_id_map_["B"] = id++; phoneme_to_id_map_["CH"] = id++; phoneme_to_id_map_["D"] = id++;
        phoneme_to_id_map_["DH"] = id++; phoneme_to_id_map_["F"] = id++; phoneme_to_id_map_["G"] = id++;
        phoneme_to_id_map_["HH"] = id++; phoneme_to_id_map_["JH"] = id++; phoneme_to_id_map_["K"] = id++;
        phoneme_to_id_map_["L"] = id++; phoneme_to_id_map_["M"] = id++; phoneme_to_id_map_["N"] = id++;
        phoneme_to_id_map_["NG"] = id++; phoneme_to_id_map_["P"] = id++; phoneme_to_id_map_["R"] = id++;
        phoneme_to_id_map_["S"] = id++; phoneme_to_id_map_["SH"] = id++; phoneme_to_id_map_["T"] = id++;
        phoneme_to_id_map_["TH"] = id++; phoneme_to_id_map_["V"] = id++; phoneme_to_id_map_["W"] = id++;
        phoneme_to_id_map_["Y"] = id++; phoneme_to_id_map_["Z"] = id++; phoneme_to_id_map_["ZH"] = id++;

        std::cout << "TTSModel: Default vocabulary loaded with " << phoneme_to_id_map_.size() << " entries." << std::endl;
    }

    // Helper function to get model input/output names and shapes (now a static member for testability)
    void TTSModel::get_model_io_info_helper(Ort::Session& session,
                           std::vector<char*>& input_names,
                           std::vector<char*>& output_names,
                           std::vector<std::vector<int64_t>>& input_shapes,
                           std::vector<std::vector<int64_t>>& output_shapes) {
        Ort::AllocatorWithDefaultOptions allocator;

        // Clear previous info
        for (char* name : input_names) { allocator.Free(name); }
        input_names.clear();
        input_shapes.clear();
        for (char* name : output_names) { allocator.Free(name); }
        output_names.clear();
        output_shapes.clear();

        // Input info
        size_t num_input_nodes = session.GetInputCount();
        input_names.reserve(num_input_nodes);
        input_shapes.reserve(num_input_nodes);
        for (size_t i = 0; i < num_input_nodes; ++i) {
            input_names.push_back(session.GetInputNameAllocated(i, allocator).release());
            Ort::TypeInfo input_type_info = session.GetInputTypeInfo(i);
            auto tensor_info = input_type_info.GetTensorTypeAndShapeInfo();
            input_shapes.push_back(tensor_info.GetShape());
        }

        // Output info
        size_t num_output_nodes = session.GetOutputCount();
        output_names.reserve(num_output_nodes);
        output_shapes.reserve(num_output_nodes);
        for (size_t i = 0; i < num_output_nodes; ++i) {
            output_names.push_back(session.GetOutputNameAllocated(i, allocator).release());
            Ort::TypeInfo output_type_info = session.GetOutputTypeInfo(i);
            auto tensor_info = output_type_info.GetTensorTypeAndShapeInfo();
            output_shapes.push_back(tensor_info.GetShape());
        }
    }

    bool TTSModel::load_model(const std::string& model_path, IHardwareAccelerator& accelerator, bool enable_quantization, std::unique_ptr<Ort::Session> test_session) {
        std::cout << "TTSModel: Loading model from " << model_path << " using "
                  << HardwareConfig::backend_to_string(accelerator.get_current_backend())
                  << " backend." << std::endl;
        expects_quantized_input_ = enable_quantization; // STORY-314: Set quantization flag
        if (expects_quantized_input_) {
            std::cout << "TTSModel: Configured to expect quantized (e.g., INT8) inputs." << std::endl;
        }

        try {
            if (test_session) {
                session_ = std::move(test_session);
            } else {
                session_ = std::make_unique<Ort::Session>(accelerator.get_ort_env(), model_path.c_str(), accelerator.get_session_options());
            }
            TTSModel::get_model_io_info_helper(*session_, input_node_names_, output_node_names_, input_node_shapes_, output_node_shapes_);
            is_loaded_ = true;
            std::cout << "TTSModel: Model loaded successfully from " << model_path << std::endl;

            // SEC-003: Dynamically find the speaker embedding input node
            speaker_embedding_input_idx_ = -1; // Reset
            Ort::AllocatorWithDefaultOptions allocator;
            for (size_t i = 0; i < input_node_names_.size(); ++i) {
                // Need to re-get the name as input_node_names_ stores char* which might be freed by get_model_io_info_helper
                // For robustness, use the session to get the name again for comparison.
                std::string input_name = session_->GetInputNameAllocated(i, allocator).get();
                // Common names for speaker embedding inputs
                if (input_name == "speaker_embedding" || input_name == "speaker_emb" || input_name == "spk_embed") {
                    speaker_embedding_input_idx_ = i;
                    std::cout << "TTSModel: Found speaker embedding input at index " << i << " with name: " << input_name << std::endl;
                    break;
                }
            }
            // CQC-003: Remove the heuristic fallback. If not found, speaker_embedding_input_idx_ remains -1.
            if (speaker_embedding_input_idx_ == -1) {
                std::cout << "TTSModel: Info: Speaker embedding input node not found by common names. If the model requires it, inference might fail or produce unexpected results." << std::endl;
            }

            return true;
        } catch (const Ort::Exception& e) {
            std::cerr << "TTSModel: Error loading model " << model_path << ": " << e.what() << std::endl;
            is_loaded_ = false;
            return false;
        }
    }

    void TTSModel::set_parameters(const std::map<std::string, std::string>& params) {
        current_params_ = params;
        std::cout << "TTSModel: Parameters set: ";
        for (const auto& pair : params) {
            std::cout << pair.first << "=" << pair.second << " ";
        }
        std::cout << std::endl;
    }

    // STORY-203: Set speaker embedding for inference
    void TTSModel::set_speaker_embedding(const SpeakerEmbedding& embedding) {
        speaker_embedding_ = embedding;
        std::cout << "TTSModel: Speaker embedding set." << std::endl;
    }

    // STORY-316: Update TTSModel to accept a batch of TextData and return a batch of MelSpectrograms.
    std::vector<MelSpectrogram> TTSModel::infer(const std::vector<TextData>& text_data_batch) {
        if (!is_loaded_ || !session_) {
            std::cerr << "TTSModel: Error: Model not loaded or session invalid." << std::endl;
            return {};
        }
        if (text_data_batch.empty()) {
            std::cerr << "TTSModel: Error: Empty text data batch for inference." << std::endl;
            return {};
        }

        const size_t batch_size = text_data_batch.size();
        std::cout << "TTSModel: Performing inference for batch of " << batch_size << " texts." << std::endl;

        // 1. Preprocess and pad input_ids for batching
        std::vector<std::vector<int64_t>> batched_input_ids;
        size_t max_seq_len = 0;

        for (const auto& text_data : text_data_batch) {
            std::vector<int64_t> current_input_ids;
            if (!text_data.phonemes.empty()) {
                for (const std::string& phoneme : text_data.phonemes) {
                    auto it = phoneme_to_id_map_.find(phoneme);
                    if (it != phoneme_to_id_map_.end()) {
                        current_input_ids.push_back(it->second);
                    } else {
                        std::cerr << "TTSModel: Warning: Unknown phoneme \"" << phoneme << "\". Mapping to <unk>." << std::endl;
                        current_input_ids.push_back(phoneme_to_id_map_["<unk>"]);
                    }
                }
            } else {
                std::cerr << "TTSModel: Error: No phonemes available for inference in a batch item. Please ensure LanguageProcessor has phonemized the text." << std::endl;
                return {}; // Return empty batch if any item lacks phonemes
            }
            if (current_input_ids.empty()) {
                current_input_ids.push_back(phoneme_to_id_map_["<pad>"]);
            }
            max_seq_len = std::max(max_seq_len, current_input_ids.size());
            batched_input_ids.push_back(current_input_ids);
        }

        // Pad all sequences to max_seq_len
        std::vector<int64_t> flat_input_ids;
        flat_input_ids.reserve(batch_size * max_seq_len);
        for (auto& ids : batched_input_ids) {
            ids.resize(max_seq_len, phoneme_to_id_map_["<pad>"]);
            flat_input_ids.insert(flat_input_ids.end(), ids.begin(), ids.end());
        }

        // Prepare input tensors
        // CQC-006: Use OrtMemTypeCPUInput for host-pinned memory for potential GPU transfer optimization
        Ort::MemoryInfo memory_info = Ort::MemoryInfo::CreateCpu(OrtAllocatorType::OrtArenaAllocator, OrtMemType::OrtMemTypeCPUInput);
        std::vector<Ort::Value> input_tensors;
        std::vector<const char*> current_input_node_names_const;

        // First input: text/phoneme IDs (batched)
        std::vector<int64_t> text_input_shape = {(int64_t)batch_size, (int64_t)max_seq_len}; 
        input_tensors.push_back(Ort::Value::CreateTensor<int64_t>(memory_info, flat_input_ids.data(), flat_input_ids.size(), text_input_shape.data(), text_input_shape.size()));
        current_input_node_names_const.push_back(input_node_names_[0]);

        // STORY-203, SEC-003: Add speaker embedding as an additional input if available, repeated for batch
        // CQC-003: Only add speaker embedding if speaker_embedding_input_idx_ is valid (not -1)
        if (speaker_embedding_.has_value() && speaker_embedding_input_idx_ != -1 && speaker_embedding_input_idx_ < input_node_names_.size()) {
            std::vector<float> batched_embedding_data;
            batched_embedding_data.reserve(batch_size * speaker_embedding_->data.size());
            for (size_t i = 0; i < batch_size; ++i) {
                batched_embedding_data.insert(batched_embedding_data.end(), speaker_embedding_->data.begin(), speaker_embedding_->data.end());
            }
            std::vector<int64_t> embedding_shape = {(int64_t)batch_size, (int64_t)speaker_embedding_->data.size()};
            input_tensors.push_back(Ort::Value::CreateTensor<float>(memory_info, batched_embedding_data.data(), batched_embedding_data.size(), embedding_shape.data(), embedding_shape.size()));
            current_input_node_names_const.push_back(input_node_names_[speaker_embedding_input_idx_]);
        }

        // Run inference
        std::vector<Ort::Value> output_tensors;
        try {
            output_tensors = session_->Run(Ort::RunOptions{nullptr},
                                           current_input_node_names_const.data(), input_tensors.data(), input_tensors.size(),
                                           output_node_names_.data(), output_node_names_.size());
        } catch (const Ort::Exception& e) {
            std::cerr << "TTSModel: Error during inference: " << e.what() << std::endl;
            return {};
        }

        // Assuming one output tensor for mel-spectrogram
        if (output_tensors.empty() || output_tensors[0].GetTensorTypeAndShapeInfo().GetElementType() != ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT) {
            std::cerr << "TTSModel: Error: Invalid or empty output tensor from TTS model." << std::endl;
            return {};
        }

        std::vector<MelSpectrogram> result_mels;
        const float* output_data_ptr = output_tensors[0].GetTensorData<float>();
        auto output_shape = output_tensors[0].GetTensorTypeAndShapeInfo().GetShape();

        if (output_shape.size() < 3 || output_shape[0] != batch_size) { 
            std::cerr << "TTSModel: Error: Unexpected output shape for batched mel-spectrogram." << std::endl;
            return {};
        }
        
        // Assuming output_shape is [batch_size, num_mels, sequence_length]
        size_t num_mels = output_shape[1];
        size_t mel_seq_len = output_shape[2];
        size_t single_mel_elements = num_mels * mel_seq_len;

        for (size_t i = 0; i < batch_size; ++i) {
            MelSpectrogram mel;
            mel.rows = num_mels;
            mel.cols = mel_seq_len;
            mel.data.assign(output_data_ptr + i * single_mel_elements, output_data_ptr + (i + 1) * single_mel_elements);
            result_mels.push_back(mel);
        }

        std::cout << "TTSModel: Generated " << batch_size << " mel-spectrograms." << std::endl;
        return result_mels;
    }

    // VocoderModel Implementations
    VocoderModel::VocoderModel() : is_loaded_(false) {}

    VocoderModel::~VocoderModel() {
        // Free allocated input/output node names
        Ort::AllocatorWithDefaultOptions allocator;
        for (char* name : input_node_names_) {
            allocator.Free(name);
        }
        for (char* name : output_node_names_) {
            allocator.Free(name);
        }
    }

    // Helper function to get model input/output names and shapes (now a static member for testability)
    void VocoderModel::get_model_io_info_helper(Ort::Session& session,
                           std::vector<char*>& input_names,
                           std::vector<char*>& output_names,
                           std::vector<std::vector<int64_t>>& input_shapes,
                           std::vector<std::vector<int64_t>>& output_shapes) {
        Ort::AllocatorWithDefaultOptions allocator;

        // Clear previous info
        for (char* name : input_names) { allocator.Free(name); }
        input_names.clear();
        input_shapes.clear();
        for (char* name : output_names) { allocator.Free(name); }
        output_names.clear();
        output_shapes.clear();

        // Input info
        size_t num_input_nodes = session.GetInputCount();
        input_names.reserve(num_input_nodes);
        input_shapes.reserve(num_input_nodes);
        for (size_t i = 0; i < num_input_nodes; ++i) {
            input_names.push_back(session.GetInputNameAllocated(i, allocator).release());
            Ort::TypeInfo input_type_info = session.GetInputTypeInfo(i);
            auto tensor_info = input_type_info.GetTensorTypeAndShapeInfo();
            input_shapes.push_back(tensor_info.GetShape());
        }

        // Output info
        size_t num_output_nodes = session.GetOutputCount();
        output_names.reserve(num_output_nodes);
        output_shapes.reserve(num_output_nodes);
        for (size_t i = 0; i < num_output_nodes; ++i) {
            output_names.push_back(session.GetOutputNameAllocated(i, allocator).release());
            Ort::TypeInfo output_type_info = session.GetOutputTypeTypeInfo(i);
            auto tensor_info = output_type_info.GetTensorTypeAndShapeInfo();
            output_shapes.push_back(tensor_info.GetShape());
        }
    }

    bool VocoderModel::load_model(const std::string& model_path, IHardwareAccelerator& accelerator, bool enable_quantization, std::unique_ptr<Ort::Session> test_session) {
        std::cout << "VocoderModel: Loading model from " << model_path << " using "
                  << HardwareConfig::backend_to_string(accelerator.get_current_backend())
                  << " backend." << std::endl;
        expects_quantized_input_ = enable_quantization; // STORY-314: Set quantization flag
        if (expects_quantized_input_) {
            std::cout << "VocoderModel: Configured to expect quantized (e.g., INT8) inputs." << std::endl;
        }

        try {
            if (test_session) {
                session_ = std::move(test_session);
            } else {
                session_ = std::make_unique<Ort::Session>(accelerator.get_ort_env(), model_path.c_str(), accelerator.get_session_options());
            }
            VocoderModel::get_model_io_info_helper(*session_, input_node_names_, output_node_names_, input_node_shapes_, output_node_shapes_);
            is_loaded_ = true;
            std::cout << "VocoderModel: Model loaded successfully from " << model_path << std::endl;

            // SEC-004: Dynamically find the speaker embedding input node
            speaker_embedding_input_idx_ = -1; // Reset
            Ort::AllocatorWithDefaultOptions allocator;
            for (size_t i = 0; i < input_node_names_.size(); ++i) {
                std::string input_name = session_->GetInputNameAllocated(i, allocator).get();
                // Common names for speaker embedding inputs
                if (input_name == "speaker_embedding" || input_name == "speaker_emb" || input_name == "spk_embed") {
                    speaker_embedding_input_idx_ = i;
                    std::cout << "VocoderModel: Found speaker embedding input at index " << i << " with name: " << input_name << std::endl;
                    break;
                }
            }
            // CQC-003: Remove the heuristic fallback. If not found, speaker_embedding_input_idx_ remains -1.
            if (speaker_embedding_input_idx_ == -1) {
                std::cout << "VocoderModel: Info: Speaker embedding input node not found by common names. If the model requires it, inference might fail or produce unexpected results." << std::endl;
            }

            return true;
        } catch (const Ort::Exception& e) {
            std::cerr << "VocoderModel: Error loading model " << model_path << ": " << e.what() << std::endl;
            is_loaded_ = false;
            return false;
        }
    }

    // CQ-005: set_parameters now configures channels and bit_depth.
    void VocoderModel::set_parameters(const std::map<std::string, std::string>& params) {
        current_params_ = params;
        std::cout << "VocoderModel: Parameters set: ";
        for (const auto& pair : params) {
            std::cout << pair.first << "=" << pair.second << " ";
            if (pair.first == "channels") {
                try { output_channels_ = std::stoul(pair.second); } catch (const std::exception& e) { std::cerr << "Warning: Invalid channels param: " << e.what() << ". Using default: " << output_channels_ << std::endl; } // CQC-002
            } else if (pair.first == "bit_depth") {
                try { output_bit_depth_ = std::stoul(pair.second); } catch (const std::exception& e) { std::cerr << "Warning: Invalid bit_depth param: " << e.what() << ". Using default: " << output_bit_depth_ << std::endl; } // CQC-002
            }
        }
        std::cout << std::endl;
    }

    // STORY-203: Set speaker embedding for inference
    void VocoderModel::set_speaker_embedding(const SpeakerEmbedding& embedding) {
        speaker_embedding_ = embedding;
        std::cout << "VocoderModel: Speaker embedding set." << std::endl;
    }

    // STORY-316: Update VocoderModel to accept a batch of MelSpectrograms and return a batch of AudioData.
    std::vector<AudioData> VocoderModel::infer(const std::vector<MelSpectrogram>& mel_batch) {
        if (!is_loaded_ || !session_) {
            std::cerr << "VocoderModel: Error: Model not loaded or session invalid." << std::endl;
            return {};
        }
        if (mel_batch.empty()) {
            std::cerr << "VocoderModel: Error: Empty mel-spectrogram batch input." << std::endl;
            return {};
        }

        const size_t batch_size = mel_batch.size();
        std::cout << "VocoderModel: Performing inference on batch of " << batch_size << " mel-spectrograms." << std::endl;

        // 1. Preprocess and pad mel-spectrograms for batching
        size_t max_mel_cols = 0;
        size_t num_mels = 0; // Assuming all mels in batch have same num_mels (rows)

        for (const auto& mel : mel_batch) {
            if (mel.data.empty()) {
                std::cerr << "VocoderModel: Error: Empty mel-spectrogram in batch item." << std::endl;
                return {};
            }
            max_mel_cols = std::max(max_mel_cols, mel.cols);
            if (num_mels == 0) num_mels = mel.rows; // Set num_mels from first item
            else if (num_mels != mel.rows) {
                std::cerr << "VocoderModel: Error: Mel-spectrograms in batch have inconsistent 'rows' (num_mels)." << std::endl;
                return {};
            }
        }

        std::vector<float> flat_mel_data;
        flat_mel_data.reserve(batch_size * num_mels * max_mel_cols);
        for (const auto& mel : mel_batch) {
            // CQC-007: Optimized padding logic
            std::vector<float> padded_mel_data(num_mels * max_mel_cols, 0.0f); // Initialize directly with padded size
            for (size_t r = 0; r < num_mels; ++r) {
                std::copy(mel.data.begin() + r * mel.cols, 
                          mel.data.begin() + (r + 1) * mel.cols, 
                          padded_mel_data.begin() + r * max_mel_cols);
            }
            flat_mel_data.insert(flat_mel_data.end(), padded_mel_data.begin(), padded_mel_data.end());
        }

        // Create input tensor from MelSpectrogram data
        std::vector<int64_t> mel_input_shape = {(int64_t)batch_size, (int64_t)num_mels, (int64_t)max_mel_cols}; // Batch size, num_mels, sequence_length
        
        // CQC-006: Use OrtMemTypeCPUInput for host-pinned memory for potential GPU transfer optimization
        Ort::MemoryInfo memory_info = Ort::MemoryInfo::CreateCpu(OrtAllocatorType::OrtArenaAllocator, OrtMemType::OrtMemTypeCPUInput);
        std::vector<Ort::Value> input_tensors;
        std::vector<const char*> current_input_node_names_const;

        // First input: mel-spectrogram (batched)
        input_tensors.push_back(Ort::Value::CreateTensor<float>(memory_info, flat_mel_data.data(), flat_mel_data.size(), mel_input_shape.data(), mel_input_shape.size()));
        current_input_node_names_const.push_back(input_node_names_[0]);

        // STORY-203, SEC-004: Add speaker embedding as an additional input if available, repeated for batch
        // CQC-003: Only add speaker embedding if speaker_embedding_input_idx_ is valid (not -1)
        if (speaker_embedding_.has_value() && speaker_embedding_input_idx_ != -1 && speaker_embedding_input_idx_ < input_node_names_.size()) {
            std::vector<float> batched_embedding_data;
            batched_embedding_data.reserve(batch_size * speaker_embedding_->data.size());
            for (size_t i = 0; i < batch_size; ++i) {
                batched_embedding_data.insert(batched_embedding_data.end(), speaker_embedding_->data.begin(), speaker_embedding_->data.end());
            }
            std::vector<int64_t> embedding_shape = {(int64_t)batch_size, (int64_t)speaker_embedding_->data.size()};
            input_tensors.push_back(Ort::Value::CreateTensor<float>(memory_info, batched_embedding_data.data(), batched_embedding_data.size(), embedding_shape.data(), embedding_shape.size()));
            current_input_node_names_const.push_back(input_node_names_[speaker_embedding_input_idx_]);
        }

        // Run inference
        std::vector<Ort::Value> output_tensors;
        try {
            output_tensors = session_->Run(Ort::RunOptions{nullptr},
                                           current_input_node_names_const.data(), input_tensors.data(), input_tensors.size(),
                                           output_node_names_.data(), output_node_names_.size());
        } catch (const Ort::Exception& e) {
            std::cerr << "VocoderModel: Error during inference: " << e.what() << std::endl;
            return {};
        }

        // Assuming one output tensor for audio waveform
        if (output_tensors.empty() || output_tensors[0].GetTensorTypeAndShapeInfo().GetElementType() != ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT) {
            std::cerr << "VocoderModel: Error: Invalid or empty output tensor from Vocoder model." << std::endl;
            return {};
        }

        std::vector<AudioData> result_audios;
        const float* output_data_ptr = output_tensors[0].GetTensorData<float>();
        auto output_shape = output_tensors[0].GetTensorTypeAndShapeInfo().GetShape();

        if (output_shape.size() < 2 || output_shape[0] != batch_size) { 
            std::cerr << "VocoderModel: Error: Unexpected output shape for batched audio waveform." << std::endl;
            return {};
        }

        size_t single_audio_elements = 1;
        for (size_t i = 1; i < output_shape.size(); ++i) { // Calculate elements per single audio (excluding batch dim)
            single_audio_elements *= output_shape[i];
        }

        for (size_t i = 0; i < batch_size; ++i) {
            AudioData audio;
            audio.data.assign(output_data_ptr + i * single_audio_elements, output_data_ptr + (i + 1) * single_audio_elements);
            
            // CQ-005: Make sample rate, channels, and bit_depth configurable via vocoder_params
            audio.sample_rate = 22050; // Default sample rate
            auto it_sr = current_params_.find("sample_rate");
            if (it_sr != current_params_.end()) {
                try {
                    audio.sample_rate = std::stoul(it_sr->second);
                } catch (const std::exception& e) {
                    std::cerr << "VocoderModel: Warning: Could not parse sample_rate parameter: " << e.what() << ". Using default: " << audio.sample_rate << std::endl;
                }
            }
            audio.channels = output_channels_; // Use configured value
            audio.bit_depth = output_bit_depth_; // Use configured value
            result_audios.push_back(audio);
        }

        std::cout << "VocoderModel: Generated " << batch_size << " audio waveforms." << std::endl;
        return result_audios;
    }

    // Synthesizer Implementations
    Synthesizer::Synthesizer() : is_initialized_(false) {}

    bool Synthesizer::initialize(const std::string& tts_model_path, const std::string& vocoder_model_path, const std::string& speaker_encoder_model_path, const HardwareConfig& hw_config) {
        std::cout << "Synthesizer: Initializing with TTS model: " << tts_model_path
                  << ", Vocoder model: " << vocoder_model_path
                  << ", Speaker Encoder model: " << speaker_encoder_model_path
                  << ", Hardware Backend: " << HardwareConfig::backend_to_string(hw_config.backend)
                  << (hw_config.enable_quantization ? ", Quantization Enabled" : "") << std::endl;

        // Initialize the Hardware Abstraction Layer
        accelerator_ = std::make_unique<OnnxRuntimeAccelerator>();
        if (!accelerator_->initialize(hw_config)) {
            std::cerr << "Synthesizer: Failed to initialize hardware accelerator." << std::endl;
            return false;
        }

        // Load models using the initialized accelerator, passing quantization flag
        if (!tts_model_.load_model(tts_model_path, *accelerator_, hw_config.enable_quantization, nullptr)) {
            std::cerr << "Synthesizer: Failed to load TTS model." << std::endl;
            return false;
        }
        if (!vocoder_model_.load_model(vocoder_model_path, *accelerator_, hw_config.enable_quantization, nullptr)) {
            std::cerr << "Synthesizer: Failed to load Vocoder model." << std::endl;
            return false;
        }

        // STORY-203: Initialize Speaker Encoder
        speaker_encoder_ = std::make_unique<SpeakerEncoder>();
        if (!speaker_encoder_->load_model(speaker_encoder_model_path, *accelerator_)) {
            std::cerr << "Synthesizer: Failed to load Speaker Encoder model." << std::endl;
            return false;
        }

        // Initialize audio and language processors
        audio_processor_ = std::make_unique<AudioProcessor>();
        language_processor_ = std::make_unique<LanguageProcessor>();

        is_initialized_ = true;
        std::cout << "Synthesizer: Initialized successfully." << std::endl;
        return true;
    }

    // STORY-203: Method to load speaker embedding from audio
    bool Synthesizer::load_speaker_embedding(const AudioData& enrollment_audio) {
        if (!is_initialized_ || !speaker_encoder_) {
            std::cerr << "Synthesizer: Error: Not initialized or speaker encoder not loaded." << std::endl;
            return false;
        }
        std::cout << "Synthesizer: Loading speaker embedding from enrollment audio." << std::endl;
        current_speaker_embedding_ = speaker_encoder_->embed_speaker(enrollment_audio);
        return current_speaker_embedding_.has_value();
    }

    // STORY-316: Update Synthesizer to accept a batch of TextData and return a batch of AudioData.
    std::vector<AudioData> Synthesizer::synthesize(std::vector<TextData> text_data_batch, 
                                          const std::map<std::string, std::string>& tts_params,
                                          const std::map<std::string, std::string>& vocoder_params) {
        if (!is_initialized_) {
            std::cerr << "Synthesizer: Error: Not initialized. Call initialize() first." << std::endl;
            return {};
        }
        if (text_data_batch.empty()) {
            std::cerr << "Synthesizer: Error: Empty text data batch for synthesis." << std::endl;
            return {};
        }

        std::cout << "Synthesizer: Starting batch synthesis for " << text_data_batch.size() << " texts." << std::endl;

        // Pre-process text for each item in the batch
        for (auto& text_data : text_data_batch) {
            if (text_data.tokens.empty()) {
                text_data.tokens = language_processor_->tokenize(text_data.raw_text);
            }
            // CQC-003: Ensure phonemes are always generated before calling TTSModel::infer
            if (text_data.phonemes.empty()) {
                text_data.phonemes = language_processor_->phonemize(text_data.raw_text);
                if (text_data.phonemes.empty()) {
                    std::cerr << "Synthesizer: Error: Phonemization failed for text: \"" << text_data.raw_text << "\"" << std::endl;
                    return {};
                }
            }
        }

        // STORY-203: Pass current speaker embedding to TTS and Vocoder models
        if (current_speaker_embedding_.has_value()) {
            tts_model_.set_speaker_embedding(current_speaker_embedding_.value());
            vocoder_model_.set_speaker_embedding(current_speaker_embedding_.value());
        } else {
            // Clear any previously set embedding if no current one is active
            // This is important if a previous synthesis used an embedding and the current one doesn't.
            tts_model_.set_speaker_embedding({});
            vocoder_model_.set_speaker_embedding({});
        }

        // Set TTS parameters
        if (!tts_params.empty()) {
            tts_model_.set_parameters(tts_params);
        }

        // 1. TTS Inference (Batch of TextData -> Batch of MelSpectrogram)
        std::vector<MelSpectrogram> mel_batch = tts_model_.infer(text_data_batch);
        if (mel_batch.empty()) {
            std::cerr << "Synthesizer: TTS inference failed, no mel-spectrograms generated." << std::endl;
            return {};
        }

        // Set Vocoder parameters
        if (!vocoder_params.empty()) {
            vocoder_model_.set_parameters(vocoder_params);
        }

        // 2. Vocoder Inference (Batch of MelSpectrogram -> Batch of AudioData)
        std::vector<AudioData> audio_batch = vocoder_model_.infer(mel_batch);
        if (audio_batch.empty()) {
            std::cerr << "Synthesizer: Vocoder inference failed, no audio generated." << std::endl;
            return {};
        }

        std::cout << "Synthesizer: Batch synthesis complete. Generated " << audio_batch.size() << " audio waveforms." << std::endl;
        return audio_batch;
    }

    // STORY-506: Update perform_inference to use new data structures.
    void perform_inference() {
        std::cout << "SynthEcho C++ Core: Initiating end-to-end TTS-to-Audio synthesis demo." << std::endl;
        Synthesizer synthesizer;

        HardwareConfig hw_config;
        std::vector<std::string> available_providers = Ort::GetAvailableProviders();
        if (std::find(available_providers.begin(), available_providers.end(), "CUDAExecutionProvider") != available_providers.end()) {
            hw_config.backend = AcceleratorBackend::CUDA;
            hw_config.device_id = 0; // Use default CUDA device 0
            hw_config.backend_options["cudnn_conv_algo_search"] = "HEURISTIC";
            hw_config.backend_options["gpu_mem_limit"] = "2147483648"; // 2GB
            std::cout << "Detected CUDA. Attempting to use CUDA backend." << std::endl;
        } else {
            hw_config.backend = AcceleratorBackend::CPU;
            std::cout << "CUDA not detected. Using CPU backend." << std::endl;
        }
        
        // STORY-314: Demonstrate enabling quantization (for models that support it)
        hw_config.enable_quantization = true; // CQC-008: Uncommented to demonstrate quantization flag
        if (hw_config.enable_quantization) {
            std::cout << "HardwareConfig: Quantization enabled for inference (requires a quantized ONNX model)." << std::endl;
        }

        std::cout << "Available ONNX Runtime Execution Providers: ";
        for (const auto& provider : available_providers) {
            std::cout << provider << " ";
        }
        std::cout << std::endl;

        // STORY-203: Initialize Synthesizer with speaker encoder model path
        if (synthesizer.initialize("models/tts_model.onnx", "models/vocoder_model.onnx", "models/speaker_encoder.onnx", hw_config)) {
            // Create dummy enrollment audio for speaker embedding
            AudioData enrollment_audio;
            enrollment_audio.sample_rate = 16000;
            enrollment_audio.channels = 1;
            enrollment_audio.bit_depth = 16;
            enrollment_audio.data.resize(16000 * 3); // 3 seconds of dummy audio
            std::iota(enrollment_audio.data.begin(), enrollment_audio.data.end(), 0.0f);

            // STORY-203: Load speaker embedding from enrollment audio
            if (synthesizer.load_speaker_embedding(enrollment_audio)) {
                std::cout << "SynthEcho C++ Core: Speaker embedding successfully loaded for cloning." << std::endl;
            } else {
                std::cerr << "SynthEcho C++ Core: Failed to load speaker embedding." << std::endl;
            }

            // STORY-316: Demonstrate dynamic batching with multiple sentences
            std::vector<TextData> input_texts_batch;
            input_texts_batch.push_back({"Hello, this is the first sentence in the batch.", {}, {}});
            input_texts_batch.push_back({"And this is the second, slightly longer sentence.", {}, {}});
            input_texts_batch.push_back({"A third, short phrase.", {}, {}});

            std::map<std::string, std::string> tts_params = {{"speaker_id", "default"}, {"speed", "1.0"}};
            std::map<std::string, std::string> vocoder_params = {{"gain", "1.0"}, {"sample_rate", "22050"}, {"channels", "1"}, {"bit_depth", "16"}};
            
            std::vector<AudioData> result_audio_batch = synthesizer.synthesize(input_texts_batch, tts_params, vocoder_params);

            if (!result_audio_batch.empty()) {
                std::cout << "SynthEcho C++ Core: Successfully synthesized a batch of " << result_audio_batch.size() << " audio waveforms." << std::endl;
                for (size_t i = 0; i < result_audio_batch.size(); ++i) {
                    const auto& audio = result_audio_batch[i];
                    std::cout << "  Audio " << i+1 << ": Samples: " << audio.data.size() << ", Sample rate: " << audio.sample_rate << ", Channels: " << audio.channels << ", Bit Depth: " << audio.bit_depth << std::endl;

                    // Demonstrate audio processing functions on each item in the batch
                    std::cout << "  Audio " << i+1 << ": Demonstrating audio post-processing..." << std::endl;
                    AudioData normalized_audio = synthesizer.audio_processor_->normalize(audio, 0.8f);
                    // std::cout << "  Audio " << i+1 << ": Audio normalized. Max amplitude after normalization: " << *std::max_element(normalized_audio.data.begin(), normalized_audio.data.end(), [](float a, float b){ return std::abs(a) < std::abs(b); }) << std::endl;

                    AudioData resampled_audio = synthesizer.audio_processor_->resample(normalized_audio, 16000);
                    std::cout << "  Audio " << i+1 << ": Audio resampled to " << resampled_audio.sample_rate << " Hz. New size: " << resampled_audio.data.size() << " samples." << std::endl;

                    synthesizer.audio_processor_->convert_format(resampled_audio, AudioFormat::FLAC);
                    std::cout << "  Audio " << i+1 << ": Audio converted to FLAC format (in-memory)." << std::endl;
                }

            } else {
                std::cerr << "SynthEcho C++ Core: Audio batch synthesis failed." << std::endl;
            }
        } else {
            std::cerr << "SynthEcho C++ Core: Synthesizer initialization failed." << std::endl;
        }
    }

} // namespace SynthEcho
