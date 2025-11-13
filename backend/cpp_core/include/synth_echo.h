#pragma once

#include "onnx_runtime_accelerator.h"
#include <string>
#include <vector>
#include <map>
#include <memory>
#include <optional>
#include <set>

namespace SynthEcho {

    // Forward declarations
    class IHardwareAccelerator;
    class SpeakerEncoder;
    class AudioProcessor;
    class LanguageProcessor;

    // Data Structures
    struct TextData {
        std::string raw_text;
        std::vector<std::string> tokens;
        std::vector<std::string> phonemes;
    };

    struct MelSpectrogram {
        std::vector<float> data;
        size_t rows; // Number of mel bands
        size_t cols; // Number of frames (sequence length)
    };

    enum class AudioFormat {
        WAV, FLAC, MP3, OGG
    };

    struct AudioData {
        std::vector<float> data;
        unsigned int sample_rate;
        unsigned int channels;
        unsigned int bit_depth;
        AudioFormat format = AudioFormat::WAV; // Default format
    };

    struct SpeakerEmbedding {
        std::vector<float> data;
        // Potentially add metadata like embedding_dim, model_id, etc.
    };

    // Core Components
    class TTSModel {
    public:
        TTSModel();
        ~TTSModel();

        bool load_model(const std::string& model_path, IHardwareAccelerator& accelerator, bool enable_quantization, std::unique_ptr<Ort::Session> test_session = nullptr);
        bool is_loaded() const { return is_loaded_; }
        void set_parameters(const std::map<std::string, std::string>& params);
        void set_speaker_embedding(const SpeakerEmbedding& embedding);
        std::vector<MelSpectrogram> infer(const std::vector<TextData>& text_data_batch);

    protected:
        friend class TTSModelTest; // For unit testing access
        friend class SynthesizerTest; // For unit testing access

        bool is_loaded_;
        std::unique_ptr<Ort::Session> session_;
        std::vector<char*> input_node_names_;
        std::vector<char*> output_node_names_;
        std::vector<std::vector<int64_t>> input_node_shapes_;
        std::vector<std::vector<int64_t>> output_node_shapes_;
        std::map<std::string, std::string> current_params_;
        std::optional<SpeakerEmbedding> speaker_embedding_;
        int speaker_embedding_input_idx_ = -1; // Index of speaker embedding input node, -1 if not found
        bool expects_quantized_input_ = false; // STORY-314: Flag to indicate if model expects quantized inputs

        std::map<std::string, int64_t> phoneme_to_id_map_; // CQC-004: Vocabulary map
        void load_default_vocabulary(); // CQC-004: Helper to load default vocabulary

        // Helper function to get model input/output names and shapes (now a static member for testability)
        static void get_model_io_info_helper(Ort::Session& session,
                                             std::vector<char*>& input_names,
                                             std::vector<char*>& output_names,
                                             std::vector<std::vector<int64_t>>& input_shapes,
                                             std::vector<std::vector<int64_t>>& output_shapes);
    };

    class VocoderModel {
    public:
        VocoderModel();
        ~VocoderModel();

        bool load_model(const std::string& model_path, IHardwareAccelerator& accelerator, bool enable_quantization, std::unique_ptr<Ort::Session> test_session = nullptr);
        bool is_loaded() const { return is_loaded_; }
        void set_parameters(const std::map<std::string, std::string>& params);
        void set_speaker_embedding(const SpeakerEmbedding& embedding);
        std::vector<AudioData> infer(const std::vector<MelSpectrogram>& mel_batch);

    protected:
        friend class VocoderModelTest; // For unit testing access
        friend class SynthesizerTest; // For unit testing access

        bool is_loaded_;
        std::unique_ptr<Ort::Session> session_;
        std::vector<char*> input_node_names_;
        std::vector<char*> output_node_names_;
        std::vector<std::vector<int64_t>> input_node_shapes_;
        std::vector<std::vector<int64_t>> output_node_shapes_;
        std::map<std::string, std::string> current_params_;
        std::optional<SpeakerEmbedding> speaker_embedding_;
        int speaker_embedding_input_idx_ = -1; // Index of speaker embedding input node, -1 if not found
        bool expects_quantized_input_ = false; // STORY-314: Flag to indicate if model expects quantized inputs

        unsigned int output_channels_ = 1; // CQ-005: Configurable output channels
        unsigned int output_bit_depth_ = 16; // CQ-005: Configurable output bit depth

        // Helper function to get model input/output names and shapes (now a static member for testability)
        static void get_model_io_info_helper(Ort::Session& session,
                                             std::vector<char*>& input_names,
                                             std::vector<char*>& output_names,
                                             std::vector<std::vector<int64_t>>& input_shapes,
                                             std::vector<std::vector<int64_t>>& output_shapes);
    };

    class SpeakerEncoder {
    public:
        // For now, a simple mock/stub. Real implementation would load an ONNX model.
        bool load_model(const std::string& model_path, IHardwareAccelerator& accelerator) {
            (void)model_path; // Suppress unused warning
            (void)accelerator;
            std::cout << "SpeakerEncoder: Loading model from " << model_path << std::endl;
            // Simulate loading
            is_loaded_ = true;
            return true;
        }

        std::optional<SpeakerEmbedding> embed_speaker(const AudioData& audio) {
            if (!is_loaded_) {
                std::cerr << "SpeakerEncoder: Error: Model not loaded." << std::endl;
                return {};
            }
            // Simulate embedding generation
            SpeakerEmbedding embedding;
            embedding.data.resize(256); // Example embedding dimension
            std::fill(embedding.data.begin(), embedding.data.end(), 0.5f); // Dummy data
            std::cout << "SpeakerEncoder: Generated dummy speaker embedding." << std::endl;
            return embedding;
        }

    protected:
        friend class SynthesizerTest; // For unit testing access
        bool is_loaded_ = false;
    };

    class AudioProcessor {
    public:
        AudioData normalize(const AudioData& audio, float target_amplitude) {
            AudioData normalized_audio = audio;
            if (audio.data.empty()) return normalized_audio;

            float max_val = 0.0f;
            for (float sample : audio.data) {
                max_val = std::max(max_val, std::abs(sample));
            }

            if (max_val > 0.0f) {
                float scale = target_amplitude / max_val;
                std::transform(normalized_audio.data.begin(), normalized_audio.data.end(), normalized_audio.data.begin(),
                               [scale](float sample){ return sample * scale; });
            }
            std::cout << "AudioProcessor: Audio normalized to target amplitude " << target_amplitude << std::endl;
            return normalized_audio;
        }

        AudioData resample(const AudioData& audio, unsigned int target_sample_rate) {
            AudioData resampled_audio = audio;
            resampled_audio.sample_rate = target_sample_rate;
            // In a real scenario, this would involve a complex resampling algorithm (e.g., using libsamplerate)
            // For demo, just simulate change in size based on ratio
            if (audio.sample_rate > 0) {
                size_t new_size = static_cast<size_t>(audio.data.size() * (static_cast<double>(target_sample_rate) / audio.sample_rate));
                resampled_audio.data.resize(new_size);
            }
            std::cout << "AudioProcessor: Audio resampled to " << target_sample_rate << " Hz." << std::endl;
            return resampled_audio;
        }

        AudioData convert_format(const AudioData& audio, AudioFormat target_format) {
            AudioData converted_audio = audio;
            converted_audio.format = target_format;
            // In a real scenario, this would involve encoding/decoding (e.g., using libsndfile)
            std::cout << "AudioProcessor: Audio converted to format " << static_cast<int>(target_format) << std::endl;
            return converted_audio;
        }
    };

    class LanguageProcessor {
    public:
        std::vector<std::string> tokenize(const std::string& text) {
            std::vector<std::string> tokens;
            std::string current_token;
            for (char c : text) {
                if (std::isspace(c)) {
                    if (!current_token.empty()) {
                        tokens.push_back(current_token);
                        current_token.clear();
                    }
                } else {
                    current_token += c;
                }
            }
            if (!current_token.empty()) {
                tokens.push_back(current_token);
            }
            std::cout << "LanguageProcessor: Text tokenized." << std::endl;
            return tokens;
        }

        std::vector<std::string> phonemize(const std::string& text) {
            // This is a simplified stub. A real phonemizer would use a library like eSpeak-NG or a neural model.
            // For demonstration, we'll convert some common words to simple phoneme sequences.
            std::vector<std::string> phonemes;
            std::string lower_text = text;
            std::transform(lower_text.begin(), lower_text.end(), lower_text.begin(),
                           [](unsigned char c){ return std::tolower(c); });

            if (lower_text.find("hello") != std::string::npos) {
                phonemes.push_back("HH"); phonemes.push_back("EH"); phonemes.push_back("L"); phonemes.push_back("OW");
            } else if (lower_text.find("world") != std::string::npos) {
                phonemes.push_back("W"); phonemes.push_back("ER"); phonemes.push_back("L"); phonemes.push_back("D");
            } else if (lower_text.find("test") != std::string::npos) {
                phonemes.push_back("T"); phonemes.push_back("EH"); phonemes.push_back("S"); phonemes.push_back("T");
            } else if (lower_text.find("sentence") != std::string::npos) {
                phonemes.push_back("S"); phonemes.push_back("EH"); phonemes.push_back("N"); phonemes.push_back("T"); phonemes.push_back("AH"); phonemes.push_back("N"); phonemes.push_back("S");
            } else if (lower_text.find("longer") != std::string::npos) {
                phonemes.push_back("L"); phonemes.push_back("AO"); phonemes.push_back("NG"); phonemes.push_back("G"); phonemes.push_back("ER");
            } else if (lower_text.find("short") != std::string::npos) {
                phonemes.push_back("SH"); phonemes.push_back("AO"); phonemes.push_back("R"); phonemes.push_back("T");
            } else if (lower_text.find("a") != std::string::npos) {
                phonemes.push_back("AH");
            } else {
                // Fallback for unknown words, just split by space and use a dummy phoneme
                std::vector<std::string> tokens = tokenize(text);
                for (const auto& token : tokens) {
                    if (!token.empty()) {
                        phonemes.push_back("UNK"); // Placeholder for unknown phonemes
                    }
                }
            }
            std::cout << "LanguageProcessor: Text phonemized." << std::endl;
            return phonemes;
        }
    };

    class Synthesizer {
    public:
        Synthesizer();
        bool initialize(const std::string& tts_model_path, const std::string& vocoder_model_path, const std::string& speaker_encoder_model_path, const HardwareConfig& hw_config);
        bool load_speaker_embedding(const AudioData& enrollment_audio);
        std::vector<AudioData> synthesize(std::vector<TextData> text_data_batch,
                                          const std::map<std::string, std::string>& tts_params,
                                          const std::map<std::string, std::string>& vocoder_params);

    protected:
        friend class SynthesizerTest; // For unit testing access

        bool is_initialized_;
        std::unique_ptr<IHardwareAccelerator> accelerator_;
        TTSModel tts_model_;
        VocoderModel vocoder_model_;
        std::unique_ptr<SpeakerEncoder> speaker_encoder_;
        std::unique_ptr<AudioProcessor> audio_processor_;
        std::unique_ptr<LanguageProcessor> language_processor_;
        std::optional<SpeakerEmbedding> current_speaker_embedding_;
    };

    void perform_inference();

} // namespace SynthEcho
