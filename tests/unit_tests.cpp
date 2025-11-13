#include "gtest/gtest.h"
#include "synth_echo.h"
#include "onnx_runtime_accelerator.h"
#include "audio_processor.h"
#include "language_processor.h"
#include "speaker_encoder.h"
#include <fstream>
#include <numeric>

// Helper to create dummy ONNX model files for testing loading logic
void create_dummy_onnx_model(const std::string& path) {
    std::ofstream ofs(path, std::ios::binary);
    if (ofs.is_open()) {
        // Write a minimal, invalid ONNX header or just an empty file
        // This is enough to allow Ort::Session to attempt opening it without immediate file-not-found error.
        // Actual model validity is not tested here, only the loading path.
        ofs << "ONNX_DUMMY_MODEL"; 
        ofs.close();
    }
}

// Test fixture for common setup
class SynthEchoTest : public ::testing::Test {
protected:
    void SetUp() override {
        // Create dummy ONNX models for tests that require them
        create_dummy_onnx_model("models/tts_model.onnx");
        create_dummy_onnx_model("models/vocoder_model.onnx");
        create_dummy_onnx_model("models/speaker_encoder.onnx");

        // CQC-010: Create dummy vocabulary file
        std::ofstream vocab_ofs("data/phoneme_vocabulary.txt");
        if (vocab_ofs.is_open()) {
            vocab_ofs << "<pad> 0\n<unk> 1\nSP 4\nAA 5\n";
            vocab_ofs.close();
        }
    }

    void TearDown() override {
        // Clean up dummy files
        std::remove("models/tts_model.onnx");
        std::remove("models/vocoder_model.onnx");
        std::remove("models/speaker_encoder.onnx");
        std::remove("data/phoneme_vocabulary.txt");
    }
};

TEST_F(SynthEchoTest, OnnxRuntimeAcceleratorInitialization)
{
    SynthEcho::OnnxRuntimeAccelerator accelerator;
    SynthEcho::HardwareConfig config;

    // Test CPU backend
    config.backend = SynthEcho::AcceleratorBackend::CPU;
    ASSERT_TRUE(accelerator.initialize(config));
    ASSERT_EQ(accelerator.get_current_backend(), SynthEcho::AcceleratorBackend::CPU);

    // Test unknown backend fallback to CPU
    config.backend = SynthEcho::AcceleratorBackend::UNKNOWN;
    ASSERT_TRUE(accelerator.initialize(config));
    ASSERT_EQ(accelerator.get_current_backend(), SynthEcho::AcceleratorBackend::CPU);

    // Test CUDA (if available, otherwise it should fall back to CPU)
    config.backend = SynthEcho::AcceleratorBackend::CUDA;
    config.device_id = 0;
    config.backend_options["gpu_mem_limit"] = "1024";
    accelerator.initialize(config);
    // Check if CUDA is actually used or if it fell back to CPU
    // This depends on the CI environment, so we just check if it initialized without crashing
    // and that the current_backend is updated correctly (either CUDA or CPU fallback).
    ASSERT_TRUE(accelerator.get_current_backend() == SynthEcho::AcceleratorBackend::CUDA ||
                accelerator.get_current_backend() == SynthEcho::AcceleratorBackend::CPU);

    // Test parsing of backend options (CQC-002)
    config.backend = SynthEcho::AcceleratorBackend::CUDA;
    config.backend_options["gpu_mem_limit"] = "invalid_value"; // Should log a warning, but not crash
    ASSERT_TRUE(accelerator.initialize(config));
}

TEST_F(SynthEchoTest, TTSModelLoading)
{
    SynthEcho::TTSModel tts_model;
    SynthEcho::OnnxRuntimeAccelerator accelerator;
    SynthEcho::HardwareConfig config;
    config.backend = SynthEcho::AcceleratorBackend::CPU;
    accelerator.initialize(config);

    // Test successful model loading
    ASSERT_TRUE(tts_model.load_model("models/tts_model.onnx", accelerator));

    // Test loading non-existent model
    SynthEcho::TTSModel tts_model_fail;
    ASSERT_FALSE(tts_model_fail.load_model("models/non_existent.onnx", accelerator));

    // Test vocabulary loading (CQC-010)
    // The dummy vocab file has <pad>, <unk>, SP, AA
    std::vector<SynthEcho::TextData> text_batch = {{"test", {}, {"SP", "AA"}}};
    // Infer should not crash and should process phonemes based on loaded vocab
    // Actual inference output cannot be verified without a real model
    // but we can check if the input processing logic works.
    std::vector<SynthEcho::MelSpectrogram> mels = tts_model.infer(text_batch);
    // Expect empty mels as the dummy model will fail inference, but the input processing should run.
    ASSERT_TRUE(mels.empty());
}

TEST_F(SynthEchoTest, VocoderModelLoading)
{
    SynthEcho::VocoderModel vocoder_model;
    SynthEcho::OnnxRuntimeAccelerator accelerator;
    SynthEcho::HardwareConfig config;
    config.backend = SynthEcho::AcceleratorBackend::CPU;
    accelerator.initialize(config);

    // Test successful model loading
    ASSERT_TRUE(vocoder_model.load_model("models/vocoder_model.onnx", accelerator));

    // Test loading non-existent model
    SynthEcho::VocoderModel vocoder_model_fail;
    ASSERT_FALSE(vocoder_model_fail.load_model("models/non_existent.onnx", accelerator));

    // Test set_parameters (CQC-005)
    std::map<std::string, std::string> params = {{"channels", "2"}, {"bit_depth", "24"}};
    vocoder_model.set_parameters(params);
    // Cannot directly assert internal state, but the call should not crash.
}

TEST_F(SynthEchoTest, SynthesizerInitializationAndSpeakerEmbedding)
{
    SynthEcho::Synthesizer synthesizer;
    SynthEcho::HardwareConfig hw_config;
    hw_config.backend = SynthEcho::AcceleratorBackend::CPU;

    // Test successful initialization
    ASSERT_TRUE(synthesizer.initialize("models/tts_model.onnx", "models/vocoder_model.onnx", "models/speaker_encoder.onnx", hw_config));

    // Test speaker embedding loading
    SynthEcho::AudioData enrollment_audio;
    enrollment_audio.sample_rate = 16000;
    enrollment_audio.data.resize(16000); // 1 second dummy audio
    std::iota(enrollment_audio.data.begin(), enrollment_audio.data.end(), 0.0f);

    // SpeakerEncoder will return an empty optional if its dummy model doesn't produce an embedding
    // For this test, we just ensure the call doesn't crash and returns a value.
    ASSERT_TRUE(synthesizer.load_speaker_embedding(enrollment_audio));
}

TEST_F(SynthEchoTest, AudioProcessorFunctions)
{
    SynthEcho::AudioProcessor audio_processor;
    SynthEcho::AudioData audio;
    audio.sample_rate = 44100;
    audio.channels = 1;
    audio.data = {0.1f, -0.5f, 0.9f, -0.2f};

    // Test normalize
    SynthEcho::AudioData normalized_audio = audio_processor.normalize(audio, 0.5f);
    ASSERT_EQ(normalized_audio.data.size(), audio.data.size());
    // Check if max absolute value is around target_amplitude (0.5)
    float max_val = 0.0f;
    for (float val : normalized_audio.data) max_val = std::max(max_val, std::abs(val));
    ASSERT_NEAR(max_val, 0.5f, 0.1f); // Allow some floating point error

    // Test resample (basic check for size change)
    SynthEcho::AudioData resampled_audio = audio_processor.resample(audio, 22050);
    ASSERT_NE(resampled_audio.data.size(), 0);
    ASSERT_NE(resampled_audio.data.size(), audio.data.size()); // Should change size
    ASSERT_EQ(resampled_audio.sample_rate, 22050);

    // Test convert_format (no direct output to check, just ensure it runs)
    // This function currently modifies in-memory representation, not file format.
    // A more robust test would involve saving to file and checking header.
    audio_processor.convert_format(audio, SynthEcho::AudioFormat::WAV);
    // No crash means success for this level of testing.
}

TEST_F(SynthEchoTest, LanguageProcessorFunctions)
{
    SynthEcho::LanguageProcessor lang_processor;
    std::string text = "Hello world!";

    // Test tokenize
    std::vector<std::string> tokens = lang_processor.tokenize(text);
    ASSERT_FALSE(tokens.empty());
    ASSERT_EQ(tokens[0], "Hello");
    ASSERT_EQ(tokens[1], "world!");

    // Test phonemize
    std::vector<std::string> phonemes = lang_processor.phonemize(text);
    ASSERT_FALSE(phonemes.empty());
    // The dummy phonemizer returns a fixed set of phonemes for any input
    ASSERT_EQ(phonemes[0], "HH");
    ASSERT_EQ(phonemes[1], "EH");
    ASSERT_EQ(phonemes[2], "L");
}
