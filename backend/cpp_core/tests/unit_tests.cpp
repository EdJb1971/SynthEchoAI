#include "gtest/gtest.h"
#include "synth_echo.h"
#include "audio_processor.h"
#include "voice_morpher.h"
#include "onnx_runtime_accelerator.h"
#include <vector>
#include <numeric>
#include <cmath>
#include <algorithm>

// Test fixture for AudioProcessor
class AudioProcessorTest : public ::testing::Test {
protected:
    SynthEcho::AudioProcessor processor;
    SynthEcho::AudioData dummy_audio;

    void SetUp() override {
        dummy_audio.sample_rate = 16000;
        dummy_audio.channels = 1;
        dummy_audio.bit_depth = 16;
        dummy_audio.data.resize(16000); // 1 second of audio
        std::iota(dummy_audio.data.begin(), dummy_audio.data.end(), 0.0f); // Fill with dummy data
    }
};

// CQC-007: Basic test for AudioProcessor::normalize
TEST_F(AudioProcessorTest, NormalizeAudio) {
    float target_peak = 0.5f;
    SynthEcho::AudioData normalized_audio = processor.normalize(dummy_audio, target_peak);

    // Find max absolute value in normalized audio
    float max_abs_val = 0.0f;
    for (float sample : normalized_audio.data) {
        max_abs_val = std::max(max_abs_val, std::abs(sample));
    }

    // Allow for small floating point inaccuracies
    ASSERT_NEAR(max_abs_val, target_peak, 1e-6);
    ASSERT_EQ(normalized_audio.sample_rate, dummy_audio.sample_rate);
    ASSERT_EQ(normalized_audio.channels, dummy_audio.channels);
    ASSERT_EQ(normalized_audio.bit_depth, dummy_audio.bit_depth);
}

// CQC-007: Basic test for AudioProcessor::resample
TEST_F(AudioProcessorTest, ResampleAudio) {
    size_t target_sample_rate = 8000;
    SynthEcho::AudioData resampled_audio = processor.resample(dummy_audio, target_sample_rate);

    ASSERT_EQ(resampled_audio.sample_rate, target_sample_rate);
    // Check if the number of samples is approximately scaled
    ASSERT_NEAR(resampled_audio.data.size(), dummy_audio.data.size() * (float)target_sample_rate / dummy_audio.sample_rate, 2); // Allow small error
    ASSERT_EQ(resampled_audio.channels, dummy_audio.channels);
    ASSERT_EQ(resampled_audio.bit_depth, dummy_audio.bit_depth);
}

// Test fixture for VoiceMorpher (loading a dummy model)
class VoiceMorpherTest : public ::testing::Test {
protected:
    SynthEcho::VoiceMorpher morpher;
    SynthEcho::OnnxRuntimeAccelerator accelerator;
    SynthEcho::HardwareConfig hw_config;

    void SetUp() override {
        hw_config.backend = SynthEcho::AcceleratorBackend::CPU;
        accelerator.initialize(hw_config);
    }
};

// CQC-007: Test VoiceMorpher model loading with a dummy file
TEST_F(VoiceMorpherTest, LoadDummyModel) {
    // This test expects the dummy ONNX file to exist but not necessarily be a valid model.
    // The load_model function should gracefully handle a non-functional ONNX file by catching Ort::Exception.
    // For this test, we expect it to return false because the dummy file is not a real ONNX model.
    bool loaded = morpher.load_model("models/voice_morpher.onnx", accelerator);
    ASSERT_FALSE(loaded); // Expect failure because it's a dummy file
}

// CQC-007: Test VoiceMorpher morph_voice with dummy data (will likely return empty due to dummy model)
TEST_F(VoiceMorpherTest, MorphVoiceWithDummyData) {
    // This test will likely result in an empty AudioData because the model loading fails.
    // It primarily tests the input validation and error handling path.
    SynthEcho::AudioData source_audio;
    source_audio.sample_rate = 22050;
    source_audio.channels = 1;
    source_audio.bit_depth = 16;
    source_audio.data.resize(22050); // 1 second of dummy audio
    std::iota(source_audio.data.begin(), source_audio.data.end(), 0.0f);

    SynthEcho::SpeakerEmbedding target_embedding;
    target_embedding.data.resize(256); // Dummy embedding
    std::iota(target_embedding.data.begin(), target_embedding.data.end(), 0.0f);

    std::map<std::string, std::string> morph_params = {{"morph_intensity", "0.5"}};

    // Attempt to load the dummy model (expected to fail)
    bool loaded = morpher.load_model("models/voice_morpher.onnx", accelerator);
    ASSERT_FALSE(loaded);

    // Call morph_voice, which should return empty due to model not being loaded
    SynthEcho::AudioData morphed_audio = morpher.morph_voice(source_audio, target_embedding, morph_params);
    ASSERT_TRUE(morphed_audio.data.empty());
}
