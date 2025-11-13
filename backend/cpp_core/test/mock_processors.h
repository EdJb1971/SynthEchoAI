#pragma once
#include "synth_echo.h" // For SpeakerEncoder, AudioProcessor, LanguageProcessor interfaces
#include <gmock/gmock.h>
#include <vector>
#include <string>
#include <optional>

// Mock SpeakerEncoder
class MockSpeakerEncoder : public SynthEcho::SpeakerEncoder {
public:
    MOCK_METHOD(bool, load_model, (const std::string& model_path, SynthEcho::IHardwareAccelerator& accelerator), (override));
    MOCK_METHOD(std::optional<SynthEcho::SpeakerEmbedding>, embed_speaker, (const SynthEcho::AudioData& audio), (override));
};

// Mock AudioProcessor
class MockAudioProcessor : public SynthEcho::AudioProcessor {
public:
    MOCK_METHOD(SynthEcho::AudioData, normalize, (const SynthEcho::AudioData& audio, float target_amplitude), (override));
    MOCK_METHOD(SynthEcho::AudioData, resample, (const SynthEcho::AudioData& audio, unsigned int target_sample_rate), (override));
    MOCK_METHOD(SynthEcho::AudioData, convert_format, (const SynthEcho::AudioData& audio, SynthEcho::AudioFormat target_format), (override));
};

// Mock LanguageProcessor
class MockLanguageProcessor : public SynthEcho::LanguageProcessor {
public:
    MOCK_METHOD(std::vector<std::string>, tokenize, (const std::string& text), (override));
    MOCK_METHOD(std::vector<std::string>, phonemize, (const std::string& text), (override));
};
