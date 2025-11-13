#ifndef AUDIO_PROCESSOR_H
#define AUDIO_PROCESSOR_H

#include "synth_echo.h"
#include <string>
#include <vector>
#include <samplerate.h> 
#include <sndfile.h>    

namespace SynthEcho {

enum class AudioFormat {
    WAV,
    FLAC,
    MP3,
    UNKNOWN
};

// STORY-509: Define C++ API for audio effects parameters.
struct EchoConfig {
    float delay_seconds = 0.5f; // Delay time in seconds
    float decay_factor = 0.6f;  // Feedback amount (0.0 to 1.0)
    float wet_mix = 0.5f;       // Wet/dry mix (0.0 to 1.0)
};

struct ReverbConfig {
    float decay_seconds = 2.0f; // Reverb decay time
    float wet_mix = 0.3f;       // Wet/dry mix
    // CQR-SPRINT13-007 Fix: Make comb filter delays configurable
    // Default values if not explicitly set. These correspond to the original magic numbers.
    std::vector<float> comb_filter_delays_seconds = {0.0297f, 0.0371f, 0.0411f, 0.0437f};
    // CQR-SPRINT13-004, CQR-SPRINT13-005: More complex reverb would have pre-delay, room size, damping, etc.
    // This implementation is simplified for demonstration purposes.
};

struct ChorusConfig {
    float rate_hz = 0.5f;       // LFO rate in Hz
    float depth_ms = 10.0f;     // Modulation depth in milliseconds
    float wet_mix = 0.5f;       // Wet/dry mix
};

struct DRCConfig { // Dynamic Range Compression
    float threshold_db = -20.0f; // Threshold in dB
    float ratio = 4.0f;          // Compression ratio (e.g., 4:1)
    float attack_ms = 10.0f;     // Attack time in milliseconds
    float release_ms = 100.0f;   // Release time in milliseconds
};

struct SpatialAudioConfig {
    float pan_position = 0.0f; // -1.0 (left) to 1.0 (right)
    // CQR-SPRINT13-004, CQR-SPRINT13-005: Full spatial audio would involve HRTF, distance, azimuth, elevation, etc.
    // This implementation is simplified for demonstration purposes (panning only).
};

class AudioProcessor {
public:
    AudioProcessor();

    AudioData resample(const AudioData& input, size_t target_sample_rate) const;
    AudioData normalize(const AudioData& input, float target_peak_amplitude = 0.9f) const;
    AudioData convert_format(const AudioData& input, AudioFormat target_format) const;

    // STORY-402: Implement advanced audio effects: reverb, echo, chorus.
    AudioData apply_echo(const AudioData& input, const EchoConfig& config) const;
    AudioData apply_reverb(const AudioData& input, const ReverbConfig& config) const;
    AudioData apply_chorus(const AudioData& input, const ChorusConfig& config) const;

    // STORY-403: Implement dynamic range compression/limiter.
    AudioData apply_dynamic_range_compression(const AudioData& input, const DRCConfig& config) const;

    // STORY-406: Implement spatial audio processing (simplified panning).
    AudioData apply_spatial_audio(const AudioData& input, const SpatialAudioConfig& config) const;
};

} // namespace SynthEcho

#endif // AUDIO_PROCESSOR_H
