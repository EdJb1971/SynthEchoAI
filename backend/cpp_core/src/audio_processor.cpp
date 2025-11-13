#include "audio_processor.h"
#include <iostream>
#include <cmath>     // For std::abs, std::max, std::sin, std::cos, std::pow, std::log10
#include <numeric>   // For std::accumulate
#include <algorithm> // For std::transform, std::max_element, std::min, std::max
#include <vector>
#include <cstring> // For memcpy
#include <numbers>   // For std::numbers::pi (C++20)
#include <sstream> // For parsing reverb delays

namespace SynthEcho {

// SEC-SPRINT13-001 Fix: Robust Virtual I/O implementation for libsndfile
// This struct manages an in-memory buffer and its current read/write position
struct VirtualFileBuffer {
    std::vector<char> buffer;
    sf_count_t current_pos = 0;

    // Static callback functions for libsndfile's SF_VIRTUAL_IO
    static sf_count_t get_filelen_callback(void *user_data) {
        VirtualFileBuffer* self = static_cast<VirtualFileBuffer*>(user_data);
        return static_cast<sf_count_t>(self->buffer.size());
    }

    static sf_count_t seek_callback(sf_count_t offset, int whence, void *user_data) {
        VirtualFileBuffer* self = static_cast<VirtualFileBuffer*>(user_data);
        sf_count_t new_pos = self->current_pos;

        switch (whence) {
            case SEEK_SET:
                new_pos = offset;
                break;
            case SEEK_CUR:
                new_pos = self->current_pos + offset;
                break;
            case SEEK_END:
                new_pos = static_cast<sf_count_t>(self->buffer.size()) + offset;
                break;
            default:
                return -1; // Invalid whence
        }

        // Ensure new_pos is within valid bounds
        if (new_pos < 0) {
            new_pos = 0;
        } else if (new_pos > static_cast<sf_count_t>(self->buffer.size())) {
            // If seeking past end, extend buffer with zeros or clamp to end
            // For writing, extending is fine. For reading, clamp to end.
            // Here, we'll allow extending for write operations implicitly by `write_callback`
            // but for `seek` itself, we'll clamp to current size for consistency.
            new_pos = static_cast<sf_count_t>(self->buffer.size());
        }
        
        self->current_pos = new_pos;
        return self->current_pos;
    }

    static sf_count_t read_callback(void *ptr, sf_count_t count, void *user_data) {
        VirtualFileBuffer* self = static_cast<VirtualFileBuffer*>(user_data);
        sf_count_t bytes_available = static_cast<sf_count_t>(self->buffer.size()) - self->current_pos;
        sf_count_t bytes_to_read = std::min(count, bytes_available);

        if (bytes_to_read > 0) {
            std::memcpy(ptr, self->buffer.data() + self->current_pos, bytes_to_read);
            self->current_pos += bytes_to_read;
        }
        return bytes_to_read;
    }

    static sf_count_t write_callback(const void *ptr, sf_count_t count, void *user_data) {
        VirtualFileBuffer* self = static_cast<VirtualFileBuffer*>(user_data);
        // If current_pos + count exceeds buffer size, resize
        if (self->current_pos + count > static_cast<sf_count_t>(self->buffer.size())) {
            self->buffer.resize(self->current_pos + count);
        }
        std::memcpy(self->buffer.data() + self->current_pos, ptr, count);
        self->current_pos += count;
        return count;
    }

    static sf_count_t tell_callback(void *user_data) {
        VirtualFileBuffer* self = static_cast<VirtualFileBuffer*>(user_data);
        return self->current_pos;
    }
};


AudioProcessor::AudioProcessor() {
    std::cout << "AudioProcessor: Initialized." << std::endl;
}

AudioData AudioProcessor::resample(const AudioData& input, size_t target_sample_rate) const {
    if (input.sample_rate == target_sample_rate) {
        std::cout << "AudioProcessor: No resampling needed, target sample rate is the same." << std::endl;
        return input; // No change needed
    }

    std::cout << "AudioProcessor: Resampling audio from " << input.sample_rate
              << " Hz to " << target_sample_rate << " Hz." << std::endl;

    if (input.data.empty()) {
        AudioData output = input;
        output.data.clear();
        output.sample_rate = target_sample_rate;
        return output;
    }

    SRC_DATA src_data;
    src_data.data_in = input.data.data();
    src_data.input_frames = input.data.size() / input.channels;
    src_data.data_out = nullptr; // Will be allocated by src_process
    src_data.output_frames = 0;
    src_data.src_ratio = static_cast<double>(target_sample_rate) / input.sample_rate;
    src_data.end_of_input = 0;

    // Estimate output size to pre-allocate memory
    size_t estimated_output_frames = static_cast<size_t>(std::ceil(input.data.size() / input.channels * src_data.src_ratio));
    std::vector<float> output_buffer(estimated_output_frames * input.channels);
    src_data.data_out = output_buffer.data();
    src_data.output_frames = estimated_output_frames;

    int error = 0;
    SRC_STATE* src_state = src_new(SRC_SINC_MEDIUM_QUALITY, input.channels, &error);

    if (error != 0) {
        std::cerr << "AudioProcessor: Error creating resampler state: " << src_strerror(error) << std::endl;
        return input; // Return original on error
    }

    error = src_process(src_state, &src_data);
    src_delete(src_state);

    if (error != 0) {
        std::cerr << "AudioProcessor: Error during resampling: " << src_strerror(error) << std::endl;
        return input; // Return original on error
    }

    AudioData output = input;
    output.sample_rate = target_sample_rate;
    output.data.assign(output_buffer.begin(), output_buffer.begin() + src_data.output_frames_gen * input.channels);

    std::cout << "AudioProcessor: Resampling complete. New size: " << output.data.size() << " samples." << std::endl;
    return output;
}

AudioData AudioProcessor::normalize(const AudioData& input, float target_peak_amplitude) const {
    if (input.data.empty()) {
        std::cout << "AudioProcessor: Cannot normalize empty audio data." << std::endl;
        return input;
    }

    std::cout << "AudioProcessor: Normalizing audio to target peak amplitude: " << target_peak_amplitude << std::endl;

    // Find the maximum absolute amplitude
    float max_amplitude = 0.0f;
    for (float sample : input.data) {
        max_amplitude = std::max(max_amplitude, std::abs(sample));
    }

    AudioData output = input;
    if (max_amplitude > 0.0f) {
        float scale_factor = target_peak_amplitude / max_amplitude;
        std::transform(input.data.begin(), input.data.end(), output.data.begin(),
                       [scale_factor](float sample) { return sample * scale_factor; });
        std::cout << "AudioProcessor: Normalization complete. Scaled by factor: " << scale_factor << std::endl;
    } else {
        std::cout << "AudioProcessor: Max amplitude is zero, no normalization applied." << std::endl;
    }
    return output;
}

AudioData AudioProcessor::convert_format(const AudioData& input, AudioFormat target_format) const {
    if (input.data.empty()) {
        std::cout << "AudioProcessor: Cannot convert format for empty audio data." << std::endl;
        return input;
    }

    std::cout << "AudioProcessor: Converting audio format (actual via libsndfile). Current channels: " << input.channels << std::endl;

    SF_INFO sfinfo;
    sfinfo.samplerate = input.sample_rate;
    sfinfo.channels = input.channels;
    sfinfo.format = 0; // Will be set based on target_format

    switch (target_format) {
        case AudioFormat::WAV:
            sfinfo.format = SF_FORMAT_WAV | SF_FORMAT_PCM_16; // WAV, 16-bit PCM
            break;
        case AudioFormat::FLAC:
            sfinfo.format = SF_FORMAT_FLAC | SF_FORMAT_PCM_16; // FLAC, 16-bit PCM
            break;
        case AudioFormat::MP3:
            // libsndfile does not directly support MP3 encoding without external plugins/libs.
            // For demonstration, we'll fall back to WAV or log a warning.
            std::cerr << "AudioProcessor: Warning: MP3 format conversion not directly supported by libsndfile for writing. Falling back to WAV." << std::endl;
            sfinfo.format = SF_FORMAT_WAV | SF_FORMAT_PCM_16;
            break;
        case AudioFormat::UNKNOWN:
        default:
            std::cerr << "AudioProcessor: Warning: Unknown target audio format. Falling back to WAV." << std::endl;
            sfinfo.format = SF_FORMAT_WAV | SF_FORMAT_PCM_16;
            break;
    }

    if (!sf_check_format(&sfinfo)) {
        std::cerr << "AudioProcessor: Error: Invalid SF_INFO format for target." << std::endl;
        return input;
    }

    // SEC-SPRINT13-001 Fix: Use the robust VirtualFileBuffer for libsndfile's virtual I/O
    VirtualFileBuffer file_buffer;

    // Define virtual I/O functions for libsndfile using the static callbacks
    SF_VIRTUAL_IO vio;
    vio.get_filelen = VirtualFileBuffer::get_filelen_callback;
    vio.seek        = VirtualFileBuffer::seek_callback;
    vio.read        = VirtualFileBuffer::read_callback;
    vio.write       = VirtualFileBuffer::write_callback;
    vio.tell        = VirtualFileBuffer::tell_callback;

    // Open a virtual file for writing
    SNDFILE* outfile = sf_open_virtual(&vio, SFM_WRITE, &sfinfo, &file_buffer);
    if (!outfile) {
        std::cerr << "AudioProcessor: Error opening virtual file for writing: " << sf_strerror(nullptr) << std::endl;
        return input;
    }

    // Write the float data to the virtual file
    sf_count_t frames_written = sf_writef_float(outfile, input.data.data(), input.data.size() / input.channels);
    if (frames_written != input.data.size() / input.channels) {
        std::cerr << "AudioProcessor: Error writing all frames to virtual file." << std::endl;
    }
    sf_close(outfile);

    std::cout << "AudioProcessor: Wrote " << file_buffer.buffer.size() << " bytes to virtual buffer in target format." << std::endl;

    // Now, read it back to demonstrate the conversion effect (e.g., if bit depth changed)
    // Note: AudioData stores floats, so reading back 16-bit PCM will convert to floats.
    // The primary purpose here is to show the capability of writing/reading different formats.
    SF_INFO read_sfinfo;
    // Reset current_pos for reading from the beginning of the buffer
    file_buffer.current_pos = 0;
    SNDFILE* infile = sf_open_virtual(&vio, SFM_READ, &read_sfinfo, &file_buffer);
    if (!infile) {
        std::cerr << "AudioProcessor: Error opening virtual file for reading: " << sf_strerror(nullptr) << std::endl;
        return input;
    }

    AudioData converted_audio;
    converted_audio.sample_rate = read_sfinfo.samplerate;
    converted_audio.channels = read_sfinfo.channels;
    // libsndfile reads into floats, so bit_depth here reflects the *original* encoding's intent
    // For SF_FORMAT_PCM_16, it implies 16-bit, but the data is now float.
    converted_audio.bit_depth = 16; // Assuming 16-bit PCM for target formats

    std::vector<float> read_data(read_sfinfo.frames * read_sfinfo.channels);
    sf_count_t frames_read = sf_readf_float(infile, read_data.data(), read_sfinfo.frames);
    if (frames_read != read_sfinfo.frames) {
        std::cerr << "AudioProcessor: Warning: Did not read all frames from virtual file." << std::endl;
    }
    sf_close(infile);

    converted_audio.data = read_data;
    std::cout << "AudioProcessor: Read back " << converted_audio.data.size() << " samples from converted format." << std::endl;

    return converted_audio;
}

// STORY-402: Implement advanced audio effects: echo.
AudioData AudioProcessor::apply_echo(const AudioData& input, const EchoConfig& config) const {
    if (input.data.empty() || input.channels == 0 || input.sample_rate == 0) {
        std::cerr << "AudioProcessor: Cannot apply echo to empty or invalid audio data." << std::endl;
        return input;
    }

    std::cout << "AudioProcessor: Applying echo (delay: " << config.delay_seconds
              << "s, decay: " << config.decay_factor << ", wet: " << config.wet_mix << ")." << std::endl;

    AudioData output = input;
    output.data.assign(input.data.begin(), input.data.end()); // Start with original audio

    size_t delay_samples = static_cast<size_t>(config.delay_seconds * input.sample_rate);
    if (delay_samples == 0) {
        std::cout << "AudioProcessor: Delay samples is zero, no echo applied." << std::endl;
        return input;
    }

    std::vector<float> delay_buffer(delay_samples * input.channels, 0.0f);
    size_t buffer_pos = 0;

    for (size_t i = 0; i < output.data.size(); ++i) {
        float current_sample = input.data[i];
        float delayed_sample = delay_buffer[buffer_pos];

        // Mix original and delayed signal
        output.data[i] = current_sample * (1.0f - config.wet_mix) + (current_sample + delayed_sample) * config.wet_mix;

        // Update delay buffer with current sample + feedback from delayed sample
        delay_buffer[buffer_pos] = current_sample + delayed_sample * config.decay_factor;

        buffer_pos = (buffer_pos + 1) % delay_buffer.size();
    }
    std::cout << "AudioProcessor: Echo applied." << std::endl;
    return output;
}

// STORY-402: Implement advanced audio effects: reverb (simplified FDN).
// CQR-SPRINT13-004, CQR-SPRINT13-005: This is a simplified implementation for demonstration.
// A production-grade reverb would be much more complex, involving pre-delay, room size, damping,
// and potentially more sophisticated Feedback Delay Networks (FDN) or Convolution Reverb.
AudioData AudioProcessor::apply_reverb(const AudioData& input, const ReverbConfig& config) const {
    if (input.data.empty() || input.channels == 0 || input.sample_rate == 0) {
        std::cerr << "AudioProcessor: Cannot apply reverb to empty or invalid audio data." << std::endl;
        return input;
    }

    std::cout << "AudioProcessor: Applying reverb (decay: " << config.decay_seconds
              << "s, wet: " << config.wet_mix << ").";
    if (!config.comb_filter_delays_seconds.empty()) {
        std::cout << " Using custom comb filter delays.";
    }
    std::cout << std::endl;

    AudioData output = input;
    output.data.assign(input.data.begin(), input.data.end());

    // CQR-SPRINT13-007 Fix: Use configurable delay lengths from ReverbConfig
    std::vector<size_t> delay_lengths;
    if (config.comb_filter_delays_seconds.empty()) {
        // Default magic numbers if not provided
        delay_lengths = {
            static_cast<size_t>(0.0297 * input.sample_rate),
            static_cast<size_t>(0.0371 * input.sample_rate),
            static_cast<size_t>(0.0411 * input.sample_rate),
            static_cast<size_t>(0.0437 * input.sample_rate)
        };
    } else {
        for (float delay_s : config.comb_filter_delays_seconds) {
            delay_lengths.push_back(static_cast<size_t>(delay_s * input.sample_rate));
        }
    }

    // Ensure minimum delay length for each filter
    for (size_t& len : delay_lengths) {
        if (len == 0) len = 1; // Minimum 1 sample delay
    }

    const int num_comb_filters = delay_lengths.size();
    if (num_comb_filters == 0) {
        std::cerr << "AudioProcessor: No comb filters defined for reverb. Skipping effect." << std::endl;
        return input;
    }

    std::vector<std::vector<float>> delay_buffers(num_comb_filters);
    std::vector<size_t> buffer_indices(num_comb_filters, 0);
    std::vector<float> comb_outputs(num_comb_filters);

    float decay_gain = std::pow(0.001f, 1.0f / (config.decay_seconds * input.sample_rate)); // Gain for -60dB decay

    for (int i = 0; i < num_comb_filters; ++i) {
        delay_buffers[i].resize(delay_lengths[i] * input.channels, 0.0f);
    }

    for (size_t i = 0; i < output.data.size(); ++i) {
        float dry_sample = input.data[i];
        float wet_sum = 0.0f;

        for (int j = 0; j < num_comb_filters; ++j) {
            float delayed_sample = delay_buffers[j][buffer_indices[j]];
            comb_outputs[j] = delayed_sample; // Output of comb filter is the delayed sample

            // Feedback: input + delayed_sample * decay_gain
            delay_buffers[j][buffer_indices[j]] = dry_sample + delayed_sample * decay_gain;
            wet_sum += comb_outputs[j];

            buffer_indices[j] = (buffer_indices[j] + 1) % delay_buffers[j].size();
        }
        
        // Mix dry and wet signals
        output.data[i] = dry_sample * (1.0f - config.wet_mix) + (wet_sum / num_comb_filters) * config.wet_mix;
    }
    std::cout << "AudioProcessor: Reverb applied." << std::endl;
    return output;
}

// STORY-402: Implement advanced audio effects: chorus.
AudioData AudioProcessor::apply_chorus(const AudioData& input, const ChorusConfig& config) const {
    if (input.data.empty() || input.channels == 0 || input.sample_rate == 0) {
        std::cerr << "AudioProcessor: Cannot apply chorus to empty or invalid audio data." << std::endl;
        return input;
    }
    if (input.channels != 1) {
        std::cerr << "AudioProcessor: Chorus effect currently only supports mono audio. Skipping for multi-channel." << std::endl;
        return input;
    }

    std::cout << "AudioProcessor: Applying chorus (rate: " << config.rate_hz
              << "Hz, depth: " << config.depth_ms << "ms, wet: " << config.wet_mix << ")." << std::endl;

    AudioData output = input;
    output.data.assign(input.data.begin(), input.data.end());

    size_t max_delay_samples = static_cast<size_t>((config.depth_ms / 1000.0f) * input.sample_rate * 2); // Max delay for modulation
    if (max_delay_samples < 2) max_delay_samples = 2; // Ensure minimum delay buffer size

    std::vector<float> delay_buffer(max_delay_samples, 0.0f);
    size_t write_pos = 0;
    float lfo_phase = 0.0f;
    const float TWO_PI = 2.0f * std::numbers::pi_v<float>;

    for (size_t i = 0; i < output.data.size(); ++i) {
        // LFO for delay modulation
        float lfo_value = (std::sin(lfo_phase) + 1.0f) / 2.0f; // 0 to 1
        float current_delay_samples = lfo_value * (max_delay_samples / 2.0f); // Modulate delay from 0 to max_delay_samples/2

        // Read position for delay buffer (linear interpolation)
        float read_pos_float = static_cast<float>(write_pos) - current_delay_samples;
        while (read_pos_float < 0) {
            read_pos_float += max_delay_samples;
        }
        size_t read_pos_int = static_cast<size_t>(read_pos_float);
        float fraction = read_pos_float - read_pos_int;

        float delayed_sample;
        if (read_pos_int + 1 < max_delay_samples) {
            delayed_sample = delay_buffer[read_pos_int] * (1.0f - fraction) + delay_buffer[read_pos_int + 1] * fraction;
        } else {
            delayed_sample = delay_buffer[read_pos_int];
        }

        // Write current sample to delay buffer
        delay_buffer[write_pos] = input.data[i];

        // Mix dry and wet signals
        output.data[i] = input.data[i] * (1.0f - config.wet_mix) + delayed_sample * config.wet_mix;

        // Update positions and LFO phase
        write_pos = (write_pos + 1) % max_delay_samples;
        lfo_phase += TWO_PI * config.rate_hz / input.sample_rate;
        if (lfo_phase >= TWO_PI) {
            lfo_phase -= TWO_PI;
        }
    }
    std::cout << "AudioProcessor: Chorus applied." << std::endl;
    return output;
}

// STORY-403: Implement dynamic range compression/limiter.
AudioData AudioProcessor::apply_dynamic_range_compression(const AudioData& input, const DRCConfig& config) const {
    if (input.data.empty()) {
        std::cerr << "AudioProcessor: Cannot apply DRC to empty audio data." << std::endl;
        return input;
    }

    std::cout << "AudioProcessor: Applying Dynamic Range Compression (threshold: " << config.threshold_db
              << "dB, ratio: " << config.ratio << ":1, attack: " << config.attack_ms
              << "ms, release: " << config.release_ms << "ms)." << std::endl;

    AudioData output = input;
    output.data.assign(input.data.begin(), input.data.end());

    float threshold_linear = std::pow(10.0f, config.threshold_db / 20.0f);
    float ratio_inverse = 1.0f / config.ratio;
    float attack_coeff = std::exp(-1.0f / (config.attack_ms * input.sample_rate / 1000.0f));
    float release_coeff = std::exp(-1.0f / (config.release_ms * input.sample_rate / 1000.0f));

    float envelope = 0.0f; // Current gain reduction envelope

    for (size_t i = 0; i < output.data.size(); ++i) {
        float sample = input.data[i];
        float abs_sample = std::abs(sample);

        // Peak detection (simple envelope follower)
        if (abs_sample > envelope) {
            envelope = abs_sample + (envelope - abs_sample) * attack_coeff;
        } else {
            envelope = abs_sample + (envelope - abs_sample) * release_coeff;
        }
        
        float gain = 1.0f;
        if (envelope > threshold_linear) {
            // Calculate gain reduction in dB
            float gain_reduction_db = 20.0f * std::log10(envelope / threshold_linear) * (1.0f - ratio_inverse);
            gain = std::pow(10.0f, -gain_reduction_db / 20.0f);
        }
        
        output.data[i] = sample * gain;
    }
    std::cout << "AudioProcessor: DRC applied." << std::endl;
    return output;
}

// STORY-406: Implement spatial audio processing (simplified panning).
// CQR-SPRINT13-004, CQR-SPRINT13-005: This is a simplified implementation for demonstration.
// A production-grade spatial audio system would involve HRTF (Head-Related Transfer Functions),
// distance attenuation, azimuth, elevation, and potentially room modeling.
AudioData AudioProcessor::apply_spatial_audio(const AudioData& input, const SpatialAudioConfig& config) const {
    if (input.data.empty() || input.channels == 0 || input.sample_rate == 0) {
        std::cerr << "AudioProcessor: Cannot apply spatial audio to empty or invalid audio data." << std::endl;
        return input;
    }

    std::cout << "AudioProcessor: Applying spatial audio (pan: " << config.pan_position << ")." << std::endl;

    // For simplicity, we'll convert to stereo if mono, then apply panning.
    // Full spatial audio (HRTF, distance, etc.) is beyond this sprint.
    AudioData output = input;

    if (input.channels == 1) {
        output.channels = 2; // Convert to stereo
        output.data.resize(input.data.size() * 2);
        for (size_t i = 0; i < input.data.size(); ++i) {
            output.data[i * 2] = input.data[i];     // Left channel
            output.data[i * 2 + 1] = input.data[i]; // Right channel
        }
    } else if (input.channels > 2) {
        std::cerr << "AudioProcessor: Spatial audio (panning) currently only supports mono or stereo input. Skipping for multi-channel > 2." << std::endl;
        return input;
    }

    // Apply constant power panning law
    float pan_rad = (config.pan_position + 1.0f) / 2.0f * (std::numbers::pi_v<float> / 2.0f); // Map -1 to 1 to 0 to pi/2
    float gain_left = std::cos(pan_rad);
    float gain_right = std::sin(pan_rad);

    for (size_t i = 0; i < output.data.size() / output.channels; ++i) {
        float original_left = output.data[i * output.channels];
        float original_right = (output.channels == 2) ? output.data[i * output.channels + 1] : original_left; // If mono, right is same as left

        output.data[i * output.channels] = original_left * gain_left;
        if (output.channels == 2) {
            output.data[i * output.channels + 1] = original_right * gain_right;
        } else { // If originally mono, apply to both channels of new stereo output
            output.data[i * output.channels + 1] = original_left * gain_right;
        }
    }
    std::cout << "AudioProcessor: Spatial audio (panning) applied." << std::endl;
    return output;
}

} // namespace SynthEcho
