#include <iostream>
#include <cstring>
#include "ffi_bridge.h"

int main() {
    std::cout << "Starting FFI test with synthesis..." << std::endl;
    
    int init_result = synth_echo_init("c:/Users/ebentley2/Downloads/SynthEchoAI_-_Advanced_Local_Voice_Synthesis_System/backend/cpp_core/models", "", "{}");
    std::cout << "Init result: " << init_result << std::endl;

    if (init_result != 0) {
        std::cout << "Initialization failed" << std::endl;
        return 1;
    }

    // Test synthesis
    const char* input_json = R"(
    {
        "text": "Hello world",
        "speed": 1.0,
        "pitch": 1.0
    }
    )";

    char output_buffer[1024 * 1024]; // 1MB buffer
    std::cout << "Calling synthesis..." << std::endl;
    int synth_result = synth_echo_synthesize_batch(input_json, output_buffer, sizeof(output_buffer));
    std::cout << "Synthesis result: " << synth_result << std::endl;

    if (synth_result == 0) {
        std::cout << "Synthesis successful! Output: " << output_buffer << std::endl;
    } else {
        std::cout << "Synthesis failed with code: " << synth_result << std::endl;
    }

    // Cleanup
    synth_echo_cleanup();

    std::cout << "FFI test completed." << std::endl;
    return 0;
}