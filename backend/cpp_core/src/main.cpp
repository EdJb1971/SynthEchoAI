#include <iostream>
#include "synth_echo.h"

int main() {
    std::cout << "Hello from C++ Core Inference Engine!" << std::endl;
    SynthEcho::greet();
    SynthEcho::perform_inference();
    return 0;
}
