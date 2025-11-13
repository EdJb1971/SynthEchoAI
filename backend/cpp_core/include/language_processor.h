#ifndef LANGUAGE_PROCESSOR_H
#define LANGUAGE_PROCESSOR_H

#include "synth_echo.h"
#include <string>
#include <vector>
#include <map>
#include <espeak-ng/speak_lib.h> 

namespace SynthEcho {

class LanguageProcessor {
public:
    LanguageProcessor();
    ~LanguageProcessor(); 

    // STORY-408: Implement basic text tokenization for English.
    std::vector<std::string> tokenize(const std::string& text) const;

    // STORY-407: Integrate a basic phonemizer for English text.
    // STORY-409: Modify phonemize to accept a language code.
    std::vector<std::string> phonemize(const std::string& text, const std::string& language_code) const;

    // STORY-410: Implement language detection for input text.
    // CQR-SPRINT13-002, CQR-SPRINT13-003 Fix: This is a placeholder.
    // A real implementation would use a dedicated library (e.g., cld2, fastText) or an ML model.
    std::string detect_language(const std::string& text) const;

    // New: Method to set the current language for the processor
    void set_language(const std::string& language_code);

private:
    int espeak_initialized_;
    std::string current_language_ = "en-us"; // Default language

    // CQR-SPRINT13-002, CQR-SPRINT13-003 Fix: Removed dummy_language_rules_ map.
    // The detect_language method now explicitly states it's a placeholder.
};

} // namespace SynthEcho

#endif // LANGUAGE_PROCESSOR_H
