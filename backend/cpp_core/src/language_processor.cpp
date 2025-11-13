#include "language_processor.h"
#include <iostream>
#include <sstream>
#include <algorithm>
#include <cctype>
#include <vector>

namespace SynthEcho {

LanguageProcessor::LanguageProcessor() : espeak_initialized_(0) {
    std::cout << "LanguageProcessor: Initializing espeak-ng..." << std::endl;
    espeak_initialized_ = espeak_Initialize(nullptr, 0, nullptr, 0);
    if (espeak_initialized_ < 0) {
        std::cerr << "LanguageProcessor: Error initializing espeak-ng: " << espeak_initialized_ << std::endl;
    } else {
        std::cout << "LanguageProcessor: espeak-ng initialized successfully." << std::endl;
        // Set default voice, e.g., "en-us"
        espeak_SetVoiceByName(current_language_.c_str());
    }
}

LanguageProcessor::~LanguageProcessor() {
    if (espeak_initialized_ >= 0) {
        espeak_Terminate();
        std::cout << "LanguageProcessor: espeak-ng terminated." << std::endl;
    }
}

std::vector<std::string> LanguageProcessor::tokenize(const std::string& text) const {
    std::cout << "LanguageProcessor: Tokenizing text: \"" << text << "\"" << std::endl;
    std::vector<std::string> tokens;
    std::stringstream ss(text);
    std::string word;
    while (ss >> word) {
        // Simple cleanup: remove punctuation and convert to lowercase
        word.erase(std::remove_if(word.begin(), word.end(), [](unsigned char x){ return std::ispunct(x); }), word.end());
        std::transform(word.begin(), word.end(), word.begin(),
                       [](unsigned char c){ return std::tolower(c); });
        if (!word.empty()) {
            tokens.push_back(word);
        }
    }
    std::cout << "LanguageProcessor: Tokenized into " << tokens.size() << " tokens." << std::endl;
    return tokens;
}

// STORY-409: Integrated espeak-ng for robust multi-language phonemization.
std::vector<std::string> LanguageProcessor::phonemize(const std::string& text, const std::string& language_code) const {
    std::cout << "LanguageProcessor: Phonemizing text: \"" << text << "\" using espeak-ng for language: " << language_code << std::endl;
    std::vector<std::string> phonemes;

    if (espeak_initialized_ < 0) {
        std::cerr << "LanguageProcessor: espeak-ng not initialized, cannot phonemize." << std::endl;
        // Fallback to character-based phonemization if espeak-ng fails
        for (char c : text) {
            if (std::isalpha(c)) phonemes.push_back(std::string(1, std::toupper(c)));
            else if (c == ' ') phonemes.push_back(" ");
        }
        return phonemes;
    }

    // Set the voice for the requested language
    // espeak_SetVoiceByName returns EE_OK (0) on success
    if (espeak_SetVoiceByName(language_code.c_str()) != 0) {
        std::cerr << "LanguageProcessor: Warning: Failed to set espeak-ng voice for language: " << language_code << ". Falling back to default." << std::endl;
        espeak_SetVoiceByName(current_language_.c_str()); // Revert to default if requested fails
    }

    const char* espeak_phonemes_str = espeak_TextToPhonemes(text.c_str(), ESPEAK_TEXT_TO_PHONEMES_FLAGS, nullptr);

    if (espeak_phonemes_str) {
        std::string phoneme_string(espeak_phonemes_str);
        std::stringstream ss(phoneme_string);
        std::string p;
        while (ss >> p) {
            // Basic parsing: remove [[pau]] and other espeak-ng specific markers if desired
            if (p == "[[pau]]") {
                phonemes.push_back(" "); // Map pause to a space phoneme
            } else if (!p.empty()) {
                phonemes.push_back(p);
            }
        }
    } else {
        std::cerr << "LanguageProcessor: espeak_TextToPhonemes returned null for language: " << language_code << std::endl;
        // Fallback to character-based phonemization
        for (char c : text) {
            if (std::isalpha(c)) phonemes.push_back(std::string(1, std::toupper(c)));
            else if (c == ' ') phonemes.push_back(" ");
        }
    }

    if (!phonemes.empty() && phonemes.back() == " ") {
        phonemes.pop_back(); // Remove trailing space/pause
    }
    std::cout << "LanguageProcessor: Phonemized into " << phonemes.size() << " phonemes." << std::endl;
    return phonemes;
}

// New: Method to set the current language for the processor
void LanguageProcessor::set_language(const std::string& language_code) {
    if (espeak_initialized_ >= 0) {
        if (espeak_SetVoiceByName(language_code.c_str()) == 0) {
            current_language_ = language_code;
            std::cout << "LanguageProcessor: Current language set to: " << current_language_ << std::endl;
        } else {
            std::cerr << "LanguageProcessor: Warning: Failed to set espeak-ng voice for language: " << language_code << ". Retaining current: " << current_language_ << std::endl;
        }
    } else {
        std::cerr << "LanguageProcessor: espeak-ng not initialized, cannot set language." << std::endl;
    }
}

// STORY-410: Implement language detection for input text (placeholder).
// CQR-SPRINT13-002, CQR-SPRINT13-003 Fix: This is a placeholder.
// A real implementation would use a dedicated library like cld2, fastText, or an ML model for language identification.
std::string LanguageProcessor::detect_language(const std::string& text) const {
    std::cout << "LanguageProcessor: Performing dummy language detection for text: \"" << text << "\"" << std::endl;
    std::cout << "LanguageProcessor: WARNING: Language detection is currently a placeholder and always returns 'en-us'." << std::endl;
    // This is a placeholder. A real implementation would use a dedicated library
    // like cld2, fastText, or an ML model for language identification.
    return "en-us"; // Default fallback
}

} // namespace SynthEcho
