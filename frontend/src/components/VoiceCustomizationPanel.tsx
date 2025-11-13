import React, { useState, useEffect } from 'react';
import { voiceApi } from '../api/voiceApi';
import { VoiceInfo, VoiceParametersUpdateRequest } from '../types/api';
import DOMPurify from 'dompurify';

const VoiceCustomizationPanel: React.FC = () => {
    const [voices, setVoices] = useState<VoiceInfo[]>([]);
    const [selectedVoice, setSelectedVoice] = useState<VoiceInfo | null>(null);
    const [isLoading, setIsLoading] = useState<boolean>(true);
    const [error, setError] = useState<string | null>(null);

    // Dummy states for customization parameters (STORY-UI-005)
    const [customPitchRange, setCustomPitchRange] = useState<number>(0); // -10 to 10
    const [customTimbre, setCustomTimbre] = useState<string>('default'); // 'default', 'bright', 'warm'
    const [customEmotionalRange, setCustomEmotionalRange] = useState<number>(0.5); // 0.0 to 1.0

    const [isSaving, setIsSaving] = useState<boolean>(false); // New state for saving status
    const [saveMessage, setSaveMessage] = useState<{ type: 'success' | 'error', text: string } | null>(null); // New state for feedback

    useEffect(() => {
        const fetchVoices = async () => {
            setIsLoading(true);
            setError(null);
            try {
                const fetchedVoices = await voiceApi.listVoices();
                setVoices(fetchedVoices);
            } catch (err) {
                console.error('Failed to fetch voices:', err);
                setError('Failed to load voice models.');
            } finally {
                setIsLoading(false);
            }
        };
        fetchVoices();
    }, []);

    const handleVoiceSelect = async (voiceId: string) => {
        setSelectedVoice(null);
        setError(null);
        setSaveMessage(null); // Clear save message on new voice selection
        try {
            const details = await voiceApi.getVoiceDetails(voiceId);
            setSelectedVoice(details);
            // Reset customization parameters when a new voice is selected
            setCustomPitchRange(0);
            setCustomTimbre('default');
            setCustomEmotionalRange(0.5);
        } catch (err) {
            console.error(`Failed to fetch details for voice ${voiceId}:`, err);
            setError(`Failed to load details for voice ${voiceId}.`);
        }
    };

    const handleSaveCustomization = async () => { // Make it async
        if (selectedVoice) {
            setIsSaving(true);
            setSaveMessage(null); // Clear previous messages
            try {
                const request: VoiceParametersUpdateRequest = {
                    voice_id: selectedVoice.id,
                    pitch_range: customPitchRange,
                    timbre_preset: customTimbre,
                    emotional_range: customEmotionalRange,
                };
                const response = await voiceApi.updateVoiceParameters(selectedVoice.id, request);
                setSaveMessage({ type: 'success', text: response.message });
            } catch (err) {
                console.error('Failed to save customizations:', err);
                setSaveMessage({ type: 'error', text: 'Failed to save customizations. Please try again.' });
            } finally {
                setIsSaving(false);
            }
        }
    };

    return (
        <div className="p-6 bg-gray-800 rounded-lg shadow-xl max-w-4xl mx-auto">
            <h2 className="text-3xl font-bold text-purple-400 mb-6">Voice Customization (STORY-UI-005)</h2>

            {error && (
                <div className="bg-red-600 text-white p-3 rounded-md mb-4">
                    {error}
                </div>
            )}
            {saveMessage && (
                <div className={`p-3 rounded-md mb-4 ${saveMessage.type === 'success' ? 'bg-green-600' : 'bg-red-600'} text-white`}>
                    {saveMessage.text}
                </div>
            )}

            {isLoading ? (
                <p className="text-purple-300 text-lg animate-pulse">Loading voice models...</p>
            ) : (
                <div className="grid grid-cols-1 md:grid-cols-2 gap-6">
                    <div>
                        <h3 className="text-xl font-semibold text-gray-200 mb-4">Select Voice</h3>
                        {voices.length === 0 ? (
                            <p className="text-gray-400">No voice models found.</p>
                        ) : (
                            <ul className="space-y-2 max-h-96 overflow-y-auto custom-scrollbar">
                                {voices.map((voice) => (
                                    <li
                                        key={voice.id}
                                        className={`p-3 rounded-md cursor-pointer transition duration-150 ease-in-out
                                                    ${selectedVoice?.id === voice.id ? 'bg-purple-700 text-white shadow-md' : 'bg-gray-700 hover:bg-gray-600 text-gray-200'}`}
                                        onClick={() => handleVoiceSelect(voice.id)}
                                    >
                                        <span className="font-medium">{DOMPurify.sanitize(voice.name)}</span> - <span className="text-sm text-gray-400">({DOMPurify.sanitize(voice.language)})</span>
                                    </li>
                                ))}
                            </ul>
                        )}
                    </div>

                    <div>
                        <h3 className="text-xl font-semibold text-gray-200 mb-4">Customize Parameters</h3>
                        {selectedVoice ? (
                            <div className="bg-gray-700 p-4 rounded-md shadow-inner space-y-4">
                                <p className="text-lg font-bold text-purple-300 mb-2">{DOMPurify.sanitize(selectedVoice.name)}</p>

                                {/* Pitch Range */}
                                <div>
                                    <label htmlFor="custom-pitch-range" className="block text-gray-300 text-sm font-bold mb-2">
                                        Pitch Range: {customPitchRange} semitones
                                    </label>
                                    <input
                                        type="range"
                                        id="custom-pitch-range"
                                        min="-10"
                                        max="10"
                                        step="1"
                                        value={customPitchRange}
                                        onChange={(e) => setCustomPitchRange(parseFloat(e.target.value))}
                                        className="w-full h-2 bg-gray-600 rounded-lg appearance-none cursor-pointer accent-purple-500"
                                        disabled={isSaving}
                                    />
                                    <p className="text-xs text-gray-400 mt-1">Adjust the overall pitch variation of the voice.</p>
                                </div>

                                {/* Timbre Presets */}
                                <div>
                                    <label htmlFor="custom-timbre" className="block text-gray-300 text-sm font-bold mb-2">
                                        Timbre Preset
                                    </label>
                                    <select
                                        id="custom-timbre"
                                        value={customTimbre}
                                        onChange={(e) => setCustomTimbre(e.target.value)}
                                        className="shadow border rounded w-full py-2 px-3 text-gray-700 leading-tight focus:outline-none focus:shadow-outline bg-gray-600 border-gray-500 text-white"
                                        disabled={isSaving}
                                    >
                                        <option value="default">Default</option>
                                        <option value="bright">Bright</option>
                                        <option value="warm">Warm</option>
                                        <option value="deep">Deep</option>
                                    </select>
                                    <p className="text-xs text-gray-400 mt-1">Select a timbre characteristic.</p>
                                </div>

                                {/* Emotional Range */}
                                <div>
                                    <label htmlFor="custom-emotional-range" className="block text-gray-300 text-sm font-bold mb-2">
                                        Emotional Range: {(customEmotionalRange * 100).toFixed(0)}%
                                    </label>
                                    <input
                                        type="range"
                                        id="custom-emotional-range"
                                        min="0.0"
                                        max="1.0"
                                        step="0.1"
                                        value={customEmotionalRange}
                                        onChange={(e) => setCustomEmotionalRange(parseFloat(e.target.value))}
                                        className="w-full h-2 bg-gray-600 rounded-lg appearance-none cursor-pointer accent-purple-500"
                                        disabled={isSaving}
                                    />
                                    <p className="text-xs text-gray-400 mt-1">Control the expressiveness and emotional variability.</p>
                                </div>

                                <button
                                    onClick={handleSaveCustomization}
                                    className="bg-green-600 hover:bg-green-700 text-white font-bold py-2 px-4 rounded-lg focus:outline-none focus:shadow-outline transition duration-200 ease-in-out disabled:opacity-50 disabled:cursor-not-allowed"
                                    disabled={isSaving}
                                >
                                    {isSaving ? 'Saving...' : 'Save Customizations'}
                                </button>
                            </div>
                        ) : (
                            <p className="text-gray-400">Select a voice to customize its parameters.</p>
                        )}
                    </div>
                </div>
            )}
        </div>
    );
};

export default VoiceCustomizationPanel;
