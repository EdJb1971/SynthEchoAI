import React, { useState, useEffect } from 'react';
import { voiceApi } from '../api/voiceApi';
import { VoiceInfo, BatchSynthesisRequest, SynthesisResponse } from '../types/api';
import DOMPurify from 'dompurify';

const BatchSynthesisPanel: React.FC = () => {
    const [texts, setTexts] = useState<string>(
        'Hello, this is the first sentence in the batch.\n' +
        'And this is the second, slightly longer sentence.\n' +
        'A third, short phrase.'
    );
    const [voices, setVoices] = useState<VoiceInfo[]>([]);
    const [selectedVoiceId, setSelectedVoiceId] = useState<string>('');
    const [isLoading, setIsLoading] = useState<boolean>(false);
    const [audioResults, setAudioResults] = useState<SynthesisResponse[]>([]);
    const [error, setError] = useState<string | null>(null);
    const [speed, setSpeed] = useState<number>(1.0);
    const [emotion, setEmotion] = useState<string>('neutral');

    useEffect(() => {
        const fetchVoices = async () => {
            try {
                const fetchedVoices = await voiceApi.listVoices();
                setVoices(fetchedVoices);
                if (fetchedVoices.length > 0) {
                    setSelectedVoiceId(fetchedVoices[0].id); 
                }
            } catch (err) {
                console.error('Failed to fetch voices:', err);
                setError('Failed to load available voices.');
            }
        };
        fetchVoices();
    }, []);

    const handleBatchSynthesize = async () => {
        const textLines = texts.split('\n').map(line => line.trim()).filter(line => line.length > 0);
        if (textLines.length === 0 || !selectedVoiceId) {
            setError('Please enter text lines and select a voice.');
            return;
        }

        setIsLoading(true);
        setAudioResults([]);
        setError(null);

        try {
            const request: BatchSynthesisRequest = {
                texts: textLines,
                voice_id: selectedVoiceId,
                parameters: { speed: speed.toFixed(1), emotion: emotion },
            };
            const response = await voiceApi.batchSynthesize(request);
            setAudioResults(response.results);
        } catch (err) {
            console.error('Batch synthesis failed:', err);
            setError('Batch speech synthesis failed. Please try again.');
        } finally {
            setIsLoading(false);
        }
    };

    const base64ToBlob = (base64: string, mimeType: string): Blob => {
        const byteCharacters = atob(base64);
        const byteNumbers = new Array(byteCharacters.length);
        for (let i = 0; i < byteCharacters.length; i++) {
            byteNumbers[i] = byteCharacters.charCodeAt(i);
        }
        const byteArray = new Uint8Array(byteNumbers);
        return new Blob([byteArray], { type: mimeType });
    };

    return (
        <div className="p-6 bg-gray-800 rounded-lg shadow-xl max-w-3xl mx-auto">
            <h2 className="text-3xl font-bold text-purple-400 mb-6">Batch Speech Synthesis</h2>

            {error && (
                <div className="bg-red-600 text-white p-3 rounded-md mb-4">
                    {DOMPurify.sanitize(error)}
                </div>
            )}

            <div className="mb-4">
                <label htmlFor="batch-synthesis-text" className="block text-gray-300 text-sm font-bold mb-2">
                    Texts for Batch Synthesis (one per line)
                </label>
                <textarea
                    id="batch-synthesis-text"
                    className="shadow appearance-none border rounded w-full py-3 px-4 text-gray-700 leading-tight focus:outline-none focus:shadow-outline bg-gray-700 border-gray-600 placeholder-gray-400 text-white"
                    rows={8}
                    value={texts}
                    onChange={(e) => setTexts(e.target.value)}
                    placeholder="Enter multiple lines of text here..."
                ></textarea>
            </div>

            <div className="mb-6">
                <label htmlFor="voice-select" className="block text-gray-300 text-sm font-bold mb-2">
                    Select Voice
                </label>
                <select
                    id="voice-select"
                    className="shadow border rounded w-full py-3 px-4 text-gray-700 leading-tight focus:outline-none focus:shadow-outline bg-gray-700 border-gray-600 text-white"
                    value={selectedVoiceId}
                    onChange={(e) => setSelectedVoiceId(e.target.value)}
                    disabled={voices.length === 0 || isLoading}
                >
                    {voices.length === 0 ? (
                        <option value="">Loading voices...</option>
                    ) : (
                        voices.map((voice) => (
                            <option key={voice.id} value={voice.id}>
                                {DOMPurify.sanitize(voice.name)} ({DOMPurify.sanitize(voice.description)})
                            </option>
                        ))
                    )}
                </select>
            </div>

            <div className="mb-6 grid grid-cols-2 gap-4">
                <div>
                    <label htmlFor="speed-slider" className="block text-gray-300 text-sm font-bold mb-2">
                        Speech Speed: {speed.toFixed(1)}x
                    </label>
                    <input
                        type="range"
                        id="speed-slider"
                        min="0.5"
                        max="2.0"
                        step="0.1"
                        value={speed}
                        onChange={(e) => setSpeed(parseFloat(e.target.value))}
                        className="w-full h-2 bg-gray-700 rounded-lg appearance-none cursor-pointer range-lg accent-purple-500"
                        disabled={isLoading}
                    />
                </div>
                <div>
                    <label htmlFor="emotion-select" className="block text-gray-300 text-sm font-bold mb-2">
                        Emotion
                    </label>
                    <select
                        id="emotion-select"
                        className="shadow border rounded w-full py-3 px-4 text-gray-700 leading-tight focus:outline-none focus:shadow-outline bg-gray-700 border-gray-600 text-white"
                        value={emotion}
                        onChange={(e) => setEmotion(e.target.value)}
                        disabled={isLoading}
                    >
                        <option value="neutral">Neutral</option>
                        <option value="happy">Happy</option>
                        <option value="sad">Sad</option>
                        <option value="angry">Angry</option>
                        <option value="excited">Excited</option>
                    </select>
                </div>
            </div>

            <button
                onClick={handleBatchSynthesize}
                className="bg-purple-600 hover:bg-purple-700 text-white font-bold py-3 px-6 rounded-lg focus:outline-none focus:shadow-outline transition duration-200 ease-in-out disabled:opacity-50 disabled:cursor-not-allowed"
                disabled={isLoading || texts.trim().length === 0 || !selectedVoiceId}
            >
                {isLoading ? 'Synthesizing Batch...' : 'Synthesize Batch'}
            </button>

            {isLoading && (
                <p className="mt-4 text-purple-300 text-lg animate-pulse">
                    Generating audio for batch...
                </p>
            )}

            {audioResults.length > 0 && (
                <div className="mt-6">
                    <h3 className="text-xl font-semibold text-gray-200 mb-4">Batch Results</h3>
                    <div className="space-y-4 max-h-96 overflow-y-auto custom-scrollbar">
                        {audioResults.map((result, index) => (
                            <div key={index} className="bg-gray-700 p-3 rounded-md">
                                <p className="text-gray-300 text-sm mb-2">
                                    <strong>Text {index + 1}:</strong> {DOMPurify.sanitize(texts.split('\n')[index]?.trim() || '')}
                                </p>
                                <audio controls src={URL.createObjectURL(base64ToBlob(result.audio_data, `audio/${result.format}`))} className="w-full"></audio>
                            </div>
                        ))}
                    </div>
                </div>
            )}
        </div>
    );
};

export default BatchSynthesisPanel;
