import React, { useState, useEffect, useRef } from 'react';
import { voiceApi } from '../api/voiceApi';
import { VoiceInfo, SynthesisRequest } from '../types/api';
import DOMPurify from 'dompurify';
import AudioVisualizer from './AudioVisualizer'; // Import the new component

const SynthesisPanel: React.FC = () => {
    const [text, setText] = useState<string>('Hello, this is a test of the SynthEcho AI system.');
    const [voices, setVoices] = useState<VoiceInfo[]>([]);
    const [selectedVoiceId, setSelectedVoiceId] = useState<string>('');
    const [isLoading, setIsLoading] = useState<boolean>(false);
    const [audioUrl, setAudioUrl] = useState<string | null>(null);
    const [audioBuffer, setAudioBuffer] = useState<AudioBuffer | null>(null); // New state for AudioBuffer
    const [error, setError] = useState<string | null>(null);
    const [speed, setSpeed] = useState<number>(1.0);
    const [emotion, setEmotion] = useState<string>('neutral');
    const [pitch, setPitch] = useState<number>(0); // STORY-UI-003: New state for pitch
    const [volume, setVolume] = useState<number>(1.0); // STORY-UI-004: New state for volume

    const audioContextRef = useRef<AudioContext | null>(null);

    useEffect(() => {
        // Initialize AudioContext on mount
        if (!audioContextRef.current) {
            audioContextRef.current = new (window.AudioContext || (window as any).webkitAudioContext)();
        }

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

        return () => {
            // Clean up AudioContext on unmount
            if (audioContextRef.current && audioContextRef.current.state !== 'closed') {
                audioContextRef.current.close().catch(e => console.error("Error closing AudioContext:", e));
            }
        };
    }, []);

    const handleSynthesize = async () => {
        if (!text || !selectedVoiceId) {
            setError('Please enter text and select a voice.');
            return;
        }

        setIsLoading(true);
        setAudioUrl(null);
        setAudioBuffer(null); // Clear previous buffer
        setError(null);

        try {
            const request: SynthesisRequest = {
                text,
                voice_id: selectedVoiceId,
                parameters: {
                    speed: speed.toFixed(1),
                    emotion: emotion,
                    pitch: pitch.toFixed(1), // STORY-UI-003: Add pitch parameter
                    volume: volume.toFixed(1), // STORY-UI-004: Add volume parameter
                },
            };
            const response = await voiceApi.synthesize(request);

            const audioBlob = base64ToBlob(response.audio_data, `audio/${response.format}`);
            const url = URL.createObjectURL(audioBlob);
            setAudioUrl(url);

            // Decode audio data for visualization
            const arrayBuffer = await audioBlob.arrayBuffer();
            if (audioContextRef.current) {
                const decodedBuffer = await audioContextRef.current.decodeAudioData(arrayBuffer);
                setAudioBuffer(decodedBuffer);
            }

            new Audio(url).play();
        } catch (err) {
            console.error('Synthesis failed:', err);
            setError('Speech synthesis failed. Please try again.');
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
        <div className="p-6 bg-gray-800 rounded-lg shadow-xl max-w-2xl mx-auto">
            <h2 className="text-3xl font-bold text-purple-400 mb-6">Speech Synthesis</h2>

            {error && (
                <div className="bg-red-600 text-white p-3 rounded-md mb-4">
                    {error}
                </div>
            )}

            <div className="mb-4">
                <label htmlFor="synthesis-text" className="block text-gray-300 text-sm font-bold mb-2">
                    Text to Synthesize (STORY-812)
                </label>
                <textarea
                    id="synthesis-text"
                    className="shadow appearance-none border rounded w-full py-3 px-4 text-gray-700 leading-tight focus:outline-none focus:shadow-outline bg-gray-700 border-gray-600 placeholder-gray-400 text-white"
                    rows={6}
                    value={text}
                    onChange={(e) => setText(e.target.value)}
                    placeholder="Enter text here..."
                ></textarea>
            </div>

            <div className="mb-6">
                <label htmlFor="voice-select" className="block text-gray-300 text-sm font-bold mb-2">
                    Select Voice (STORY-803)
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
                {voices.length > 0 && (
                    <p className="text-xs text-gray-400 mt-1">
                        Currently selected: {DOMPurify.sanitize(voices.find(v => v.id === selectedVoiceId)?.name || '')}
                    </p>
                )}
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
                {/* STORY-UI-003: Pitch Customization */}
                <div>
                    <label htmlFor="pitch-slider" className="block text-gray-300 text-sm font-bold mb-2">
                        Pitch: {pitch.toFixed(1)} semitones (STORY-UI-003)
                    </label>
                    <input
                        type="range"
                        id="pitch-slider"
                        min="-12" // -1 octave
                        max="12"  // +1 octave
                        step="1"
                        value={pitch}
                        onChange={(e) => setPitch(parseFloat(e.target.value))}
                        className="w-full h-2 bg-gray-700 rounded-lg appearance-none cursor-pointer range-lg accent-purple-500"
                        disabled={isLoading}
                    />
                </div>
                {/* STORY-UI-004: Volume/Gain Customization */}
                <div>
                    <label htmlFor="volume-slider" className="block text-gray-300 text-sm font-bold mb-2">
                        Volume/Gain: {volume.toFixed(1)}x (STORY-UI-004)
                    </label>
                    <input
                        type="range"
                        id="volume-slider"
                        min="0.0"
                        max="2.0"
                        step="0.1"
                        value={volume}
                        onChange={(e) => setVolume(parseFloat(e.target.value))}
                        className="w-full h-2 bg-gray-700 rounded-lg appearance-none cursor-pointer range-lg accent-purple-500"
                        disabled={isLoading}
                    />
                </div>
            </div>

            <button
                onClick={handleSynthesize}
                className="bg-purple-600 hover:bg-purple-700 text-white font-bold py-3 px-6 rounded-lg focus:outline-none focus:shadow-outline transition duration-200 ease-in-out disabled:opacity-50 disabled:cursor-not-allowed"
                disabled={isLoading || !text || !selectedVoiceId}
            >
                {isLoading ? 'Synthesizing...' : 'Synthesize Speech (STORY-804)'}
            </button>

            {isLoading && (
                <p className="mt-4 text-purple-300 text-lg animate-pulse">
                    Generating audio... (STORY-809)
                </p>
            )}

            {audioUrl && (
                <div className="mt-6">
                    <h3 className="text-xl font-semibold text-gray-200 mb-2">Playback</h3>
                    <audio controls src={audioUrl} className="w-full"></audio>
                </div>
            )}

            {/* STORY-UI-001 & STORY-UI-002: Audio Visualizations */}
            {audioBuffer && (
                <div className="mt-6">
                    <AudioVisualizer audioBuffer={audioBuffer} />
                </div>
            )}
        </div>
    );
};

export default SynthesisPanel;
