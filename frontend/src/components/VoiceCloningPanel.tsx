import React, { useState, useCallback } from 'react';
import { useDropzone } from 'react-dropzone'; // STORY-801
import { voiceApi } from '../api/voiceApi';
import { VoiceCloneRequest, VoiceCloneResponse } from '../types/api';
import DOMPurify from 'dompurify';

const VoiceCloningPanel: React.FC = () => {
    const [audioFile, setAudioFile] = useState<File | null>(null);
    const [newVoiceName, setNewVoiceName] = useState<string>('');
    const [isLoading, setIsLoading] = useState<boolean>(false);
    const [error, setError] = useState<string | null>(null);
    const [cloneResponse, setCloneResponse] = useState<VoiceCloneResponse | null>(null); // STORY-802

    const onDrop = useCallback((acceptedFiles: File[]) => {
        if (acceptedFiles.length > 0) {
            const file = acceptedFiles[0];
            if (file.type.startsWith('audio/')) {
                setAudioFile(file);
                setError(null);
            } else {
                setError('Please upload a valid audio file.');
                setAudioFile(null);
            }
        }
    }, []);

    const { getRootProps, getInputProps, isDragActive } = useDropzone({
        onDrop,
        accept: { 'audio/*': ['.mp3', '.wav', '.flac', '.ogg'] },
        maxFiles: 1,
    });

    // Helper to convert File to Base64
    const fileToBase64 = (file: File): Promise<string> => {
        return new Promise((resolve, reject) => {
            const reader = new FileReader();
            reader.readAsDataURL(file);
            reader.onload = () => {
                const base64String = (reader.result as string).split(',')[1];
                resolve(base64String);
            };
            reader.onerror = (error) => reject(error);
        });
    };

    // STORY-801: Handle voice cloning initiation
    const handleCloneVoice = async () => {
        if (!audioFile || !newVoiceName.trim()) {
            setError('Please upload an audio file and enter a new voice name.');
            return;
        }

        setIsLoading(true);
        setError(null);
        setCloneResponse(null);

        try {
            const audioBase64 = await fileToBase64(audioFile);
            const request: VoiceCloneRequest = {
                audio_samples: audioBase64,
                new_voice_name: newVoiceName.trim(),
                parameters: { 'quality': 'high' }, 
            };
            const response = await voiceApi.cloneVoice(request);
            setCloneResponse(response);
            alert(`Voice cloning job ${DOMPurify.sanitize(response.job_id)} initiated! Status: ${DOMPurify.sanitize(response.status)}`);
        } catch (err) {
            console.error('Voice cloning failed:', err);
            setError('Failed to initiate voice cloning. Please try again.');
        } finally {
            setIsLoading(false);
        }
    };

    return (
        <div className="p-6 bg-gray-800 rounded-lg shadow-xl max-w-2xl mx-auto">
            <h2 className="text-3xl font-bold text-purple-400 mb-6">Voice Cloning Studio (STORY-801)</h2>

            {error && (
                <div className="bg-red-600 text-white p-3 rounded-md mb-4">
                    {error}
                </div>
            )}

            <div className="mb-6">
                <label htmlFor="new-voice-name" className="block text-gray-300 text-sm font-bold mb-2">
                    New Voice Name
                </label>
                <input
                    type="text"
                    id="new-voice-name"
                    className="shadow appearance-none border rounded w-full py-3 px-4 text-gray-700 leading-tight focus:outline-none focus:shadow-outline bg-gray-700 border-gray-600 placeholder-gray-400 text-white"
                    value={newVoiceName}
                    onChange={(e) => setNewVoiceName(e.target.value)}
                    placeholder="e.g., My Custom Voice"
                    disabled={isLoading}
                />
            </div>

            <div className="mb-6">
                <label className="block text-gray-300 text-sm font-bold mb-2">
                    Upload Audio Sample (STORY-801)
                </label>
                <div
                    {...getRootProps()}
                    className={`border-2 border-dashed rounded-lg p-6 text-center cursor-pointer transition duration-200 ease-in-out
                                ${isDragActive ? 'border-purple-500 bg-gray-700' : 'border-gray-600 hover:border-purple-500 bg-gray-700'}`}
                >
                    <input {...getInputProps()} disabled={isLoading} />
                    {audioFile ? (
                        <p className="text-green-400">File selected: {DOMPurify.sanitize(audioFile.name)}</p>
                    ) : isDragActive ? (
                        <p className="text-purple-300">Drop the audio file here...</p>
                    ) : (
                        <p className="text-gray-400">Drag 'n' drop an audio file here, or click to select one</p>
                    )}
                    <p className="text-xs text-gray-500 mt-2">Supported formats: MP3, WAV, FLAC, OGG</p>
                </div>
            </div>

            <button
                onClick={handleCloneVoice}
                className="bg-purple-600 hover:bg-purple-700 text-white font-bold py-3 px-6 rounded-lg focus:outline-none focus:shadow-outline transition duration-200 ease-in-out disabled:opacity-50 disabled:cursor-not-allowed"
                disabled={isLoading || !audioFile || !newVoiceName.trim()}
            >
                {isLoading ? 'Cloning Voice...' : 'Start Voice Cloning'}
            </button>

            {/* STORY-802: Display voice cloning progress */}
            {cloneResponse && (
                <div className="mt-6 p-4 bg-gray-700 rounded-md shadow-inner">
                    <h3 className="text-xl font-semibold text-gray-200 mb-2">Cloning Job Status</h3>
                    <p className="text-gray-300 mb-1"><strong>Job ID:</strong> {DOMPurify.sanitize(cloneResponse.job_id)}</p>
                    <p className="text-gray-300 mb-1"><strong>Status:</strong> <span className={`font-bold ${cloneResponse.status === 'ACCEPTED' ? 'text-yellow-400' : 'text-green-400'}`}>{DOMPurify.sanitize(cloneResponse.status)}</span></p>
                    <p className="text-gray-300"><strong>Message:</strong> {DOMPurify.sanitize(cloneResponse.message)}</p>
                    {isLoading && (
                        <p className="mt-2 text-purple-300 text-lg animate-pulse">Processing...</p>
                    )}
                </div>
            )}
        </div>
    );
};

export default VoiceCloningPanel;
