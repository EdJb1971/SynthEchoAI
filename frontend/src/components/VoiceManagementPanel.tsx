import React, { useState, useEffect } from 'react';
import { voiceApi } from '../api/voiceApi';
import { VoiceInfo } from '../types/api';
import DOMPurify from 'dompurify'; 

const VoiceManagementPanel: React.FC = () => {
    const [voices, setVoices] = useState<VoiceInfo[]>([]);
    const [selectedVoice, setSelectedVoice] = useState<VoiceInfo | null>(null);
    const [isLoading, setIsLoading] = useState<boolean>(true);
    const [error, setError] = useState<string | null>(null);
    const [importFile, setImportFile] = useState<File | null>(null);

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

    useEffect(() => {
        fetchVoices();
    }, []);

    const handleVoiceSelect = async (voiceId: string) => {
        setSelectedVoice(null); 
        setError(null);
        try {
            const details = await voiceApi.getVoiceDetails(voiceId);
            setSelectedVoice(details);
        } catch (err) {
            console.error(`Failed to fetch details for voice ${voiceId}:`, err);
            setError(`Failed to load details for voice ${voiceId}.`);
        }
    };

    // STORY-813: Handle voice import (QA-FE-PLACEHOLDER-001: Implemented simulated API call)
    const handleImportVoice = async () => {
        if (!importFile) {
            alert('Please select a file to import.');
            return;
        }
        setIsLoading(true);
        setError(null);
        try {
            const formData = new FormData();
            formData.append('file', importFile);
            // Add other metadata if needed, e.g., formData.append('name', 'My Imported Voice');
            const importedVoice = await voiceApi.importVoice(formData);
            alert(`Voice '${DOMPurify.sanitize(importedVoice.name)}' imported successfully!`);
            setImportFile(null);
            await fetchVoices(); // Refresh list
        } catch (err) {
            console.error('Failed to import voice:', err);
            setError('Failed to import voice. Please try again.');
        } finally {
            setIsLoading(false);
        }
    };

    // STORY-813: Handle voice export (QA-FE-PLACEHOLDER-002: Implemented simulated API call)
    const handleExportVoice = async () => {
        if (!selectedVoice) {
            alert('Please select a voice to export.');
            return;
        }
        setIsLoading(true);
        setError(null);
        try {
            const response = await voiceApi.exportVoice(selectedVoice.id);
            alert(`${DOMPurify.sanitize(response.message)} ${response.downloadUrl ? `(Download URL: ${DOMPurify.sanitize(response.downloadUrl)})` : ''}`);
        } catch (err) {
            console.error('Failed to export voice:', err);
            setError('Failed to export voice. Please try again.');
        } finally {
            setIsLoading(false);
        }
    };

    // STORY-813: Handle voice deletion (QA-FE-PLACEHOLDER-003: Implemented simulated API call)
    const handleDeleteVoice = async () => {
        if (!selectedVoice) {
            alert('Please select a voice to delete.');
            return;
        }
        if (!window.confirm(`Are you sure you want to delete voice "${selectedVoice.name}"?`)) {
            return;
        }
        setIsLoading(true);
        setError(null);
        try {
            const response = await voiceApi.deleteVoice(selectedVoice.id);
            alert(`${DOMPurify.sanitize(response.message)}`);
            setSelectedVoice(null);
            await fetchVoices(); // Refresh list
        } catch (err) {
            console.error('Failed to delete voice:', err);
            setError('Failed to delete voice. Please try again.');
        } finally {
            setIsLoading(false);
        }
    };

    return (
        <div className="p-6 bg-gray-800 rounded-lg shadow-xl max-w-4xl mx-auto">
            <h2 className="text-3xl font-bold text-purple-400 mb-6">Voice Management (STORY-815)</h2>

            {error && (
                <div className="bg-red-600 text-white p-3 rounded-md mb-4">
                    {error}
                </div>
            )}

            {isLoading ? (
                <p className="text-purple-300 text-lg animate-pulse">Loading voice models...</p>
            ) : (
                <div className="grid grid-cols-1 md:grid-cols-2 gap-6">
                    <div>
                        <h3 className="text-xl font-semibold text-gray-200 mb-4">Available Voices (STORY-817)</h3>
                        {voices.length === 0 ? (
                            <p className="text-gray-400">No voice models found.</p>
                        ) : (
                            <ul className="space-y-2 max-h-80 overflow-y-auto custom-scrollbar">
                                {voices.map((voice) => (
                                    <li
                                        key={DOMPurify.sanitize(voice.id)}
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
                        <h3 className="text-xl font-semibold text-gray-200 mb-4">Voice Details (STORY-816)</h3>
                        {selectedVoice ? (
                            <div className="bg-gray-700 p-4 rounded-md shadow-inner">
                                <p className="text-lg font-bold text-purple-300 mb-2">{DOMPurify.sanitize(selectedVoice.name)}</p>
                                <p className="text-gray-300 mb-1"><strong>ID:</strong> {DOMPurify.sanitize(selectedVoice.id)}</p>
                                <p className="text-gray-300 mb-1"><strong>Description:</strong> {DOMPurify.sanitize(selectedVoice.description)}</p>
                                <p className="text-gray-300 mb-1"><strong>Language:</strong> {DOMPurify.sanitize(selectedVoice.language)}</p>
                                <p className="text-gray-300 mb-1"><strong>Sample Rate:</strong> {DOMPurify.sanitize(selectedVoice.sample_rate.toString())} Hz</p>
                                <p className="text-gray-300"><strong>Tags:</strong> {DOMPurify.sanitize(selectedVoice.tags.join(', '))}</p>
                                
                                {/* STORY-813: Action buttons for selected voice */}
                                <div className="mt-4 flex space-x-2">
                                    <button
                                        onClick={handleExportVoice}
                                        className="bg-blue-600 hover:bg-blue-700 text-white font-bold py-2 px-4 rounded-lg text-sm disabled:opacity-50 disabled:cursor-not-allowed"
                                        disabled={isLoading}
                                    >
                                        Export Voice
                                    </button>
                                    <button
                                        onClick={handleDeleteVoice}
                                        className="bg-red-600 hover:bg-red-700 text-white font-bold py-2 px-4 rounded-lg text-sm disabled:opacity-50 disabled:cursor-not-allowed"
                                        disabled={isLoading}
                                    >
                                        Delete Voice
                                    </button>
                                </div>
                            </div>
                        ) : (
                            <p className="text-gray-400">Select a voice from the list to view its details.</p>
                        )}

                        {/* STORY-813: Voice Import Section */}
                        <div className="mt-8 p-4 bg-gray-700 rounded-md shadow-inner">
                            <h3 className="text-xl font-semibold text-gray-200 mb-3">Import New Voice</h3>
                            <input 
                                type="file" 
                                accept=".zip,.onnx,.pth" 
                                onChange={(e) => setImportFile(e.target.files ? e.target.files[0] : null)}
                                className="block w-full text-sm text-gray-300 file:mr-4 file:py-2 file:px-4 file:rounded-full file:border-0 file:text-sm file:font-semibold file:bg-purple-50 file:text-purple-700 hover:file:bg-purple-100"
                                disabled={isLoading}
                            />
                            {importFile && <p className="text-sm text-gray-400 mt-2">Selected: {DOMPurify.sanitize(importFile.name)}</p>}
                            <button
                                onClick={handleImportVoice}
                                className="mt-4 bg-green-600 hover:bg-green-700 text-white font-bold py-2 px-4 rounded-lg text-sm disabled:opacity-50 disabled:cursor-not-allowed"
                                disabled={isLoading || !importFile}
                            >
                                Import Voice
                            </button>
                        </div>
                    </div>
                </div>
            )}
        </div>
    );
};

export default VoiceManagementPanel;
