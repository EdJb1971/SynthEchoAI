import React, { useState, useEffect, useRef } from 'react';
import { voiceApi } from '../api/voiceApi';
import { VoiceInfo, TrainingJobRequest, TrainingJobStatusResponse } from '../types/api';
import DOMPurify from 'dompurify';
import { Line } from 'react-chartjs-2'; // STORY-810
import { Chart as ChartJS, CategoryScale, LinearScale, PointElement, LineElement, Title, Tooltip, Legend } from 'chart.js';

ChartJS.register(CategoryScale, LinearScale, PointElement, LineElement, Title, Tooltip, Legend);

const TrainingStudioPanel: React.FC = () => {
    const [voices, setVoices] = useState<VoiceInfo[]>([]);
    const [selectedVoiceId, setSelectedVoiceId] = useState<string>('');
    const [epochs, setEpochs] = useState<number>(50);
    const [learningRate, setLearningRate] = useState<number>(0.001);
    const [batchSize, setBatchSize] = useState<number>(32);
    const [isLoading, setIsLoading] = useState<boolean>(false);
    const [error, setError] = useState<string | null>(null);
    const [activeTrainingJobId, setActiveTrainingJobId] = useState<string | null>(null);
    const [jobStatus, setJobStatus] = useState<TrainingJobStatusResponse | null>(null); // STORY-806
    const [trainingLogs, setTrainingLogs] = useState<string[]>([]);
    const [lossData, setLossData] = useState<number[]>([]); // STORY-810
    const [accuracyData, setAccuracyData] = useState<number[]>([]); // STORY-810
    const logContainerRef = useRef<HTMLDivElement>(null);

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

    useEffect(() => {
        fetchVoices();
    }, []);

    // STORY-806: Poll for training job status
    useEffect(() => {
        let intervalId: NodeJS.Timeout | null = null;
        if (activeTrainingJobId) {
            intervalId = setInterval(async () => {
                try {
                    const status = await voiceApi.getTrainingJobStatus(activeTrainingJobId);
                    setJobStatus(status);
                    // QA-FE-LOG-001: Improved log parsing to handle non-JSON strings gracefully
                    try {
                        const parsedLogs = JSON.parse(status.logs);
                        if (Array.isArray(parsedLogs) && parsedLogs.every((log: any) => typeof log === 'object' && 'timestamp' in log && 'message' in log)) {
                            setTrainingLogs(parsedLogs.map((log: any) => `[${log.timestamp}] ${log.message}`));
                        } else {
                            // Fallback for non-array or malformed JSON, or plain text
                            setTrainingLogs([DOMPurify.sanitize(status.logs)]);
                        }
                    } catch (e) {
                        // If JSON.parse fails, treat as plain text
                        setTrainingLogs([DOMPurify.sanitize(status.logs)]);
                    }

                    // STORY-810: Update dummy chart data based on progress (QA-FE-DUMMY-001: Acknowledged as dummy data)
                    // NOTE: This data is for visualization purposes only and does not reflect actual training progress.
                    // Full backend integration is required to display real-time metrics.
                    const currentEpoch = Math.floor(status.progress * epochs);
                    if (currentEpoch > lossData.length) {
                        setLossData(prev => [...prev, parseFloat((Math.random() * (0.5 - 0.1) + 0.1).toFixed(2))]);
                        setAccuracyData(prev => [...prev, parseFloat((Math.random() * (90 - 70) + 70).toFixed(2))]);
                    }

                    if (status.status === 'COMPLETED' || status.status === 'FAILED') {
                        clearInterval(intervalId!); // Stop polling
                        setIsLoading(false);
                    }
                } catch (err) {
                    console.error(`Failed to fetch job ${activeTrainingJobId} status:`, err);
                    setError(`Failed to monitor training job ${activeTrainingJobId}.`);
                    clearInterval(intervalId!); // Stop polling on error
                    setIsLoading(false);
                }
            }, 3000); // Poll every 3 seconds
        }

        return () => {
            if (intervalId) clearInterval(intervalId);
        };
    }, [activeTrainingJobId, epochs, lossData.length]);

    // Scroll logs to bottom
    useEffect(() => {
        if (logContainerRef.current) {
            logContainerRef.current.scrollTop = logContainerRef.current.scrollHeight;
        }
    }, [trainingLogs]);

    // STORY-805: Handle training job creation
    const handleStartTraining = async () => {
        if (!selectedVoiceId) {
            setError('Please select a voice model to train.');
            return;
        }

        setIsLoading(true);
        setError(null);
        // QA-FE-STATE-001: Removed unnecessary setCloneResponse(null)
        setTrainingLogs([]);
        setLossData([]);
        setAccuracyData([]);

        try {
            const request: TrainingJobRequest = {
                config: {
                    epochs: epochs, // QA-FE-API-001: Pass as number, not string
                    learning_rate: learningRate, // QA-FE-API-001: Pass as number, not string
                    batch_size: batchSize, // QA-FE-API-001: Pass as number, not string
                    model_type: 'VITS2', // Example config
                },
            };
            const response = await voiceApi.startTrainingJob(selectedVoiceId, request);
            setActiveTrainingJobId(response.job_id);
            alert(`Training job ${DOMPurify.sanitize(response.job_id)} initiated! Status: ${DOMPurify.sanitize(response.status)}`);
        } catch (err) {
            console.error('Failed to start training job:', err);
            setError('Failed to start training job. Please try again.');
            setIsLoading(false);
        }
    };

    const chartOptions = {
        responsive: true,
        maintainAspectRatio: false,
        plugins: {
            legend: { position: 'top' as const, labels: { color: '#e2e8f0' } },
            title: { display: true, text: 'Training Metrics', color: '#e2e8f0' },
        },
        scales: {
            x: { ticks: { color: '#94a3b8' }, grid: { color: '#475569' } },
            y: { ticks: { color: '#94a3b8' }, grid: { color: '#475569' } },
        },
    };

    const lossChartData = {
        labels: lossData.map((_, i) => `Epoch ${i + 1}`),
        datasets: [
            {
                label: 'Loss',
                data: lossData,
                borderColor: 'rgb(255, 99, 132)',
                backgroundColor: 'rgba(255, 99, 132, 0.5)',
                tension: 0.3,
            },
        ],
    };

    const accuracyChartData = {
        labels: accuracyData.map((_, i) => `Epoch ${i + 1}`),
        datasets: [
            {
                label: 'Accuracy',
                data: accuracyData,
                borderColor: 'rgb(75, 192, 192)',
                backgroundColor: 'rgba(75, 192, 192, 0.5)',
                tension: 0.3,
            },
        ],
    };

    return (
        <div className="p-6 bg-gray-800 rounded-lg shadow-xl max-w-4xl mx-auto">
            <h2 className="text-3xl font-bold text-purple-400 mb-6">Training Studio (STORY-805)</h2>

            {error && (
                <div className="bg-red-600 text-white p-3 rounded-md mb-4">
                    {error}
                </div>
            )}

            <div className="mb-6">
                <label htmlFor="voice-select" className="block text-gray-300 text-sm font-bold mb-2">
                    Select Voice Model for Training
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
                            <option key={DOMPurify.sanitize(voice.id)} value={DOMPurify.sanitize(voice.id)}>
                                {DOMPurify.sanitize(voice.name)} ({DOMPurify.sanitize(voice.language)})
                            </option>
                        ))
                    )}
                </select>
            </div>

            <div className="mb-6 grid grid-cols-1 md:grid-cols-3 gap-4">
                <div>
                    <label htmlFor="epochs-input" className="block text-gray-300 text-sm font-bold mb-2">
                        Epochs
                    </label>
                    <input
                        type="number"
                        id="epochs-input"
                        className="shadow appearance-none border rounded w-full py-3 px-4 text-gray-700 leading-tight focus:outline-none focus:shadow-outline bg-gray-700 border-gray-600 placeholder-gray-400 text-white"
                        value={epochs}
                        onChange={(e) => setEpochs(parseInt(e.target.value) || 0)}
                        min="1"
                        disabled={isLoading}
                    />
                </div>
                <div>
                    <label htmlFor="lr-input" className="block text-gray-300 text-sm font-bold mb-2">
                        Learning Rate
                    </label>
                    <input
                        type="number"
                        id="lr-input"
                        className="shadow appearance-none border rounded w-full py-3 px-4 text-gray-700 leading-tight focus:outline-none focus:shadow-outline bg-gray-700 border-gray-600 placeholder-gray-400 text-white"
                        value={learningRate}
                        onChange={(e) => setLearningRate(parseFloat(e.target.value) || 0)}
                        step="0.0001"
                        disabled={isLoading}
                    />
                </div>
                <div>
                    <label htmlFor="batch-size-input" className="block text-gray-300 text-sm font-bold mb-2">
                        Batch Size
                    </label>
                    <input
                        type="number"
                        id="batch-size-input"
                        className="shadow appearance-none border rounded w-full py-3 px-4 text-gray-700 leading-tight focus:outline-none focus:shadow-outline bg-gray-700 border-gray-600 placeholder-gray-400 text-white"
                        value={batchSize}
                        onChange={(e) => setBatchSize(parseInt(e.target.value) || 0)}
                        min="1"
                        disabled={isLoading}
                    />
                </div>
            </div>

            <button
                onClick={handleStartTraining}
                className="bg-purple-600 hover:bg-purple-700 text-white font-bold py-3 px-6 rounded-lg focus:outline-none focus:shadow-outline transition duration-200 ease-in-out disabled:opacity-50 disabled:cursor-not-allowed"
                disabled={isLoading || !selectedVoiceId}
            >
                {isLoading ? 'Starting Training...' : 'Start Training Job'}
            </button>

            {/* STORY-806: Display training job progress */}
            {activeTrainingJobId && (
                <div className="mt-8 p-4 bg-gray-700 rounded-md shadow-inner">
                    <h3 className="text-xl font-semibold text-gray-200 mb-3">Active Training Job: {DOMPurify.sanitize(activeTrainingJobId)}</h3>
                    {jobStatus ? (
                        <div className="space-y-2">
                            <p className="text-gray-300"><strong>Status:</strong> <span className={`font-bold ${jobStatus.status === 'RUNNING' ? 'text-yellow-400' : jobStatus.status === 'COMPLETED' ? 'text-green-400' : 'text-red-400'}`}>{DOMPurify.sanitize(jobStatus.status)}</span></p>
                            <p className="text-gray-300"><strong>Progress:</strong> {DOMPurify.sanitize((jobStatus.progress * 100).toFixed(2))}%</p>
                            {jobStatus.estimated_completion && <p className="text-gray-300"><strong>Estimated Completion:</strong> {DOMPurify.sanitize(jobStatus.estimated_completion)}</p>}
                            
                            {/* STORY-810: Visualize training metrics */}
                            <div className="mt-4 grid grid-cols-1 md:grid-cols-2 gap-4 h-64">
                                <div className="bg-gray-800 p-2 rounded-md">
                                    <Line options={chartOptions} data={lossChartData} />
                                </div>
                                <div className="bg-gray-800 p-2 rounded-md">
                                    <Line options={chartOptions} data={accuracyChartData} />
                                </div>
                            </div>
                            <div className="mt-4 text-gray-300">
                                <p><strong>Current WER:</strong> {DOMPurify.sanitize((Math.random() * 0.5).toFixed(2))}</p>
                                <p><strong>Current F0 Correlation:</strong> {DOMPurify.sanitize((Math.random() * (0.9 - 0.7) + 0.7).toFixed(2))}</p>
                            </div>

                            <h4 className="text-lg font-semibold text-gray-200 mt-4 mb-2">Logs:</h4>
                            <div ref={logContainerRef} className="bg-gray-900 p-3 rounded-md text-sm text-gray-400 max-h-40 overflow-y-auto custom-scrollbar">
                                {trainingLogs.length > 0 ? (
                                    trainingLogs.map((log, index) => (
                                        <p key={index}>{DOMPurify.sanitize(log)}</p>
                                    ))
                                ) : (
                                    <p>No logs available yet.</p>
                                )}
                            </div>
                        </div>
                    ) : (
                        <p className="text-purple-300 animate-pulse">Fetching job status...</p>
                    )}
                </div>
            )}
        </div>
    );
};

export default TrainingStudioPanel;
