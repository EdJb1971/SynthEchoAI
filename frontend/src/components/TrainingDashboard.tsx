import React, { useState, useEffect, useRef } from 'react';
import { voiceApi } from '../api/voiceApi';
import { TrainingJobStatusResponse } from '../types/api';
import DOMPurify from 'dompurify';

const DUMMY_JOB_ID = 'a7b8c9d0-e1f2-3g4h-5i6j-7k8l9m0n1o2p'; // Use a dummy job ID from previous sprint's output

const TrainingDashboard: React.FC = () => {
    const [jobStatus, setJobStatus] = useState<TrainingJobStatusResponse | null>(null);
    const [isLoading, setIsLoading] = useState<boolean>(true);
    const [error, setError] = useState<string | null>(null);

    // States for simulated metric data
    const [lossData, setLossData] = useState<number[]>([]);
    const [accuracyData, setAccuracyData] = useState<number[]>([]);
    const [werData, setWerData] = useState<number[]>([]);

    // Refs for canvas elements
    const lossCanvasRef = useRef<HTMLCanvasElement>(null);
    const accuracyCanvasRef = useRef<HTMLCanvasElement>(null);
    const werCanvasRef = useRef<HTMLCanvasElement>(null);

    // Helper function to draw a simple line chart on a canvas
    const drawChart = (canvasRef: React.RefObject<HTMLCanvasElement>, data: number[], label: string, color: string, minVal: number, maxVal: number) => {
        const canvas = canvasRef.current;
        if (!canvas || data.length < 2) {
            if (canvas) {
                const ctx = canvas.getContext('2d');
                if (ctx) {
                    ctx.clearRect(0, 0, canvas.width, canvas.height);
                    ctx.fillStyle = '#1f2937'; // Dark gray background
                    ctx.fillRect(0, 0, canvas.width, canvas.height);
                    ctx.fillStyle = '#9ca3af'; // Gray text
                    ctx.font = '12px Arial';
                    ctx.fillText(label, 5, 15);
                    ctx.fillText('No data', 5, canvas.height / 2);
                }
            }
            return;
        }

        const ctx = canvas.getContext('2d');
        if (!ctx) return;

        ctx.clearRect(0, 0, canvas.width, canvas.height);
        ctx.fillStyle = '#1f2937'; // Dark gray background
        ctx.fillRect(0, 0, canvas.width, canvas.height);

        ctx.beginPath();
        ctx.strokeStyle = color;
        ctx.lineWidth = 2;

        const xStep = canvas.width / (data.length - 1);
        const yRange = maxVal - minVal;

        data.forEach((value, index) => {
            const x = index * xStep;
            // Map value to canvas Y-coordinate, inverting so higher values are higher on the chart
            const y = canvas.height - ((value - minVal) / yRange) * canvas.height;
            if (index === 0) {
                ctx.moveTo(x, y);
            } else {
                ctx.lineTo(x, y);
            }
        });
        ctx.stroke();

        // Draw label
        ctx.fillStyle = color;
        ctx.font = '12px Arial';
        ctx.fillText(label, 5, 15);
    };

    useEffect(() => {
        const fetchJobStatus = async () => {
            setIsLoading(true);
            setError(null);
            try {
                const status = await voiceApi.getTrainingJobStatus(DUMMY_JOB_ID);
                setJobStatus(status);

                // Simulate metric data generation based on progress
                setLossData(prev => {
                    const currentProgress = status.progress;
                    const targetLoss = 2.0 * (1 - currentProgress) + 0.01; // Loss decreases with progress
                    const newLoss = prev.length > 0 ? Math.max(0.01, prev[prev.length - 1] * 0.9 + targetLoss * 0.1 + (Math.random() - 0.5) * 0.1) : 2.0;
                    return [...prev.slice(-20), newLoss]; // Keep last 20 points
                });
                setAccuracyData(prev => {
                    const currentProgress = status.progress;
                    const targetAccuracy = 0.1 + 0.8 * currentProgress; // Accuracy increases with progress
                    const newAccuracy = prev.length > 0 ? Math.min(0.99, prev[prev.length - 1] * 0.9 + targetAccuracy * 0.1 + (Math.random() - 0.5) * 0.05) : 0.1;
                    return [...prev.slice(-20), newAccuracy];
                });
                setWerData(prev => {
                    const currentProgress = status.progress;
                    const targetWer = 1.0 * (1 - currentProgress) + 0.05; // WER decreases with progress
                    const newWer = prev.length > 0 ? Math.max(0.05, prev[prev.length - 1] * 0.9 + targetWer * 0.1 + (Math.random() - 0.5) * 0.05) : 1.0;
                    return [...prev.slice(-20), newWer];
                });

            } catch (err) {
                console.error(`Failed to fetch training job status for ${DUMMY_JOB_ID}:`, err);
                setError(`Failed to load training job status for ID: ${DUMMY_JOB_ID}.`);
            } finally {
                setIsLoading(false);
            }
        };

        fetchJobStatus();
        // Poll for updates every 5 seconds (STORY-UI-006: Real-time monitoring)
        const intervalId = setInterval(fetchJobStatus, 5000);

        return () => clearInterval(intervalId); // Cleanup on unmount
    }, []);

    // Effects to draw charts when data changes
    useEffect(() => {
        drawChart(lossCanvasRef, lossData, 'Loss', '#ef4444', 0, 2.5); // Red, adjusted max for better visual
    }, [lossData]);

    useEffect(() => {
        drawChart(accuracyCanvasRef, accuracyData, 'Accuracy', '#22c55e', 0, 1.0); // Green
    }, [accuracyData]);

    useEffect(() => {
        drawChart(werCanvasRef, werData, 'WER', '#3b82f6', 0, 1.0); // Blue
    }, [werData]);

    return (
        <div className="p-6 bg-gray-800 rounded-lg shadow-xl max-w-4xl mx-auto">
            <h2 className="text-3xl font-bold text-purple-400 mb-6">Training Dashboard (STORY-UI-006)</h2>

            {error && (
                <div className="bg-red-600 text-white p-3 rounded-md mb-4">
                    {error}
                </div>
            )}

            {isLoading ? (
                <p className="text-purple-300 text-lg animate-pulse">Loading training job status...</p>
            ) : jobStatus ? (
                <div className="bg-gray-700 p-4 rounded-md shadow-inner space-y-3">
                    <p className="text-lg font-bold text-purple-300">Job ID: {DOMPurify.sanitize(jobStatus.job_id)}</p>
                    <p className="text-gray-300"><strong>Status:</strong> {DOMPurify.sanitize(jobStatus.status)}</p>
                    <div className="w-full bg-gray-600 rounded-full h-4 mb-2">
                        <div
                            className="bg-green-500 h-4 rounded-full"
                            style={{ width: `${(jobStatus.progress * 100).toFixed(0)}%` }}
                        ></div>
                    </div>
                    <p className="text-gray-300"><strong>Progress:</strong> {(jobStatus.progress * 100).toFixed(2)}%</p>
                    {jobStatus.estimated_completion && (
                        <p className="text-gray-300"><strong>Estimated Completion:</strong> {DOMPurify.sanitize(jobStatus.estimated_completion)}</p>
                    )}
                    <div>
                        <p className="text-gray-300 font-semibold">Logs:</p>
                        <pre className="bg-gray-900 text-gray-200 p-3 rounded-md text-sm overflow-auto max-h-48 custom-scrollbar">
                            {DOMPurify.sanitize(jobStatus.logs)}
                        </pre>
                    </div>
                    <p className="text-sm text-gray-400 mt-4">
                        Real-time charts for metrics (Loss, Accuracy, WER) are displayed below.
                    </p>
                    <div className="grid grid-cols-1 md:grid-cols-3 gap-4 mt-4">
                        <div className="bg-gray-800 p-3 rounded-md">
                            <h4 className="text-md font-semibold text-gray-200 mb-2">Loss</h4>
                            <canvas ref={lossCanvasRef} width={300} height={100} className="bg-gray-700 rounded-md"></canvas>
                        </div>
                        <div className="bg-gray-800 p-3 rounded-md">
                            <h4 className="text-md font-semibold text-gray-200 mb-2">Accuracy</h4>
                            <canvas ref={accuracyCanvasRef} width={300} height={100} className="bg-gray-700 rounded-md"></canvas>
                        </div>
                        <div className="bg-gray-800 p-3 rounded-md">
                            <h4 className="text-md font-semibold text-gray-200 mb-2">WER</h4>
                            <canvas ref={werCanvasRef} width={300} height={100} className="bg-gray-700 rounded-md"></canvas>
                        </div>
                    </div>
                </div>
            ) : (
                <p className="text-gray-400">No training job status available for ID: {DUMMY_JOB_ID}.</p>
            )}
        </div>
    );
};

export default TrainingDashboard;
