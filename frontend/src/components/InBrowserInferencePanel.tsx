import React, { useState, useEffect } from 'react';
import DOMPurify from 'dompurify';

const InBrowserInferencePanel: React.FC = () => {
    const [webGpuStatus, setWebGpuStatus] = useState<string>('Checking...');
    const [inferenceResult, setInferenceResult] = useState<string | null>(null);
    const [isInferring, setIsInferring] = useState<boolean>(false);
    const [error, setError] = useState<string | null>(null);

    useEffect(() => {
        if (navigator.gpu) {
            setWebGpuStatus('WebGPU is AVAILABLE!');
        } else {
            setWebGpuStatus('WebGPU is NOT available in this browser.');
        }
    }, []);

    const handleInBrowserInference = async () => {
        setIsInferring(true);
        setInferenceResult(null);
        setError(null);

        try {
            console.log("Simulating in-browser inference...");
            await new Promise(resolve => setTimeout(resolve, 1500)); 

            const dummyInput = "Hello, WebGPU!";
            const dummyOutput = `Processed "${dummyInput}" in browser. Result: ${dummyInput.split('').reverse().join('')}`;
            setInferenceResult(dummyOutput);

        } catch (err) {
            console.error('In-browser inference failed:', err);
            setError('In-browser inference failed. Check console for details.');
        } finally {
            setIsInferring(false);
        }
    };

    return (
        <div className="p-6 bg-gray-800 rounded-lg shadow-xl max-w-2xl mx-auto">
            <h2 className="text-3xl font-bold text-purple-400 mb-6">In-Browser Inference</h2>

            {error && (
                <div className="bg-red-600 text-white p-3 rounded-md mb-4">
                    {DOMPurify.sanitize(error)}
                </div>
            )}

            <div className="mb-6">
                <h3 className="text-xl font-semibold text-gray-200 mb-2">WebGPU Status</h3>
                <p className={`text-lg font-medium ${webGpuStatus.includes('AVAILABLE') ? 'text-green-400' : 'text-red-400'}`}>
                    {DOMPurify.sanitize(webGpuStatus)}
                </p>
                <p className="text-sm text-gray-400 mt-2">
                    WebGPU is crucial for high-performance, client-side ML inference.
                </p>
            </div>

            <div className="mb-6">
                <h3 className="text-xl font-semibold text-gray-200 mb-2">In-Browser Model Demo</h3>
                <p className="text-gray-300 mb-4">
                    This demonstrates a simple client-side processing task.
                    Full TTS inference in-browser would involve loading a specialized model (e.g., ONNX.js, WebGPU-optimized).
                </p>
                <button
                    onClick={handleInBrowserInference}
                    className="bg-blue-600 hover:bg-blue-700 text-white font-bold py-3 px-6 rounded-lg focus:outline-none focus:shadow-outline transition duration-200 ease-in-out disabled:opacity-50 disabled:cursor-not-allowed"
                    disabled={isInferring}
                >
                    {isInferring ? 'Processing...' : 'Run Simple In-Browser Inference'}
                </button>

                {isInferring && (
                    <p className="mt-4 text-blue-300 text-lg animate-pulse">
                        Running client-side model...
                    </p>
                )}

                {inferenceResult && (
                    <div className="mt-6 bg-gray-700 p-4 rounded-md shadow-inner">
                        <h4 className="text-md font-semibold text-gray-200 mb-2">Inference Output:</h4>
                        <p className="text-gray-300 whitespace-pre-wrap break-words">
                            {DOMPurify.sanitize(inferenceResult)}
                        </p>
                    </div>
                )}
            </div>
        </div>
    );
};

export default InBrowserInferencePanel;
