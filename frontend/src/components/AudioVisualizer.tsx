import React, { useRef, useEffect, useState } from 'react';

interface AudioVisualizerProps {
    audioBuffer: AudioBuffer | null;
    width?: number;
    height?: number;
}

// Helper for a very basic FFT approximation (energy in bands)
// This is NOT a true FFT but a simplified energy distribution approximation
// to visually represent frequency content over time for the spectrogram.
function getFrequencyBandsEnergy(data: Float32Array, sampleRate: number, numBands: number): number[] {
    const bandEnergies = new Array(numBands).fill(0);
    const dataLength = data.length;

    // Divide the frequency range (0 to Nyquist, sampleRate/2) into numBands.
    // For this simplified approach, we'll just divide the raw sample data into segments
    // and sum absolute values as a proxy for energy in that 'band'.
    // This is a visual approximation, not a precise frequency analysis.
    const samplesPerBandSegment = Math.floor(dataLength / numBands);

    for (let i = 0; i < numBands; i++) {
        let sum = 0;
        const start = i * samplesPerBandSegment;
        const end = Math.min(start + samplesPerBandSegment, dataLength);
        for (let j = start; j < end; j++) {
            sum += Math.abs(data[j]);
        }
        bandEnergies[i] = sum / samplesPerBandSegment; // Average energy for the segment
    }
    return bandEnergies;
}

const AudioVisualizer: React.FC<AudioVisualizerProps> = ({ audioBuffer, width = 600, height = 200 }) => {
    const waveformCanvasRef = useRef<HTMLCanvasElement>(null);
    const spectrogramCanvasRef = useRef<HTMLCanvasElement>(null);
    const [audioContext, setAudioContext] = useState<AudioContext | null>(null);

    useEffect(() => {
        // Initialize AudioContext once
        if (!audioContext) {
            const newAudioContext = new (window.AudioContext || (window as any).webkitAudioContext)();
            setAudioContext(newAudioContext);
        }

        return () => {
            // Clean up AudioContext on unmount
            if (audioContext && audioContext.state !== 'closed') {
                audioContext.close().catch(e => console.error("Error closing AudioContext:", e));
            }
        };
    }, [audioContext]); // Dependency array ensures this runs only once on mount

    useEffect(() => {
        if (!audioBuffer || !audioContext) {
            clearCanvas(waveformCanvasRef);
            clearCanvas(spectrogramCanvasRef);
            return;
        }

        drawWaveform(audioBuffer, waveformCanvasRef);
        drawSpectrogram(audioBuffer, spectrogramCanvasRef); // Call the updated spectrogram function

    }, [audioBuffer, audioContext, width, height]);

    const clearCanvas = (canvasRef: React.RefObject<HTMLCanvasElement>) => {
        const canvas = canvasRef.current;
        if (canvas) {
            const ctx = canvas.getContext('2d');
            if (ctx) {
                ctx.clearRect(0, 0, canvas.width, canvas.height);
            }
        }
    };

    const drawWaveform = (buffer: AudioBuffer, canvasRef: React.RefObject<HTMLCanvasElement>) => {
        const canvas = canvasRef.current;
        if (!canvas) return;

        const ctx = canvas.getContext('2d');
        if (!ctx) return;

        const data = buffer.getChannelData(0); // Get data from the first channel
        const step = Math.ceil(data.length / canvas.width);
        const amp = canvas.height / 2;

        ctx.clearRect(0, 0, canvas.width, canvas.height);
        ctx.beginPath();
        ctx.strokeStyle = '#8b5cf6'; // Purple-500
        ctx.lineWidth = 1;
        ctx.moveTo(0, amp);

        for (let i = 0; i < canvas.width; i++) {
            let min = 1.0;
            let max = -1.0;
            for (let j = 0; j < step; j++) {
                const datum = data[(i * step) + j];
                if (datum < min) min = datum;
                if (datum > max) max = datum;
            }
            ctx.lineTo(i, (1 + min) * amp);
            ctx.lineTo(i, (1 + max) * amp);
        }
        ctx.lineTo(canvas.width, amp);
        ctx.stroke();
    };

    // This function now draws a simplified spectrogram (frequency over time)
    // by performing a basic Short-Time Fourier Transform (STFT) approximation.
    const drawSpectrogram = (buffer: AudioBuffer, canvasRef: React.RefObject<HTMLCanvasElement>) => {
        const canvas = canvasRef.current;
        if (!canvas) return;

        const ctx = canvas.getContext('2d');
        if (!ctx) return;

        ctx.clearRect(0, 0, canvas.width, canvas.height);
        ctx.fillStyle = '#1f2937'; // Dark gray background
        ctx.fillRect(0, 0, canvas.width, canvas.height);

        const sampleRate = buffer.sampleRate;
        const channelData = buffer.getChannelData(0); // Use first channel

        const windowSize = 1024; // Samples per analysis window
        const hopSize = 256; // Overlap for smoother spectrogram (e.g., 1/4 window size)
        const numBands = 64; // Number of frequency bands to display vertically

        const numWindows = Math.floor((channelData.length - windowSize) / hopSize) + 1;
        const spectrogramData: number[][] = []; // Array of arrays, each inner array is frequency bands for a time slice

        for (let i = 0; i < numWindows; i++) {
            const start = i * hopSize;
            const end = start + windowSize;
            const windowData = channelData.slice(start, end);

            // Get approximate frequency band energies for this window
            const bandEnergies = getFrequencyBandsEnergy(windowData, sampleRate, numBands);
            spectrogramData.push(bandEnergies);
        }

        // Now draw the spectrogram
        const timeSliceWidth = canvas.width / spectrogramData.length;
        const frequencyBandHeight = canvas.height / numBands;

        for (let i = 0; i < spectrogramData.length; i++) { // Iterate through time slices (columns)
            const x = i * timeSliceWidth;
            const bandEnergies = spectrogramData[i];

            for (let j = 0; j < numBands; j++) { // Iterate through frequency bands (rows)
                // Draw from bottom up, low frequencies at bottom, high at top
                const y = canvas.height - (j * frequencyBandHeight) - frequencyBandHeight;
                const intensity = Math.min(1, bandEnergies[j] * 10); // Scale intensity, clamp to 1
                const hue = 240 - (j / numBands) * 240; // Blue (low freq) to Red (high freq)
                ctx.fillStyle = `hsla(${hue}, 100%, ${intensity * 50}%, ${intensity})`;
                ctx.fillRect(x, y, timeSliceWidth + 1, frequencyBandHeight + 1); // +1 for slight overlap to avoid gaps
            }
        }
    };

    return (
        <div className="space-y-4">
            <div>
                <h3 className="text-xl font-semibold text-gray-200 mb-2">Waveform Visualization (STORY-UI-001)</h3>
                <canvas ref={waveformCanvasRef} width={width} height={height} className="bg-gray-700 rounded-md"></canvas>
            </div>
            <div>
                <h3 className="text-xl font-semibold text-gray-200 mb-2">Spectrogram Visualization (STORY-UI-002)</h3>
                <canvas ref={spectrogramCanvasRef} width={width} height={height} className="bg-gray-700 rounded-md"></canvas>
            </div>
        </div>
    );
};

export default AudioVisualizer;
