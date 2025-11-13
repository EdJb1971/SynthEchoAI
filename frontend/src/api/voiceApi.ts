import axios from 'axios';
import {
    SynthesisRequest,
    SynthesisResponse,
    VoiceInfo,
    VoiceListResponse,
    VoiceCloneRequest,
    VoiceCloneResponse,
    TrainingJobRequest,
    TrainingJobResponse,
    TrainingJobStatusResponse,
    WebSocketMessage,
    BatchSynthesisRequest,
    BatchSynthesisResponse,
} from '../types/api';

const API_BASE_URL = import.meta.env.VITE_API_BASE_URL || 'http://127.0.0.1:8080';
const WS_BASE_URL = import.meta.env.VITE_WS_BASE_URL || 'ws://127.0.0.1:8080';

export const voiceApi = {
    async synthesize(request: SynthesisRequest): Promise<SynthesisResponse> {
        const response = await axios.post<SynthesisResponse>(`${API_BASE_URL}/synthesize`, request);
        return response.data;
    },

    async listVoices(): Promise<VoiceInfo[]> {
        const response = await axios.get<VoiceListResponse>(`${API_BASE_URL}/voices`);
        return response.data.voices;
    },

    async getVoiceDetails(voiceId: string): Promise<VoiceInfo> {
        const response = await axios.get<VoiceInfo>(`${API_BASE_URL}/voices/${voiceId}`);
        return response.data;
    },

    async cloneVoice(request: VoiceCloneRequest): Promise<VoiceCloneResponse> {
        const response = await axios.post<VoiceCloneResponse>(`${API_BASE_URL}/voices/clone`, request);
        return response.data;
    },

    async startTrainingJob(voiceId: string, request: TrainingJobRequest): Promise<TrainingJobResponse> {
        const response = await axios.post<TrainingJobResponse>(`${API_BASE_URL}/voices/${voiceId}/train`, request);
        return response.data;
    },

    async getTrainingJobStatus(jobId: string): Promise<TrainingJobStatusResponse> {
        const response = await axios.get<TrainingJobStatusResponse>(`${API_BASE_URL}/training/jobs/${jobId}`);
        return response.data;
    },

    async batchSynthesize(request: BatchSynthesisRequest): Promise<BatchSynthesisResponse> {
        const response = await axios.post<BatchSynthesisResponse>(`${API_BASE_URL}/batch-synthesis`, request);
        return response.data;
    },

    connectSynthesisStream(jobId: string, onMessage: (message: WebSocketMessage) => void, onError: (error: Event) => void): WebSocket {
        const ws = new WebSocket(`${WS_BASE_URL}/synthesize/stream/${jobId}`);
        ws.onmessage = (event) => {
            try {
                const data: WebSocketMessage = JSON.parse(event.data);
                onMessage(data);
            } catch (e) {
                console.error("Failed to parse WebSocket message:", e);
            }
        };
        ws.onerror = onError;
        ws.onopen = () => console.log(`WebSocket connected for job ${jobId}`);
        ws.onclose = () => console.log(`WebSocket disconnected for job ${jobId}`);
        return ws;
    }
};
