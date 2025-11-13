export interface SynthesisRequest {
    text: string;
    voice_id: string;
    parameters?: { [key: string]: string };
}

export interface SynthesisResponse {
    audio_data: string; 
    format: string;     
    sample_rate: number;
    channels: number;
}

export interface VoiceInfo {
    id: string;
    name: string;
    description: string;
    language: string;
    sample_rate: number;
    tags: string[];
}

export interface VoiceListResponse {
    voices: VoiceInfo[];
}

export interface VoiceCloneRequest {
    audio_samples: string; 
    new_voice_name: string;
    parameters?: { [key: string]: string };
}

export interface VoiceCloneResponse {
    /** The ID of the voice cloning job, expected to be a UUID string. */
    job_id: string; 
    status: string;
    message: string;
}

export interface TrainingJobRequest {
    voice_id: string;
    config: { [key: string]: string };
}

export interface TrainingJobResponse {
    /** The ID of the training job, expected to be a UUID string. */
    job_id: string; 
    status: string;
    message: string;
}

export interface TrainingJobStatusResponse {
    /** The ID of the training job, expected to be a UUID string. */
    job_id: string; 
    status: string; 
    progress: number;  
    estimated_completion?: string; 
    logs: string;
}

export interface WebSocketText {
    text: string;
    voice_id: string;
    parameters?: { [key: string]: string };
}

export interface WebSocketAudioChunk {
    audio_data: string; 
    sequence_num: number;
    is_final: boolean;
}

export interface WebSocketControl {
    command: string; 
    message?: string;
}

export type WebSocketMessage =
    | { type: 'Text'; payload: WebSocketText }
    | { type: 'AudioChunk'; payload: WebSocketAudioChunk }
    | { type: 'Control'; payload: WebSocketControl };

export interface BatchSynthesisRequest {
    texts: string[];
    voice_id: string;
    parameters?: { [key: string]: string };
}

export interface BatchSynthesisResponse {
    results: SynthesisResponse[];
}
