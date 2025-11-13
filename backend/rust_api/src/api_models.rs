use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use uuid::Uuid;

// STORY-1109: Define API request/response schemas

// /synthesize (POST)
#[derive(Debug, Serialize, Deserialize)]
pub struct SynthesisRequest {
    pub text: String,
    pub voice_id: String,
    pub parameters: Option<HashMap<String, String>>,
}

#[derive(Debug, Serialize, Deserialize)]
pub struct SynthesisResponse {
    pub audio_data: String, 
    pub format: String,     
    pub sample_rate: u32,
    pub channels: u8,
}

// /voices (GET) and /voices/{voice_id} (GET)
#[derive(Debug, Serialize, Deserialize, Clone)]
pub struct VoiceInfo {
    pub id: String,
    pub name: String,
    pub description: String,
    pub language: String,
    pub sample_rate: u32,
    pub tags: Vec<String>,
}

#[derive(Debug, Serialize, Deserialize)]
pub struct VoiceListResponse {
    pub voices: Vec<VoiceInfo>,
}

// /voices/clone (POST)
#[derive(Debug, Serialize, Deserialize)]
pub struct VoiceCloneRequest {
    pub audio_samples: String, 
    pub new_voice_name: String,
    pub parameters: Option<HashMap<String, String>>,
}

#[derive(Debug, Serialize, Deserialize)]
pub struct VoiceCloneResponse {
    pub job_id: Uuid,
    pub status: String,
    pub message: String,
}

// /voices/{voice_id}/train (POST)
#[derive(Debug, Serialize, Deserialize)]
pub struct TrainingJobRequest {
    pub voice_id: String,
    pub config: HashMap<String, String>,
}

#[derive(Debug, Serialize, Deserialize)]
pub struct TrainingJobResponse {
    pub job_id: Uuid,
    pub status: String,
    pub message: String,
}

// /training/jobs/{job_id} (GET)
#[derive(Debug, Serialize, Deserialize)]
pub struct TrainingJobStatusResponse {
    pub job_id: Uuid,
    pub status: String, 
    pub progress: f32,  
    pub estimated_completion: Option<String>, 
    pub logs: String,
}

// /synthesize/stream/{job_id} (WebSocket)
#[derive(Debug, Serialize, Deserialize)]
#[serde(untagged)] 
pub enum WebSocketMessage {
    Text(WebSocketText),
    AudioChunk(WebSocketAudioChunk),
    Control(WebSocketControl),
}

#[derive(Debug, Serialize, Deserialize)]
pub struct WebSocketText {
    pub text: String,
    pub voice_id: String,
    pub parameters: Option<HashMap<String, String>>,
}

#[derive(Debug, Serialize, Deserialize)]
pub struct WebSocketAudioChunk {
    pub audio_data: String, 
    pub sequence_num: u64,
    pub is_final: bool,
}

#[derive(Debug, Serialize, Deserialize)]
pub struct WebSocketControl {
    pub command: String, 
    pub message: Option<String>,
}

// STORY-1110: /batch-synthesis (POST)
#[derive(Debug, Serialize, Deserialize)]
pub struct BatchSynthesisRequest {
    pub texts: Vec<String>,
    pub voice_id: String,
    pub parameters: Option<HashMap<String, String>>,
}

#[derive(Debug, Serialize, Deserialize)]
pub struct BatchSynthesisResponse {
    pub results: Vec<SynthesisResponse>,
}
