use actix_web::{get, post, web, App, HttpResponse, HttpServer, Responder};
use actix_web_actors::ws;
use actix::{Actor, ActorContext, StreamHandler};
use serde_json::json;
use uuid::Uuid;
use base64::{engine::general_purpose, Engine as _};
use std::time::{SystemTime, UNIX_EPOCH};
use std::collections::HashMap;
use chrono::{DateTime, Utc, TimeZone};

mod api_models;
use api_models::{SynthesisRequest, SynthesisResponse, VoiceInfo, VoiceListResponse,
                  VoiceCloneRequest, VoiceCloneResponse, TrainingJobRequest, TrainingJobResponse,
                  TrainingJobStatusResponse, WebSocketMessage, WebSocketText, WebSocketAudioChunk, WebSocketControl,
                  BatchSynthesisRequest, BatchSynthesisResponse};

// --- Helper Functions (Simulated Backend Interactions) ---

// TODO: Replace with actual integration calls to the C++ Core Inference Engine for real-time synthesis.
// This function currently generates a dummy sine wave audio.
fn simulate_synthesis(request: &SynthesisRequest) -> SynthesisResponse {
    println!("Simulating synthesis for text: '{}' with voice: '{}'", request.text, request.voice_id);
    let sample_rate = 22050;
    let channels = 1;
    let num_samples = sample_rate * channels; 
    let mut dummy_audio_bytes = Vec::with_capacity(num_samples * 2); 
    for i in 0..num_samples {
        let sample_value = ((i as f32 / sample_rate as f32 * 440.0 * 2.0 * std::f32::consts::PI).sin() * 10000.0) as i16;
        dummy_audio_bytes.extend_from_slice(&sample_value.to_le_bytes());
    }
    let encoded_audio = general_purpose::STANDARD.encode(&dummy_audio_bytes);

    SynthesisResponse {
        audio_data: encoded_audio,
        format: "wav".to_string(),
        sample_rate,
        channels,
    }
}

// TODO: Implement actual data retrieval from the Model & Data Storage layer to provide real voice information.
// This function currently returns hardcoded dummy voice data.
fn get_dummy_voices() -> Vec<VoiceInfo> {
    vec![
        VoiceInfo {
            id: "default-female".to_string(),
            name: "Default Female Voice".to_string(),
            description: "A standard female voice model.".to_string(),
            language: "en-US".to_string(),
            sample_rate: 22050,
            tags: vec!["standard".to_string(), "female".to_string()],
        },
        VoiceInfo {
            id: "default-male".to_string(),
            name: "Default Male Voice".to_string(),
            description: "A standard male voice model.".to_string(),
            language: "en-US".to_string(),
            sample_rate: 22050,
            tags: vec!["standard".to_string(), "male".to_string()],
        },
        VoiceInfo {
            id: "custom-voice-1".to_string(),
            name: "Custom Voice 1".to_string(),
            description: "A user-cloned voice.".to_string(),
            language: "en-US".to_string(),
            sample_rate: 24000,
            tags: vec!["custom".to_string(), "cloned".to_string()],
        },
    ]
}

// TODO: Replace with actual calls to the Training Pipeline to initiate and manage training jobs.
// This function currently just generates a new UUID for the job.
fn simulate_create_training_job(voice_id: &str, config: &HashMap<String, String>) -> Uuid {
    println!("Simulating creation of training job for voice: {} with config: {:?}", voice_id, config);
    Uuid::new_v4()
}

// TODO: Implement the full voice cloning workflow, including SpeakerEncoder processing and actual training job initiation.
// This function currently just generates a new UUID for the job.
fn simulate_voice_cloning(request: &VoiceCloneRequest) -> Uuid {
    println!("Simulating voice cloning for new voice: '{}'. This would involve processing audio samples and initiating a training job.", request.new_voice_name);
    Uuid::new_v4()
}

// --- API Endpoints ---

// STORY-1101: Implement /synthesize endpoint
#[post("/synthesize")]
async fn synthesize(req: web::Json<SynthesisRequest>) -> impl Responder {
    println!("Received /synthesize request.");
    let response = simulate_synthesis(&req);
    HttpResponse::Ok().json(response)
}

// STORY-1102: Implement /voices endpoint
#[get("/voices")]
async fn list_voices() -> impl Responder {
    println!("Received /voices request.");
    let voices = get_dummy_voices();
    HttpResponse::Ok().json(VoiceListResponse { voices })
}

// STORY-1103: Implement /voices/{voice_id} endpoint
#[get("/voices/{voice_id}")]
async fn get_voice_details(path: web::Path<String>) -> impl Responder {
    let voice_id = path.into_inner();
    println!("Received /voices/{} request.", voice_id);
    let voices = get_dummy_voices();
    if let Some(voice) = voices.iter().find(|v| v.id == voice_id) {
        HttpResponse::Ok().json(voice.clone())
    } else {
        HttpResponse::NotFound().json(json!({ "error": format!("Voice with ID '{}' not found", voice_id) }))
    }
}

// STORY-1104: Implement /voices/clone endpoint
#[post("/voices/clone")]
async fn clone_voice(req: web::Json<VoiceCloneRequest>) -> impl Responder {
    println!("Received /voices/clone request.");
    let job_id = simulate_voice_cloning(&req);
    HttpResponse::Accepted().json(VoiceCloneResponse {
        job_id,
        status: "ACCEPTED".to_string(),
        message: format!("Voice cloning job '{}' initiated.", job_id),
    })
}

// STORY-1106: Implement /voices/{voice_id}/train endpoint
#[post("/voices/{voice_id}/train")]
async fn start_training_job(path: web::Path<String>, req: web::Json<TrainingJobRequest>) -> impl Responder {
    let voice_id = path.into_inner();
    println!("Received /voices/{}/train request.", voice_id);
    let job_id = simulate_create_training_job(&voice_id, &req.config);
    HttpResponse::Accepted().json(TrainingJobResponse {
        job_id,
        status: "ACCEPTED".to_string(),
        message: format!("Training job '{}' for voice '{}' initiated.", job_id, voice_id),
    })
}

// STORY-1105: Implement /training/jobs/{job_id} endpoint
// TODO: Integrate with the actual Training Pipeline to retrieve real-time progress, status, and estimated completion for training jobs.
// This function currently simulates progress based on system time and uses a hardcoded completion time.
#[get("/training/jobs/{job_id}")]
async fn get_training_job_status(path: web::Path<Uuid>) -> impl Responder {
    let job_id = path.into_inner();
    println!("Received /training/jobs/{} request.", job_id);

    let current_time = SystemTime::now().duration_since(UNIX_EPOCH).expect("System time is before UNIX_EPOCH, this should not happen").as_secs();
    let progress = (current_time % 100) as f32 / 100.0;
    let status = if progress < 0.5 { "RUNNING" } else { "COMPLETED" };

    let dummy_completion_time = Utc.with_ymd_and_hms(2024, 12, 31, 23, 59, 59).unwrap();

    HttpResponse::Ok().json(TrainingJobStatusResponse {
        job_id,
        status: status.to_string(),
        progress,
        estimated_completion: Some(dummy_completion_time.to_rfc3339()),
        logs: format!("Job {} is {}. Progress: {:.2}% (simulated).", job_id, status, progress * 100.0),
    })
}

// STORY-1110: Implement /batch-synthesis endpoint
#[post("/batch-synthesis")]
async fn batch_synthesize(req: web::Json<BatchSynthesisRequest>) -> impl Responder {
    println!("Received /batch-synthesis request for {} texts.", req.texts.len());
    let mut results = Vec::new();
    for text in &req.texts {
        let single_req = SynthesisRequest {
            text: text.clone(),
            voice_id: req.voice_id.clone(),
            parameters: req.parameters.clone(),
        };
        results.push(simulate_synthesis(&single_req));
    }
    HttpResponse::Ok().json(BatchSynthesisResponse { results })
}

// STORY-1107: Implement /synthesize/stream/{job_id} WebSocket endpoint
// WebSocket actor for streaming synthesis
struct SynthesisWsActor { 
    job_id: Uuid,
    sequence_num: u64,
}

impl Actor for SynthesisWsActor {
    type Context = ws::WebsocketContext<Self>;

    fn started(&mut self, ctx: &mut Self::Context) {
        println!("WebSocket for job {} started.", self.job_id);
        let control_msg = WebSocketControl {
            command: "connected".to_string(),
            message: Some(format!("Connected to streaming synthesis for job {}", self.job_id)),
        };
        if let Ok(s) = serde_json::to_string(&control_msg) {
            ctx.text(s);
        } else {
            send_ws_error_and_stop(ctx, &format!("Failed to serialize connection message: {:?}", control_msg));
        }
    }

    fn stopped(&mut self, _ctx: &mut Self::Context) {
        println!("WebSocket for job {} stopped.", self.job_id);
    }
}

fn send_ws_error_and_stop(ctx: &mut ws::WebsocketContext<SynthesisWsActor>, message: &str) {
    eprintln!("WebSocket error for job {}: {}", ctx.actor().job_id, message);
    let error_msg = WebSocketMessage::Control(WebSocketControl {
        command: "error".to_string(),
        message: Some(message.to_string()),
    });
    if let Ok(serialized_error) = serde_json::to_string(&error_msg) {
        ctx.text(serialized_error);
    } else {
        ctx.text("{\"command\":\"error\",\"message\":\"Failed to serialize error message\"}");
    }
    ctx.stop();
}

fn send_ws_info_message(ctx: &mut ws::WebsocketContext<SynthesisWsActor>, message: &str) {
    let info_msg = WebSocketMessage::Control(WebSocketControl {
        command: "info".to_string(),
        message: Some(message.to_string()),
    });
    if let Ok(serialized_info) = serde_json::to_string(&info_msg) {
        ctx.text(serialized_info);
    } else {
        eprintln!("Failed to serialize info message: {}", message);
    }
}

impl StreamHandler<Result<ws::Message, ws::ProtocolError>> for SynthesisWsActor {
    fn handle(&mut self, msg: Result<ws::Message, ws::ProtocolError>, ctx: &mut Self::Context) {
        match msg {
            Ok(ws::Message::Ping(msg)) => ctx.pong(&msg),
            Ok(ws::Message::Text(text)) => {
                const MAX_WS_TEXT_SIZE: usize = 1_048_576; 
                if text.len() > MAX_WS_TEXT_SIZE {
                    send_ws_error_and_stop(ctx, &format!("WebSocket text message too large ({} bytes, max {} bytes)", text.len(), MAX_WS_TEXT_SIZE));
                    return;
                }

                println!("Received text message for job {}: {}", self.job_id, text);
                match serde_json::from_str::<WebSocketMessage>(&text) {
                    Ok(WebSocketMessage::Text(req)) => {
                        println!("WS: Synthesizing text: '{}' for voice '{}'", req.text, req.voice_id);
                        let dummy_audio_bytes = vec![0u8; 1024]; 
                        let encoded_audio = general_purpose::STANDARD.encode(&dummy_audio_bytes);
                        self.sequence_num += 1;
                        let audio_chunk = WebSocketAudioChunk {
                            audio_data: encoded_audio,
                            sequence_num: self.sequence_num,
                            is_final: false,
                        };
                        if let Ok(s) = serde_json::to_string(&WebSocketMessage::AudioChunk(audio_chunk)) {
                            ctx.text(s);
                        } else {
                            send_ws_error_and_stop(ctx, "Failed to serialize audio chunk.");
                            return;
                        }

                        let final_chunk = WebSocketAudioChunk {
                            audio_data: general_purpose::STANDARD.encode(&vec![0u8; 0]), 
                            sequence_num: self.sequence_num + 1,
                            is_final: true,
                        };
                        if let Ok(s) = serde_json::to_string(&WebSocketMessage::AudioChunk(final_chunk)) {
                            ctx.text(s);
                        } else {
                            send_ws_error_and_stop(ctx, "Failed to serialize final audio chunk.");
                            return;
                        }

                        let complete_control = WebSocketMessage::Control(WebSocketControl {
                            command: "synthesis_complete".to_string(),
                            message: None,
                        });
                        if let Ok(s) = serde_json::to_string(&complete_control) {
                            ctx.text(s);
                        } else {
                            send_ws_error_and_stop(ctx, "Failed to serialize synthesis complete message.");
                            return;
                        }
                    },
                    Ok(WebSocketMessage::Control(control)) => {
                        println!("WS: Received control command: {}", control.command);
                        if control.command == "stop" {
                            ctx.stop();
                        }
                    },
                    Err(e) => {
                        send_ws_error_and_stop(ctx, &format!("Failed to parse WebSocket message: {}", e));
                    }
                    _ => {
                        send_ws_error_and_stop(ctx, "Unhandled WebSocket message type in text payload.");
                    }
                }
            },
            Ok(ws::Message::Binary(bin)) => {
                const MAX_WS_BINARY_SIZE: usize = 10_485_760; 
                if bin.len() > MAX_WS_BINARY_SIZE {
                    send_ws_error_and_stop(ctx, &format!("WebSocket binary message too large ({} bytes, max {} bytes)", bin.len(), MAX_WS_BINARY_SIZE));
                    return;
                }

                println!("Received binary message for job {}: {} bytes", self.job_id, bin.len());
                // TODO: Implement the necessary logic to process incoming binary data for voice cloning or other intended purposes.
                send_ws_info_message(ctx, &format!("Received {} bytes of binary data for potential voice cloning.", bin.len()));
            },
            Ok(ws::Message::Close(reason)) => {
                ctx.close(reason);
                ctx.stop();
            },
            Ok(ws::Message::Continuation(_)) => {
                println!("WS: Received unhandled Continuation message for job {}. Stopping context.", self.job_id);
                ctx.stop();
            },
            Ok(ws::Message::Nop) => {
                println!("WS: Received Nop message for job {}. Ignoring.", self.job_id);
            },
            Ok(ws::Message::Pong(_)) => {
                println!("WS: Received Pong message for job {}. Ignoring.", self.job_id);
            },
            Err(e) => {
                send_ws_error_and_stop(ctx, &format!("WebSocket protocol error: {}", e));
            }
        }
    }
}

async fn ws_synthesize_route(req: web::HttpRequest, stream: web::Payload, path: web::Path<Uuid>) -> impl Responder {
    let job_id = path.into_inner();
    println!("Initiating WebSocket connection for streaming synthesis job: {}", job_id);
    ws::start(SynthesisWsActor { job_id, sequence_num: 0 }, &req, stream)
}

// --- Main Application Setup ---

#[actix_web::main]
async fn main() -> std::io::Result<()> {
    println!("Starting Rust API service on http://127.0.0.1:8080");
    HttpServer::new(|| {
        App::new()
            .app_data(web::JsonConfig::default().limit(4 * 1024 * 1024)) 
            .app_data(web::PayloadConfig::default().limit(10 * 1024 * 1024)) 
            .service(synthesize)
            .service(list_voices)
            .service(get_voice_details)
            .service(clone_voice)
            .service(start_training_job)
            .service(get_training_job_status)
            .service(batch_synthesize)
            .route("/synthesize/stream/{job_id}", web::get().to(ws_synthesize_route))
    })
    .bind(("127.0.0.1", 8080))?
    .run()
    .await
}
