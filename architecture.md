# SynthEchoAI Architecture Documentation

## Overview

SynthEchoAI is a local-first, hardware-accelerated voice synthesis system designed for high-performance Text-to-Speech (TTS), vocoding, and real-time audio generation. The system features a modular architecture with distinct pipelines for training and inference, orchestrated by a robust API service, and controlled via a modern web-based user interface.

## System Architecture

### High-Level Components

```
┌─────────────────┐    ┌─────────────────┐    ┌─────────────────┐
│   Frontend UI   │    │   Rust API      │    │  C++ Core       │
│   (React/TS)    │◄──►│   Service       │◄──►│  Inference      │
│                 │    │   (Actix-Web)   │    │  Engine         │
└─────────────────┘    └─────────────────┘    └─────────────────┘
         │                       │                       │
         ▼                       ▼                       ▼
┌─────────────────┐    ┌─────────────────┐    ┌─────────────────┐
│  Python Training│    │   Model Storage │    │ Hardware        │
│   Pipeline      │    │   (ONNX files)  │    │ Acceleration    │
│   (PyTorch)     │    │                 │    │ (CPU/CUDA)      │
└─────────────────┘    └─────────────────┘    └─────────────────┘
```

### Component Details

#### 1. Frontend (React/TypeScript)
- **Location**: `frontend/`
- **Technology**: React 18, TypeScript, Vite, Tailwind CSS
- **Purpose**: User interface for voice synthesis, voice management, training jobs, and batch operations
- **Status**: ✅ Implemented
- **Key Features**:
  - Synthesis Panel: Real-time text-to-speech with parameter controls
  - Voice Management: List, clone, and customize voices
  - Training Dashboard: Monitor training jobs
  - Batch Synthesis: Process multiple texts
  - In-Browser Inference: Client-side processing (planned)

#### 2. Rust API Service
- **Location**: `backend/rust_api/`
- **Technology**: Rust, Actix-Web, WebSockets
- **Purpose**: REST and WebSocket API for synthesis, voice management, and training orchestration
- **Status**: ⚠️ Partially Implemented (API schemas defined, but endpoints return dummy data)
- **Endpoints**:
  - `POST /synthesize`: Text-to-speech synthesis
  - `GET /voices`: List available voices
  - `POST /voices/clone`: Voice cloning from audio samples
  - `POST /voices/{id}/train`: Initiate training jobs
  - `GET /training/jobs/{id}`: Training job status
  - `WS /synthesize/stream/{id}`: Real-time streaming synthesis

#### 3. C++ Core Inference Engine
- **Location**: `backend/cpp_core/`
- **Technology**: C++20, ONNX Runtime, Hardware acceleration (CPU/CUDA)
- **Purpose**: High-performance inference for TTS and vocoding
- **Status**: ✅ Mostly Implemented (inference pipeline ready, but missing actual model files)
- **Components**:
  - **TTSModel**: Text → Phonemes → Mel-spectrogram
  - **VocoderModel**: Mel-spectrogram → Audio waveform
  - **SpeakerEncoder**: Audio → Speaker embedding (stub implementation)
  - **AudioProcessor**: Audio normalization, resampling, format conversion
  - **LanguageProcessor**: Text tokenization and phonemization
  - **Synthesizer**: Orchestrates the full TTS pipeline

#### 4. Python Training Pipeline
- **Location**: `backend/python_training/`
- **Technology**: Python 3.9+, PyTorch, HuggingFace Accelerate, Ray Tune
- **Purpose**: Train and fine-tune voice models from audio data
- **Status**: ⚠️ Demo Code (framework setup, but no real training implementation)
- **Components**:
  - **DataProcessor**: Audio data loading and preprocessing
  - **TrainingManager**: Orchestrate training jobs
  - **Model Training**: PyTorch-based model training with hyperparameter tuning

## Data Flow

### End-to-End Synthesis Pipeline

```
Input Text
    ↓
Language Processing (Tokenization + Phonemization)
    ↓
TTS Model (Text/Phonemes → Mel-Spectrogram)
    ↓
Vocoder Model (Mel-Spectrogram → Audio Waveform)
    ↓
Audio Processing (Normalization, Resampling, Format Conversion)
    ↓
Output Audio
```

### Voice Cloning Flow

```
Enrollment Audio
    ↓
Speaker Encoder (Audio → Speaker Embedding)
    ↓
Training Pipeline (Fine-tune models with embedding)
    ↓
Custom Voice Model
```

### Training Job Flow

```
Training Request
    ↓
Data Preparation (Audio/Text pairs)
    ↓
Model Training (PyTorch with Accelerate)
    ↓
Hyperparameter Tuning (Ray Tune)
    ↓
Model Export (ONNX format)
    ↓
Model Storage
```

## Current Implementation Status

### ✅ Completed Features

1. **Core Inference Pipeline (C++)**
   - ONNX Runtime integration with hardware acceleration
   - Batch processing support
   - Speaker embedding framework
   - Audio processing utilities
   - Comprehensive unit tests

2. **API Layer (Rust)**
   - RESTful API design with proper schemas
   - WebSocket support for streaming
   - Error handling and logging
   - UUID-based job tracking

3. **User Interface (React)**
   - Modern, responsive design
   - Real-time audio visualization
   - Parameter controls (speed, pitch, volume, emotion)
   - Voice selection and management
   - Training job monitoring

4. **Infrastructure**
   - Docker containerization for all components
   - Docker Compose orchestration
   - Multi-platform build support (CPU/CUDA)
   - CI/CD pipeline setup

### ⚠️ Partially Implemented / Placeholder

1. **Model Integration**
   - SpeakerEncoder: Stub implementation (returns dummy embeddings)
   - Missing actual ONNX models (tts_model.onnx, vocoder_model.onnx)
   - Voice morphing model present but not integrated

2. **API Backend Integration**
   - Rust API returns simulated responses
   - No actual calls to C++ core engine
   - WebSocket streaming not implemented

3. **Training Pipeline**
   - Framework setup with PyTorch/Accelerate/Ray Tune
   - Demo hyperparameter tuning
   - No real model training or data processing

4. **Voice Cloning**
   - API endpoints defined
   - No actual speaker embedding extraction or training

### ❌ Missing / To Do

1. **Model Files**
   - Obtain or train TTS ONNX model
   - Obtain or train Vocoder ONNX model
   - Implement real SpeakerEncoder model

2. **Component Integration**
   - Connect Rust API to C++ core via FFI or IPC
   - Implement real training job execution
   - Add model storage and versioning

3. **Advanced Features**
   - Real-time streaming synthesis
   - Voice morphing and customization
   - Multi-language support
   - Emotion and style control

4. **Production Readiness**
   - Error handling and recovery
   - Performance monitoring
   - Security hardening
   - Comprehensive testing

## Technology Stack

### Backend
- **C++**: Core inference engine (C++20, STL, ONNX Runtime)
- **Rust**: API service (Actix-Web, Serde, UUID)
- **Python**: Training pipeline (PyTorch, NumPy, Pandas)

### Frontend
- **React**: UI framework (React 18, Hooks, Context)
- **TypeScript**: Type safety
- **Vite**: Build tool and dev server
- **Tailwind CSS**: Styling
- **Axios**: HTTP client
- **Web Audio API**: Audio processing in browser

### Infrastructure
- **Docker**: Containerization
- **Docker Compose**: Orchestration
- **CMake**: C++ build system
- **Cargo**: Rust build system
- **NPM/Yarn**: JavaScript dependency management
- **SQLite**: Training job database (planned)

### AI/ML
- **ONNX Runtime**: Cross-platform inference
- **PyTorch**: Model training
- **HuggingFace Accelerate**: Distributed training
- **Ray Tune**: Hyperparameter optimization

## Deployment Architecture

### Development
- Local Docker Compose setup
- Hot reload for frontend and API
- Volume mounts for model development

### Production
- Containerized services
- Nginx reverse proxy
- Persistent storage for models and data
- GPU support for acceleration

## Security Considerations

- Local-first design (no cloud dependency)
- Input validation and sanitization
- Secure model file handling
- API authentication (planned)
- Audio data privacy

## Performance Characteristics

- **Target Latency**: <100ms for real-time synthesis
- **Throughput**: Batch processing support
- **Hardware**: CPU/CUDA acceleration
- **Memory**: Optimized for low-memory devices
- **Scalability**: Horizontal scaling via containers

## Development Roadmap

### Phase 1A: Model Acquisition & Setup (2-3 weeks)
**Priority**: Critical - Foundation for everything else

#### 1A.1: TTS Model Acquisition
- [ ] Research and select TTS model architecture (Tacotron2, FastSpeech2, etc.)
- [ ] Find pre-trained English TTS model (HuggingFace, TorchAudio, etc.)
- [ ] Convert model to ONNX format with proper input/output shapes
- [ ] Validate ONNX model compatibility with C++ inference engine
- [ ] Test basic inference with dummy inputs

#### 1A.2: Vocoder Model Acquisition  
- [ ] Research vocoder options (HiFi-GAN, WaveGlow, MelGAN)
- [ ] Obtain pre-trained vocoder model matching TTS output format
- [ ] Convert to ONNX format
- [ ] Ensure mel-spectrogram dimensions match TTS output
- [ ] Test vocoder inference pipeline

#### 1A.3: Speaker Encoder Implementation
- [ ] Research speaker embedding approaches (d-vector, x-vector, ECAPA-TDNN)
- [ ] Implement audio preprocessing (MFCC, spectrogram features)
- [ ] Train or fine-tune speaker encoder on VoxCeleb/LibriSpeech
- [ ] Convert to ONNX format
- [ ] Integrate with C++ pipeline (replace stub)

### Phase 1B: Rust-C++ Integration (2-4 weeks)
**Priority**: Critical - Enables end-to-end functionality

#### 1B.1: Integration Architecture Decision
- [ ] Evaluate options: Direct FFI, gRPC, HTTP IPC, shared memory
- [ ] Choose approach based on performance vs complexity trade-offs
- [ ] Design data serialization format (Protocol Buffers, Cap'n Proto, or custom)
- [ ] Plan error handling and recovery across language boundaries

#### 1B.2: C++ FFI Interface Development
- [ ] Create C-compatible interface in C++ core (`extern "C"` functions)
- [ ] Implement data structure marshaling (TextData, AudioData, etc.)
- [ ] Add memory management (RAII wrappers for Rust)
- [ ] Create comprehensive error codes and messages

#### 1B.3: Rust FFI Binding & Integration
- [ ] Generate Rust bindings from C++ headers
- [ ] Implement safe Rust wrappers around unsafe FFI calls
- [ ] Add async support for long-running synthesis operations
- [ ] Comprehensive error handling and logging

#### 1B.4: API Endpoint Implementation
- [ ] Replace dummy `/synthesize` with real C++ calls
- [ ] Implement batch synthesis endpoint
- [ ] Add voice parameter validation
- [ ] Error response formatting

### Phase 1C: End-to-End Testing & Validation (1-2 weeks)
- [ ] Create comprehensive test suite for synthesis pipeline
- [ ] Performance benchmarking (latency, throughput, memory usage)
- [ ] Audio quality validation (MOS scores, spectrogram analysis)
- [ ] Integration testing with frontend
- [ ] Documentation of API usage and limitations

### Phase 2: Training Pipeline Implementation (4-6 weeks)
**Priority**: High - Enables voice cloning and customization

#### 2A: Data Processing Pipeline
- [ ] Implement audio loading and preprocessing (librosa, torchaudio)
- [ ] Text processing and phonemization (espeak-ng, phonemizer)
- [ ] Dataset creation (LJSpeech, LibriTTS, custom datasets)
- [ ] Data augmentation (pitch shifting, speed perturbation, noise addition)
- [ ] Create PyTorch DataLoader with proper batching

#### 2B: Model Training Infrastructure
- [ ] Implement TTS model training loop (Tacotron2/FastSpeech2)
- [ ] Add vocoder training pipeline (HiFi-GAN)
- [ ] Integrate HuggingFace Accelerate for distributed training
- [ ] Implement learning rate scheduling and optimization
- [ ] Add model checkpointing and resuming

#### 2C: Voice Cloning & Fine-tuning
- [ ] Implement speaker embedding extraction
- [ ] Create fine-tuning pipeline for new voices
- [ ] Add few-shot learning capabilities
- [ ] Quality assessment and validation

#### 2D: Model Export & Management
- [ ] ONNX export pipeline for trained models
- [ ] Model versioning and storage system
- [ ] Automatic model deployment to inference engine
- [ ] Model performance monitoring and A/B testing

### Phase 3: Advanced Features (6-8 weeks)
**Priority**: Medium - Enhances user experience

#### 3A: Real-time Streaming Synthesis
- [ ] Implement WebSocket streaming in Rust API
- [ ] Add text chunking and incremental processing
- [ ] Optimize for low-latency streaming (<50ms chunks)
- [ ] Handle network interruptions and buffering

#### 3B: Voice Morphing & Customization
- [ ] Implement voice interpolation between speakers
- [ ] Add emotion/style control parameters
- [ ] Create voice blending algorithms
- [ ] UI controls for voice manipulation

#### 3C: Multi-language Support
- [ ] Add language detection and routing
- [ ] Implement language-specific phonemizers
- [ ] Train/acquire models for additional languages
- [ ] Unicode and text encoding handling

### Phase 4: Production & Scale (4-6 weeks)
**Priority**: Medium-High - Prepares for real-world usage

#### 4A: Performance Optimization
- [ ] GPU memory optimization and batching
- [ ] Model quantization (INT8, dynamic quantization)
- [ ] CPU optimization (SIMD, threading)
- [ ] Memory pooling and caching

#### 4B: Production Infrastructure
- [ ] Container orchestration (Kubernetes manifests)
- [ ] Monitoring and logging (Prometheus, ELK stack)
- [ ] Health checks and auto-recovery
- [ ] Security hardening (input validation, rate limiting)

#### 4C: User Experience Polish
- [ ] Comprehensive error messages and user feedback
- [ ] Loading states and progress indicators
- [ ] Audio playback controls and visualization
- [ ] Offline capability and caching

## Implementation Complexity Assessment

### 🔴 High Complexity (Requires Expert Knowledge)

1. **ONNX Model Acquisition & Conversion**
   - **Why Complex**: Requires deep ML knowledge, model architecture understanding
   - **Skills Needed**: PyTorch, ONNX, audio ML, model optimization
   - **Time Estimate**: 2-4 weeks per model
   - **Risk**: Model compatibility issues, performance degradation

2. **Rust-C++ FFI Integration** 
   - **Why Complex**: Memory safety, data serialization, async handling across languages
   - **Skills Needed**: Systems programming, FFI, unsafe Rust, C++ interop
   - **Time Estimate**: 2-3 weeks
   - **Risk**: Memory leaks, crashes, performance overhead

3. **Speaker Encoder Implementation**
   - **Why Complex**: Audio feature engineering, speaker verification ML
   - **Skills Needed**: Audio processing, ML model development, speaker diarization
   - **Time Estimate**: 3-4 weeks
   - **Risk**: Poor voice cloning quality, embedding space issues

4. **Real-time Streaming Synthesis**
   - **Why Complex**: Low-latency requirements, WebSocket handling, audio buffering
   - **Skills Needed**: Real-time systems, WebRTC/WebSocket, audio streaming
   - **Time Estimate**: 2-3 weeks
   - **Risk**: Audio artifacts, synchronization issues

### 🟡 Medium Complexity (Requires Solid Experience)

1. **Training Pipeline Development**
   - **Why Complex**: Distributed training, hyperparameter tuning, data pipelines
   - **Skills Needed**: PyTorch, MLOps, data engineering
   - **Time Estimate**: 3-4 weeks

2. **Voice Morphing & Style Control**
   - **Why Complex**: Audio signal processing, style transfer techniques
   - **Skills Needed**: Audio DSP, generative models, style transfer
   - **Time Estimate**: 2-3 weeks

3. **Multi-language Support**
   - **Why Complex**: Linguistic knowledge, text processing, model adaptation
   - **Skills Needed**: NLP, phonetics, multilingual ML
   - **Time Estimate**: 2-3 weeks

### 🟢 Lower Complexity (Straightforward Implementation)

1. **API Endpoint Completion**
2. **Frontend Polish**
3. **Testing & Validation**
4. **Documentation**
5. **Production Infrastructure**

## Recommended Development Approach

### Sprint 1-2: Foundation (Phase 1A)
Focus on getting basic synthesis working with pre-trained models. This establishes the core pipeline and validates the architecture.

### Sprint 3-4: Integration (Phase 1B)  
Connect the components. This is the riskiest phase - plan for debugging time.

### Sprint 5-6: Training (Phase 2)
Build the voice cloning capability. Requires ML expertise.

### Sprint 7-8: Polish (Phase 3-4)
Add advanced features and production readiness.

**Total Timeline**: 8-12 weeks for MVP with basic voice cloning capabilities.

## File Structure Summary

```
SynthEchoAI/
├── docker-compose.yml          # Service orchestration
├── nginx.conf                  # Reverse proxy config
├── package.json                # Root dependencies
├── README.md                   # Setup instructions
├── backend/
│   ├── cpp_core/               # C++ inference engine
│   │   ├── src/                # Source code
│   │   ├── include/            # Headers
│   │   ├── models/             # ONNX model files
│   │   └── test/               # Unit tests
│   ├── rust_api/               # API service
│   │   └── src/                # Rust source
│   └── python_training/        # Training pipeline
│       └── src/                # Python source
├── frontend/                   # React UI
│   ├── src/
│   │   ├── components/         # UI components
│   │   ├── api/                # API client
│   │   └── types/              # TypeScript types
│   └── public/                 # Static assets
└── models/                     # Shared model files
```

This architecture provides a solid foundation for a high-performance, local voice synthesis system with clear separation of concerns and room for future enhancements.