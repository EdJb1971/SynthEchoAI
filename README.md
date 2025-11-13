# SynthEchoAI

SynthEchoAI is a local-first, hardware-accelerated voice synthesis system designed for high-performance Text-to-Speech (TTS), vocoding, and real-time audio generation. It features a modular architecture with distinct pipelines for training and inference, orchestrated by a robust API service, and controlled via a modern web-based user interface.

## Project Structure

```
SynthEchoAI/
├── .github/                  # CI/CD workflows
├── backend/                  # Backend services and core engine
│   ├── cpp_core/             # C++ Core Inference Engine
│   ├── rust_api/             # Rust API Service
│   └── python_training/      # Python Training Pipeline
├── frontend/                 # React/TypeScript Web User Interface
├── docs/                     # Project documentation
├── scripts/                  # Utility scripts
├── .gitignore                # Git ignore rules
├── README.md                 # Project overview and setup
└── LICENSE                   # Project license
```

## Setup and Build Instructions

This project consists of multiple components, each with its own build and dependency management system. Follow the instructions below to set up each part of the project.

### Prerequisites

Ensure you have the following tools installed on your system:

*   **Git**: For cloning the repository.
*   **CMake** (>= 3.15): For building the C++ Core Engine.
*   **C++ Compiler**: GCC (>= 10) or Clang (>= 11) with C++20 support.
*   **Rust**: `rustup` (recommended) for managing Rust toolchains and Cargo.
*   **Python** (>= 3.9): For the Training Pipeline and other scripts.
*   **Node.js** (LTS version) & **npm** (or Yarn): For the Frontend UI.

### 1. C++ Core Inference Engine

**Location**: `backend/cpp_core`

This component handles the high-performance, hardware-accelerated core logic.

```bash
cd backend/cpp_core
mkdir build
cd build
cmake ..
cmake --build .
# To run (example):
# ./synth_echo_core
```

### 2. Rust API Service

**Location**: `backend/rust_api`

This service provides the REST and WebSocket interfaces for the UI and external integrations.

```bash
cd backend/rust_api
cargo build --release
# To run (example):
# cargo run
```

### 3. Python Training Pipeline

**Location**: `backend/python_training`

Manages the voice model training lifecycle.

```bash
cd backend/python_training
python3 -m venv .venv
source .venv/bin/activate  # On Windows: .venv\Scripts\activate
pip install -r requirements.txt
# To run (example):
# python src/train.py
```

### 4. Frontend Web User Interface

**Location**: `frontend`

The primary user-facing application built with React and TypeScript.

```bash
cd frontend
npm install # or yarn install
npm run dev # To start development server
npm run build # To build for production
```

## CI/CD

A basic GitHub Actions workflow is set up in `.github/workflows/build.yml` to automate builds and verify core components.