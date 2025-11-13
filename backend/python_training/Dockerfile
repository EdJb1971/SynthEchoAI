FROM python:3.9-slim-bullseye

WORKDIR /app

# Install system dependencies required by Python packages (e.g., libsndfile for soundfile)
RUN apt-get update && apt-get install -y --no-install-recommends \
    libsndfile1 \
    && rm -rf /var/lib/apt/lists/*

# Copy requirements file and install Python dependencies
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy the rest of the application code
COPY . .

# Create directories for persistent data (will be mounted as volumes)
RUN mkdir -p training_jobs.db checkpoints training_logs exported_models

# Set environment variables for configuration (STORY-1007)
ENV SYNTHECHO_DB_PATH=/app/training_jobs.db
ENV SYNTHECHO_CHECKPOINTS_DIR=/app/checkpoints
ENV SYNTHECHO_LOGS_DIR=/app/training_logs
ENV SYNTHECHO_EXPORTED_MODELS_DIR=/app/exported_models

# Set the entrypoint to run the training script
ENTRYPOINT ["python", "src/train.py"]