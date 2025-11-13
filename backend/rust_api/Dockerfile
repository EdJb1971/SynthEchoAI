# Stage 1: Builder
FROM rust:1.70-slim-bullseye AS builder

WORKDIR /app

# Copy Cargo.toml and Cargo.lock to leverage Docker cache
COPY Cargo.toml Cargo.lock ./

# Create a dummy src directory and build dependencies to cache them
RUN mkdir src && echo "fn main() {}" > src/main.rs
RUN cargo build --release

# Remove dummy src and copy actual source code
RUN rm -rf src
COPY src ./src

# Build the application
RUN cargo build --release

# Stage 2: Runtime
FROM debian:bullseye-slim AS runtime

# Install runtime dependencies
# SEC-DOCKER-003 Fix: Replaced libssl-dev with libssl3
# CQC-DOCKER-003 Fix: Removed uncertain dependency comment
RUN apt-get update && apt-get install -y --no-install-recommends \
    ca-certificates \
    libssl3 \
    && rm -rf /var/lib/apt/lists/*

# Copy the compiled binary from the builder stage
COPY --from=builder /app/target/release/synth_echo_api /usr/local/bin/synth_echo_api

# Expose the port the Actix-web server listens on
EXPOSE 8080

# Set the entrypoint to run the application
ENTRYPOINT ["/usr/local/bin/synth_echo_api"]