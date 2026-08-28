FROM ubuntu:22.04

ENV DEBIAN_FRONTEND=noninteractive

RUN apt-get update && apt-get install -y \
    git \
    build-essential \
    cmake \
    ffmpeg \
    wget \
    ca-certificates \
    python3 \
    python3-pip \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Get whisper.cpp
RUN git clone --depth 1 https://github.com/ggml-org/whisper.cpp.git

# Build whisper.cpp
WORKDIR /app/whisper.cpp

RUN cmake -B build \
    -DWHISPER_BUILD_SERVER=OFF \
    && cmake --build build --config Release -j2

WORKDIR /app

# Python dependencies
COPY requirements.txt .

RUN pip3 install --no-cache-dir -r requirements.txt

# API
COPY app.py .

# Model
RUN mkdir -p /app/models

RUN wget -O /app/models/ggml-twi-small-q8_0.bin \
    "https://huggingface.co/Felix-292/quantized_twi_whisper/resolve/main/ggml-twi-small-q8_0.bin"

ENV PORT=8080

EXPOSE 8080

CMD uvicorn app:app --host 0.0.0.0 --port ${PORT}