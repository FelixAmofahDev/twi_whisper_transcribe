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

RUN pip3 install --no-cache-dir --upgrade pip

WORKDIR /app

# Download whisper.cpp during deployment build
RUN git clone --depth 1 https://github.com/ggml-org/whisper.cpp.git

WORKDIR /app/whisper.cpp

RUN cmake -B build \
    -DWHISPER_BUILD_SERVER=OFF \
    && cmake --build build --config Release -j2

WORKDIR /app

COPY requirements.txt .

RUN pip3 install --no-cache-dir --timeout 120 -r requirements.txt

COPY app.py .

RUN mkdir -p /app/models

# Download model during deployment build
RUN wget -O /app/models/ggml-twi-small-q8_0.bin \
    "https://huggingface.co/Felix-292/quantized_twi_whisper/resolve/main/ggml-twi-small-q8_0.bin"

ENV PIP_DEFAULT_TIMEOUT=120
ENV PORT=8080

EXPOSE 8080

CMD uvicorn app:app --host 0.0.0.0 --port ${PORT}