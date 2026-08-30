FROM ubuntu:22.04

ENV DEBIAN_FRONTEND=noninteractive

RUN apt-get update && apt-get install -y \
    build-essential \
    cmake \
    ffmpeg \
    ca-certificates \
    python3 \
    python3-pip \
    && rm -rf /var/lib/apt/lists/*

RUN pip3 install --no-cache-dir --upgrade pip

WORKDIR /app

COPY whisper.cpp /app/whisper.cpp

WORKDIR /app/whisper.cpp

RUN cmake -B build \
    -DWHISPER_BUILD_SERVER=OFF \
    && cmake --build build --config Release -j2

WORKDIR /app

COPY requirements.txt .

RUN pip3 install --no-cache-dir --timeout 120 -r requirements.txt

COPY app.py .

RUN mkdir -p /app/models

COPY ggml-twi-small-q8_0.bin /app/models/ggml-twi-small-q8_0.bin

ENV PIP_DEFAULT_TIMEOUT=120
ENV PORT=8080

EXPOSE 8080

CMD uvicorn app:app --host 0.0.0.0 --port ${PORT}


