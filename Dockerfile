FROM debian:bookworm-slim

RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential cmake git ca-certificates curl python3 python3-pip libgomp1 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app
RUN git clone --depth 1 https://github.com/VoxNexusAI/voxnexus-mt.cpp.git
RUN cmake -S /app/voxnexus-mt.cpp -B /app/voxnexus-mt.cpp/build -DCMAKE_BUILD_TYPE=Release \
    && cmake --build /app/voxnexus-mt.cpp/build --target voxnexus-mt-cli -j

RUN pip3 install --break-system-packages fastapi uvicorn httpx huggingface_hub

COPY app.py /app/app.py
EXPOSE 8000

CMD ["sh", "-c", "mkdir -p /app/model && hf download voxnexusai/VoxNexus-MT-0.6B-GGUF VoxNexus-MT-0.6B-Q4_0.gguf --local-dir /app/model && uvicorn app:app --host 0.0.0.0 --port ${PORT:-8000}"]
