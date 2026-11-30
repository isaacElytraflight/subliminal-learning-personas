# CUDA image for running the project on a local Ubuntu machine with an
# RTX 4050 (6 GB). Build on the laptop:
#   docker build -t slp:4050 .
#   docker run --gpus all --shm-size=8g -v "$PWD":/workspace -v "$HOME/.cache/huggingface":/root/.cache/huggingface -it slp:4050
#
# If you prefer a venv on the host instead, see the README. You do not
# need Docker, but it makes the CUDA / bitsandbytes stack more predictable.

FROM nvidia/cuda:12.4.1-cudnn-runtime-ubuntu22.04

ENV DEBIAN_FRONTEND=noninteractive
ENV PYTHONUNBUFFERED=1
ENV PIP_DISABLE_PIP_VERSION_CHECK=1
ENV HF_HOME=/root/.cache/huggingface

RUN apt-get update && apt-get install -y --no-install-recommends \
        python3.11 python3.11-venv python3-pip git wget ca-certificates \
    && rm -rf /var/lib/apt/lists/* \
    && ln -sf /usr/bin/python3.11 /usr/local/bin/python \
    && ln -sf /usr/bin/python3.11 /usr/local/bin/python3

WORKDIR /workspace

# Install torch (CUDA 12.4 wheel) first, then the rest.
RUN python -m pip install --upgrade pip \
 && python -m pip install --index-url https://download.pytorch.org/whl/cu124 \
        torch torchvision torchaudio \
 && python -m pip install \
        pyyaml numpy matplotlib tqdm datasets accelerate transformers peft \
        safetensors sentencepiece einops scipy bitsandbytes

# vLLM is optional and can be heavy; uncomment if you want it in the image.
# RUN python -m pip install vllm

COPY . /opt/slp
ENV PYTHONPATH=/opt/slp:/workspace

# The bind-mounted /workspace is the working copy when you use the
# docker run line above. Fall back to the image copy if you don't mount.
WORKDIR /workspace
CMD ["/bin/bash"]
