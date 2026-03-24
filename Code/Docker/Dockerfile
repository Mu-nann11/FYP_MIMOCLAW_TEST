# syntax = docker/dockerfile:1.3
FROM mambaorg/micromamba:1.5.10

USER root

# System deps for Fiji and Python packages
RUN apt-get update && apt-get install -y \
    wget \
    unzip \
    libgl1 \
    libglib2.0-0 \
    libsm6 \
    libxext6 \
    libxrender1 \
    libgomp1 \
    && rm -rf /var/lib/apt/lists/*

# CUDA 12.6 runtime libs for PyTorch GPU on WSL2/Docker Desktop
RUN wget https://developer.download.nvidia.com/compute/cuda/repos/debian12/x86_64/cuda-keyring_1.1-1_all.deb && \
    dpkg -i cuda-keyring_1.1-1_all.deb && rm cuda-keyring_1.1-1_all.deb && \
    apt-get update && apt-get install -y --allow-unauthenticated \
    cuda-libraries-12-6 \
    libcublas-12-6 \
    libcublas-dev-12-6 \
    libcurand-12-6 \
    libcusolver-12-6 \
    libcusparse-12-6 \
    libcudnn9-cuda-12 \
    && rm -rf /var/lib/apt/lists/*

ENV CUDA_HOME=/usr/local/cuda-12.6
ENV PATH=$CUDA_HOME/bin:$PATH
ENV LD_LIBRARY_PATH=$CUDA_HOME/lib64:$LD_LIBRARY_PATH

WORKDIR /app

# 复制环境文件（变化较少）
COPY Code/Config/environment.yml /tmp/environment.yml

RUN --mount=type=cache,target=/opt/conda/pkgs \
    micromamba env create -f /tmp/environment.yml && \
    micromamba clean --all --yes

ENV MAMBA_DOCKERFILE_ACTIVATE=1
SHELL ["/usr/local/bin/_dockerfile_shell.sh"]

ARG DOWNLOAD_FIJI=1
ARG FIJI_LOCAL_PATH=""
RUN if [ -n "$FIJI_LOCAL_PATH" ] && [ -f "$FIJI_LOCAL_PATH" ]; then \
      echo "Using local Fiji from $FIJI_LOCAL_PATH" && \
      unzip "$FIJI_LOCAL_PATH" -d /opt && \
      rm "$FIJI_LOCAL_PATH"; \
    elif [ "$DOWNLOAD_FIJI" = "1" ]; then \
      wget https://downloads.imagej.net/fiji/stable/fiji-stable-linux64-jdk.zip -O /tmp/fiji.zip && \
      unzip /tmp/fiji.zip -d /opt && \
      rm /tmp/fiji.zip; \
    fi

ENV FIJI_PATH=/opt/Fiji.app
ENV FIJI_EXE=/opt/Fiji.app/ImageJ-linux64
ENV PYTHONPATH=/app:/app/Code

# 复制代码（最后，变化最频繁）
COPY Code/ /app/Code/
COPY fiji_stitcher/ /app/fiji_stitcher/

CMD ["micromamba", "run", "-n", "fiji-stitcher", "python", "Code/Pipeline/main.py", "--batch"]
